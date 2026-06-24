"""
Training script: train VQ-VAE on the racing-car (CarRacing) environment.

Usage examples:
    # 1) Automatically collect data and train (first run uses a random policy to collect frames,
    #    cached to data/frames.npy)
    python train.py --num-frames 20000 --epochs 50

    # 2) Train from an existing image folder
    python train.py --image-dir ./my_frames --epochs 50

    # 3) Train from cached npy data
    python train.py --frames-path data/frames.npy --epochs 50
"""

import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from model import VQVAE
from data_utils import collect_frames_from_env, CarRacingFrameDataset


def parse_args():
    p = argparse.ArgumentParser(description="Train VQ-VAE on the racing-car (CarRacing) environment")
    # Data
    p.add_argument("--env-id", type=str, default="CarRacing-v3", help="gymnasium environment id")
    p.add_argument("--num-frames", type=int, default=20000, help="number of frames to collect automatically")
    p.add_argument("--frames-path", type=str, default="data/frames.npy", help="npy path to cache/load frame data")
    p.add_argument("--image-dir", type=str, default=None, help="if provided, load data from this image folder instead of collecting from env")
    # Model
    p.add_argument("--embedding-dim", type=int, default=64, help="codebook vector dimension")
    p.add_argument("--num-embeddings", type=int, default=512, help="codebook size (number of discrete tokens)")
    p.add_argument("--hidden-channels", type=int, default=128, help="encoder/decoder hidden channel count")
    p.add_argument("--commitment-cost", type=float, default=0.25, help="commitment loss weight beta")
    # Training
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out-dir", type=str, default="checkpoints")
    p.add_argument("--sample-every", type=int, default=1, help="save visualizations every N epochs (reconstruction + generation)")
    p.add_argument("--num-gen-samples", type=int, default=16, help="number of new images to generate per save")
    p.add_argument("--latent-size", type=int, default=24, help="spatial size of the latent feature map (input image size / 4)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def get_dataset(args) -> CarRacingFrameDataset:
    if args.image_dir is not None:
        print(f"Loading data from image folder: {args.image_dir}")
        return CarRacingFrameDataset(image_dir=args.image_dir)

    if os.path.exists(args.frames_path):
        print(f"Loading cached frame data: {args.frames_path}")
        return CarRacingFrameDataset(npy_path=args.frames_path)

    print(f"No cached data found, collecting {args.num_frames} frames from env {args.env_id} (random policy)...")
    save_dir = os.path.dirname(args.frames_path) or "."
    frames = collect_frames_from_env(
        num_frames=args.num_frames,
        env_id=args.env_id,
        seed=args.seed,
        save_dir=save_dir,
    )
    return CarRacingFrameDataset(frames=frames)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    samples_dir = os.path.join(args.out_dir, "samples")
    generated_dir = os.path.join(args.out_dir, "generated")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(generated_dir, exist_ok=True)

    dataset = get_dataset(args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    print(f"Dataset size: {len(dataset)} frames, {len(loader)} batches per epoch")

    model = VQVAE(
        in_channels=3,
        hidden_channels=args.hidden_channels,
        embedding_dim=args.embedding_dim,
        num_embeddings=args.num_embeddings,
        commitment_cost=args.commitment_cost,
    ).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_recon, running_vq, running_ppl = 0.0, 0.0, 0.0
        pbar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for x in pbar:
            x = x.to(args.device)
            x_recon, vq_loss, perplexity, _ = model(x)
            recon_loss = F.mse_loss(x_recon, x)
            loss = recon_loss + vq_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_recon += recon_loss.item()
            running_vq += vq_loss.item()
            running_ppl += perplexity.item()
            pbar.set_postfix(recon=f"{recon_loss.item():.4f}", vq=f"{vq_loss.item():.4f}",
                              ppl=f"{perplexity.item():.1f}")

        n = len(loader)
        avg_recon, avg_vq, avg_ppl = running_recon / n, running_vq / n, running_ppl / n
        avg_loss = avg_recon + avg_vq
        print(f"[epoch {epoch}] recon={avg_recon:.4f}  vq={avg_vq:.4f}  perplexity={avg_ppl:.2f}")

        # ── Save visualizations every sample_every epochs ──────────────────────
        if epoch % args.sample_every == 0:
            model.eval()
            with torch.no_grad():
                # 1) Reconstruction comparison (top: original, bottom: reconstruction)
                x_vis = next(iter(loader))[:8].to(args.device)
                x_recon_vis, _, _, _ = model(x_vis)
                save_image(
                    torch.cat([x_vis, x_recon_vis], dim=0),
                    os.path.join(samples_dir, f"epoch_{epoch:03d}.png"),
                    nrow=8,
                )

                # 2) Freshly generated images (randomly sample tokens from codebook, decode via Decoder)
                gen_images = model.sample(
                    num_samples=args.num_gen_samples,
                    latent_h=args.latent_size,
                    latent_w=args.latent_size,
                    device=args.device,
                )
                nrow_gen = min(8, args.num_gen_samples)
                save_image(
                    gen_images,
                    os.path.join(generated_dir, f"epoch_{epoch:03d}.png"),
                    nrow=nrow_gen,
                )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(args.out_dir, "vqvae_best.pt"))
        torch.save(model.state_dict(), os.path.join(args.out_dir, "vqvae_last.pt"))

    print(f"Training complete, weights saved to {args.out_dir}/ (vqvae_best.pt / vqvae_last.pt)")
    print(f"Reconstruction comparisons: {samples_dir}/")
    print(f"Generated images: {generated_dir}/")


if __name__ == "__main__":
    main()
