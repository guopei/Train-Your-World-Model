"""
Step 2 training script: train a Transformer autoregressive prior on top of an already-trained VQ-VAE.

Workflow:
  Step 1 (complete first): python train.py --num-frames 20000 --epochs 50
  Step 2 (this script):    python train_prior.py --vqvae-ckpt checkpoints/vqvae_best.pt

The prior learns P(z_1, ..., z_T). After training, sample token sequences from the prior,
decode with the VQ-VAE Decoder into images, and save to checkpoints/prior/generated/.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from model import VQVAE
from prior import TransformerPrior
from data_utils import collect_frames_from_env, CarRacingFrameDataset


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train VQ-VAE Transformer prior")

    # VQ-VAE (must match hyperparameters used in train.py)
    g = p.add_argument_group("VQ-VAE")
    g.add_argument("--vqvae-ckpt", type=str, required=True, help="path to trained VQ-VAE weights")
    g.add_argument("--embedding-dim", type=int, default=64)
    g.add_argument("--num-embeddings", type=int, default=512)
    g.add_argument("--hidden-channels", type=int, default=128)
    g.add_argument("--latent-size", type=int, default=24, help="latent space spatial size (image_size / 4)")

    # Data (keep consistent with train.py, reuse existing cache if available)
    g = p.add_argument_group("Data")
    g.add_argument("--env-id", type=str, default="CarRacing-v3")
    g.add_argument("--num-frames", type=int, default=20000)
    g.add_argument("--frames-path", type=str, default="data/frames.npy")
    g.add_argument("--image-dir", type=str, default=None)
    g.add_argument("--tokens-path", type=str, default="data/tokens.npy",
                   help="cache of VQ-VAE-encoded token indices (avoids re-encoding each run)")

    # Prior model hyperparameters
    g = p.add_argument_group("Prior model")
    g.add_argument("--n-layer", type=int, default=6,  help="number of Transformer blocks")
    g.add_argument("--n-head",  type=int, default=8,  help="number of attention heads")
    g.add_argument("--d-model", type=int, default=256, help="hidden dimension")
    g.add_argument("--dropout", type=float, default=0.1)

    # Training
    g = p.add_argument_group("Training")
    g.add_argument("--epochs",      type=int,   default=50)
    g.add_argument("--batch-size",  type=int,   default=32)
    g.add_argument("--lr",          type=float, default=3e-4)
    g.add_argument("--num-workers", type=int,   default=4)
    g.add_argument("--out-dir",     type=str,   default="checkpoints")
    g.add_argument("--seed",        type=int,   default=0)

    # Sampling visualization
    g = p.add_argument_group("Sampling visualization")
    g.add_argument("--sample-every",    type=int,   default=1,    help="save generated images every N epochs")
    g.add_argument("--num-gen-samples", type=int,   default=16,   help="number of images to generate each time")
    g.add_argument("--temperature",     type=float, default=1.0,  help="sampling temperature (>1 more random, <1 more focused)")
    g.add_argument("--top-k",          type=int,   default=None,  help="top-k truncation (None for no truncation)")
    g.add_argument("--top-p",          type=float, default=None,  help="nucleus sampling threshold (None for no truncation)")

    g.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ── Dataset ──────────────────────────────────────────────────────────────────

class TokenDataset(Dataset):
    """Stores VQ-VAE-encoded token index maps (N, latent_h, latent_w)."""

    def __init__(self, tokens: np.ndarray):
        self.tokens = torch.from_numpy(tokens.astype(np.int64))  # (N, H, W)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        return self.tokens[idx]  # (H, W)


# ── Helper functions ─────────────────────────────────────────────────────────

def build_vqvae(args) -> VQVAE:
    model = VQVAE(
        in_channels=3,
        hidden_channels=args.hidden_channels,
        embedding_dim=args.embedding_dim,
        num_embeddings=args.num_embeddings,
    ).to(args.device)
    state = torch.load(args.vqvae_ckpt, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"✓ VQ-VAE weights loaded from: {args.vqvae_ckpt}")
    return model


def get_or_build_token_dataset(args, vqvae: VQVAE) -> TokenDataset:
    """
    Priority: cached tokens.npy → existing frames.npy → existing image folder → collect from env.
    Automatically caches to tokens_path after encoding; loaded directly next time.
    """
    if os.path.exists(args.tokens_path):
        print(f"✓ Loading cached token data: {args.tokens_path}")
        tokens = np.load(args.tokens_path)
        return TokenDataset(tokens)

    # Get the image dataset first
    if args.image_dir is not None:
        img_dataset = CarRacingFrameDataset(image_dir=args.image_dir)
    elif os.path.exists(args.frames_path):
        img_dataset = CarRacingFrameDataset(npy_path=args.frames_path)
    else:
        print(f"No cached frames found, collecting {args.num_frames} frames from env {args.env_id}...")
        save_dir = os.path.dirname(args.frames_path) or "."
        frames = collect_frames_from_env(
            num_frames=args.num_frames, env_id=args.env_id,
            seed=0, save_dir=save_dir
        )
        img_dataset = CarRacingFrameDataset(frames=frames)

    # Encode the entire dataset to token indices using VQ-VAE
    print(f"Encoding {len(img_dataset)} frames -> token indices...")
    loader = DataLoader(img_dataset, batch_size=256, shuffle=False, num_workers=0)
    all_tokens = []
    with torch.no_grad():
        for x in tqdm(loader, desc="VQ-VAE encode"):
            idx = vqvae.encode_to_indices(x.to(args.device))  # (B, H, W)
            all_tokens.append(idx.cpu().numpy())
    tokens = np.concatenate(all_tokens, axis=0).astype(np.int32)

    os.makedirs(os.path.dirname(args.tokens_path) or ".", exist_ok=True)
    np.save(args.tokens_path, tokens)
    print(f"✓ Token sequences cached to: {args.tokens_path}  shape={tokens.shape}")
    return TokenDataset(tokens)


# ── Main training loop ────────────────────────────────────────────────────────

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    prior_dir    = os.path.join(args.out_dir, "prior")
    generated_dir = os.path.join(prior_dir, "generated")
    os.makedirs(prior_dir, exist_ok=True)
    os.makedirs(generated_dir, exist_ok=True)

    # ── Load VQ-VAE (frozen, used only for encoding data and decoding generated images) ──
    vqvae = build_vqvae(args)
    for p in vqvae.parameters():
        p.requires_grad_(False)

    # ── Prepare token dataset ─────────────────────────────────────────────────
    token_dataset = get_or_build_token_dataset(args, vqvae)
    loader = DataLoader(
        token_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    print(f"Token dataset: {len(token_dataset)} samples, {len(loader)} batches per epoch")

    # ── Build prior model ─────────────────────────────────────────────────────
    seq_len = args.latent_size * args.latent_size
    prior = TransformerPrior(
        num_embeddings=args.num_embeddings,
        seq_len=seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        dropout=args.dropout,
    ).to(args.device)

    optimizer = torch.optim.AdamW(prior.parameters(), lr=args.lr, weight_decay=1e-2)
    # Cosine LR decay with linear warmup for the first 5% of steps
    total_steps = args.epochs * len(loader)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    import math
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        prior.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"prior {epoch}/{args.epochs}")

        for token_map in pbar:
            # token_map: (B, H, W)  ->  flatten to sequence (B, T)
            B = token_map.shape[0]
            tokens_flat = token_map.to(args.device).view(B, -1)     # (B, T)

            # Build teacher-forcing input/target
            #   input:  [BOS, z_1, z_2, ..., z_{T-1}]
            #   target: [z_1, z_2, ..., z_T        ]
            bos = torch.full((B, 1), prior.bos_token, dtype=torch.long, device=args.device)
            inp    = torch.cat([bos, tokens_flat[:, :-1]], dim=1)   # (B, T)
            target = tokens_flat                                      # (B, T)
            logits = prior(inp)                                       # (B, T, num_embeddings)
            loss   = F.cross_entropy(
                logits.reshape(-1, args.num_embeddings),
                target.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            running_loss += loss.item()
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        avg_loss = running_loss / len(loader)
        print(
            f"[epoch {epoch:3d}] loss={avg_loss:.4f}  "
            f"ppl={math.exp(avg_loss):.1f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        # ── Generate images by sampling from the prior ────────────────────────
        if epoch % args.sample_every == 0:
            prior.eval()
            with torch.no_grad():
                # 1) Autoregressively sample token sequences from the prior
                indices = prior.sample(
                    num_samples=args.num_gen_samples,
                    latent_h=args.latent_size,
                    latent_w=args.latent_size,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    device=args.device,
                )
                # 2) Decode to pixel images via VQ-VAE Decoder
                gen_images = vqvae.decode_indices(
                    indices,
                    num_samples=args.num_gen_samples,
                    latent_h=args.latent_size,
                    latent_w=args.latent_size,
                )
                nrow = min(8, args.num_gen_samples)
                save_image(
                    gen_images,
                    os.path.join(generated_dir, f"epoch_{epoch:03d}.png"),
                    nrow=nrow,
                )

        # ── Save checkpoint ───────────────────────────────────────────────────
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(prior.state_dict(), os.path.join(prior_dir, "prior_best.pt"))
        torch.save(prior.state_dict(), os.path.join(prior_dir, "prior_last.pt"))

    print(f"\nPrior training complete!")
    print(f"  Weights: {prior_dir}/prior_best.pt")
    print(f"  Generated images: {generated_dir}/epoch_XXX.png")
    print(f"\nStandalone sampling (no further training) example:")
    print(f"  from prior import TransformerPrior")
    print(f"  from model import VQVAE")
    print(f"  prior.load_state_dict(torch.load('{prior_dir}/prior_best.pt'))")
    print(f"  indices = prior.sample(num_samples=16, device=device)")
    print(f"  images  = vqvae.decode_indices(indices, 16)")


if __name__ == "__main__":
    main()
