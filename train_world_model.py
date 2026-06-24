"""
Step 3 training script: train an action-conditioned world model prior (WorldModelPrior).

Full workflow:
  Step 1: python train.py           --epochs 50   # Train VQ-VAE
  Step 2: python train_prior.py     --vqvae-ckpt checkpoints/vqvae_best.pt --epochs 50
  Step 3: python train_world_model.py --vqvae-ckpt checkpoints/vqvae_best.pt --epochs 50

World model inputs/outputs:
  Input:  VQ-VAE token map of the current frame (24x24) + executed action (3D continuous vector)
  Output: predicted next frame token map (24x24), decoded to pixel images via VQ-VAE Decoder

Visualization (one image per epoch, 3 rows):
  ┌──────────────────────────────────────────────────┐
  │ row 1: current frame (frame_t, reconstructed from tokens)        │
  │ row 2: ground truth next frame (frame_{t+1}, from tokens)        │
  │ row 3: model-predicted next frame (world model output)           │
  └──────────────────────────────────────────────────┘
"""

import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from data_utils import (
    CarRacingFrameDataset,
    TransitionDataset,
    collect_transitions_from_env,
)
from model import VQVAE
from world_model import WorldModelPrior


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train action-conditioned world model prior")

    g = p.add_argument_group("VQ-VAE (must match train.py hyperparameters)")
    g.add_argument("--vqvae-ckpt",      type=str, required=True)
    g.add_argument("--embedding-dim",   type=int, default=64)
    g.add_argument("--num-embeddings",  type=int, default=512)
    g.add_argument("--hidden-channels", type=int, default=128)
    g.add_argument("--latent-size",     type=int, default=24,
                   help="latent space spatial size (image_size / 4)")

    g = p.add_argument_group("Data")
    g.add_argument("--env-id",          type=str, default="CarRacing-v3")
    g.add_argument("--num-transitions", type=int, default=20000,
                   help="number of transitions to collect from env (ignored if cache exists)")
    g.add_argument("--transitions-path", type=str, default="data/transitions.npz",
                   help="cache path for raw transition data (.npz)")
    g.add_argument("--tokens-path",     type=str, default="data/wm_tokens.npz",
                   help="cache path for encoded token pairs (.npz), avoids re-encoding")
    g.add_argument("--action-dim",      type=int, default=3,
                   help="action dimension (CarRacing continuous action is 3)")

    g = p.add_argument_group("World model hyperparameters")
    g.add_argument("--n-enc-layer", type=int,   default=4)
    g.add_argument("--n-dec-layer", type=int,   default=4)
    g.add_argument("--n-head",      type=int,   default=4)
    g.add_argument("--d-model",     type=int,   default=256)
    g.add_argument("--dropout",     type=float, default=0.1)

    g = p.add_argument_group("Training")
    g.add_argument("--epochs",      type=int,   default=50)
    g.add_argument("--batch-size",  type=int,   default=16,
                   help="recommended 8-16 (sequences are long, high VRAM usage)")
    g.add_argument("--lr",          type=float, default=3e-4)
    g.add_argument("--num-workers", type=int,   default=4)
    g.add_argument("--out-dir",     type=str,   default="checkpoints")
    g.add_argument("--seed",        type=int,   default=0)

    g = p.add_argument_group("Visualization")
    g.add_argument("--sample-every",    type=int,   default=1,
                   help="save visualization comparison image every N epochs")
    g.add_argument("--num-vis-samples", type=int,   default=8,
                   help="number of samples for visualization (one sample per column)")
    g.add_argument("--temperature",     type=float, default=1.0)
    g.add_argument("--top-k",           type=int,   default=512)
    g.add_argument("--top-p",           type=float, default=None)

    g.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ── VQ-VAE utilities ─────────────────────────────────────────────────────────

def build_vqvae(args) -> VQVAE:
    model = VQVAE(
        in_channels=3,
        hidden_channels=args.hidden_channels,
        embedding_dim=args.embedding_dim,
        num_embeddings=args.num_embeddings,
    ).to(args.device)
    model.load_state_dict(torch.load(args.vqvae_ckpt, map_location=args.device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"✓ VQ-VAE loaded from: {args.vqvae_ckpt}")
    return model


@torch.no_grad()
def encode_transitions(
    vqvae: VQVAE,
    frames: np.ndarray,
    next_frames: np.ndarray,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-encode raw frame arrays to VQ-VAE token indices."""
    def _encode_array(arr):
        all_idx = []
        N = len(arr)
        for i in tqdm(range(0, N, batch_size), desc="  VQ-VAE encode"):
            chunk = arr[i : i + batch_size]                      # (B, H, W, 3) uint8
            x = torch.from_numpy(chunk).float().permute(0, 3, 1, 2) / 255.0
            x = x.to(device)
            idx = vqvae.encode_to_indices(x)                     # (B, latent_h, latent_w)
            all_idx.append(idx.cpu().numpy())
        return np.concatenate(all_idx, axis=0).astype(np.int32)

    frame_t_tokens    = _encode_array(frames)
    frame_next_tokens = _encode_array(next_frames)
    return frame_t_tokens, frame_next_tokens


# ── Data preparation ─────────────────────────────────────────────────────────

def get_transition_dataset(args, vqvae: VQVAE) -> TransitionDataset:
    """
    Priority: token cache (.npz) -> raw transition cache (.npz) -> collect from env.
    Each level writes a cache to speed up future runs.
    """
    # 1) Already have encoded token pairs
    if os.path.exists(args.tokens_path):
        print(f"✓ Loading cached token pairs: {args.tokens_path}")
        d = np.load(args.tokens_path)
        return TransitionDataset(d["frame_t_tokens"], d["actions"], d["frame_next_tokens"])

    # 2) Already have raw transition data, skip collection
    if os.path.exists(args.transitions_path):
        print(f"✓ Loading cached raw transitions: {args.transitions_path}")
        d = np.load(args.transitions_path)
        frames, actions, next_frames = d["frames"], d["actions"], d["next_frames"]
    else:
        print(f"No cache found, collecting {args.num_transitions} transitions from env {args.env_id}...")
        frames, actions, next_frames = collect_transitions_from_env(
            num_transitions=args.num_transitions,
            env_id=args.env_id,
            seed=args.seed,
            save_path=args.transitions_path,
        )

    # 3) Encode with VQ-VAE, write token cache
    print("Encoding frames -> token indices (frame_t and frame_{t+1})...")
    frame_t_tokens, frame_next_tokens = encode_transitions(
        vqvae, frames, next_frames, batch_size=256, device=args.device
    )
    os.makedirs(os.path.dirname(args.tokens_path) or ".", exist_ok=True)
    np.savez(
        args.tokens_path,
        frame_t_tokens=frame_t_tokens,
        actions=actions,
        frame_next_tokens=frame_next_tokens,
    )
    print(f"✓ Token pairs cached to: {args.tokens_path}  "
          f"shape={frame_t_tokens.shape}")

    return TransitionDataset(frame_t_tokens, actions, frame_next_tokens)


# ── Visualization ─────────────────────────────────────────────────────────────

@torch.no_grad()
def save_comparison(
    vqvae: VQVAE,
    model: WorldModelPrior,
    batch: tuple,
    save_path: str,
    args,
):
    """Save a 3-row comparison: current frame | ground truth next frame | model-predicted next frame."""
    frame_t, action, frame_next = batch
    frame_t    = frame_t.to(args.device)
    action     = action.to(args.device)
    frame_next = frame_next.to(args.device)

    B = frame_t.shape[0]

    # Current frame (reconstructed via VQ-VAE decode to stay consistent with token encoding)
    curr_imgs   = vqvae.decode_indices(frame_t,    B, args.latent_size, args.latent_size)
    actual_imgs = vqvae.decode_indices(frame_next, B, args.latent_size, args.latent_size)

    # World model prediction
    pred_indices = model.sample(
        frame_t, action,
        latent_h=args.latent_size, latent_w=args.latent_size,
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
    )
    pred_imgs = vqvae.decode_indices(pred_indices, B, args.latent_size, args.latent_size)

    # Concatenate into a 3xB grid (rows: current frame / ground truth next / predicted next)
    grid = torch.cat([curr_imgs, actual_imgs, pred_imgs], dim=0)   # (3B, C, H, W)
    save_image(grid, save_path, nrow=B)


# ── Main training loop ────────────────────────────────────────────────────────

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    wm_dir       = os.path.join(args.out_dir, "world_model")
    vis_dir      = os.path.join(wm_dir, "vis")
    os.makedirs(wm_dir,  exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # ── VQ-VAE (frozen) ───────────────────────────────────────────────────────
    vqvae = build_vqvae(args)

    # ── Data ──────────────────────────────────────────────────────────────────
    dataset = get_transition_dataset(args, vqvae)
    loader  = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    print(f"Transition dataset: {len(dataset)} samples, {len(loader)} batches per epoch")

    # ── World model ────────────────────────────────────────────────────────────
    seq_len = args.latent_size * args.latent_size
    model   = WorldModelPrior(
        num_embeddings=args.num_embeddings,
        seq_len=seq_len,
        action_dim=args.action_dim,
        n_enc_layer=args.n_enc_layer,
        n_dec_layer=args.n_dec_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        dropout=args.dropout,
    ).to(args.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps   = args.epochs * len(loader)
    warmup_steps  = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Fix a batch for per-epoch visualization (reproducible)
    vis_batch_raw = next(iter(loader))
    vis_batch = tuple(t[:args.num_vis_samples] for t in vis_batch_raw)

    best_loss = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"wm {epoch}/{args.epochs}")

        for frame_t, action, frame_next in pbar:
            frame_t    = frame_t.to(args.device)    # (B, H, W)
            action     = action.to(args.device)     # (B, action_dim)
            frame_next = frame_next.to(args.device) # (B, H, W)

            B = frame_t.shape[0]

            # ── Forward ───────────────────────────────────────────────────────
            logits = model(frame_t, action, frame_next)          # (B, T, V)
            target = frame_next.reshape(B, -1)                   # (B, T)
            loss   = F.cross_entropy(
                logits.reshape(-1, args.num_embeddings),
                target.reshape(-1),
            )

            # ── Backward ──────────────────────────────────────────────────────
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            running_loss += loss.item()
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                ppl=f"{math.exp(loss.item()):.1f}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
            )

        avg_loss = running_loss / len(loader)
        avg_ppl  = math.exp(avg_loss)
        print(
            f"[epoch {epoch:3d}]  loss={avg_loss:.4f}  "
            f"ppl={avg_ppl:.1f}  "
            f"lr={scheduler.get_last_lr()[0]:.1e}"
        )

        # ── Visualization: current frame | ground truth next | predicted next ─
        if epoch % args.sample_every == 0:
            model.eval()
            save_comparison(
                vqvae=vqvae,
                model=model,
                batch=vis_batch,
                save_path=os.path.join(vis_dir, f"epoch_{epoch:03d}.png"),
                args=args,
            )
            model.train()

        # ── Checkpoint ────────────────────────────────────────────────────────
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(wm_dir, "wm_best.pt"))
        torch.save(model.state_dict(), os.path.join(wm_dir, "wm_last.pt"))

    print(f"\nWorld model training complete!")
    print(f"  Weights: {wm_dir}/wm_best.pt")
    print(f"  Visualizations: {vis_dir}/epoch_XXX.png")
    print(f"\nStandalone inference example:")
    print(f"  model.load_state_dict(torch.load('{wm_dir}/wm_best.pt'))")
    print(f"  next_tokens = model.sample(frame_t_tokens, action)")
    print(f"  next_frame  = vqvae.decode_indices(next_tokens, B)")


if __name__ == "__main__":
    main()
