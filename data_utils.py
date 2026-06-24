"""
Data preparation for the racing-car scenario (gymnasium CarRacing environment) for VQ-VAE training.

Provides two data sources:
1. collect_frames_from_env: runs a random policy in CarRacing for some steps, collecting raw RGB frames.
2. collect_transitions_from_env: collects (frame_t, action_t, frame_{t+1}) transition triples,
   used for training an action-conditioned world model.
3. CarRacingFrameDataset: also supports loading frames directly from an image folder
   (if you have your own collected/recorded data).
4. TransitionDataset: stores (current frame token, action, next frame token) triples for world model training.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


def collect_frames_from_env(
    num_frames: int = 20000,
    env_id: str = "CarRacing-v3",
    seed: int = 0,
    render_mode: str | None = None,
    save_dir: str | None = None,
):
    """Collect frames from the CarRacing environment using random actions.

    Note: CarRacing requires box2d, install with `pip install "gymnasium[box2d]"`
    (some platforms also need swig first: `pip install swig`).
    """
    import gymnasium as gym

    env = gym.make(env_id, continuous=True, render_mode=render_mode)
    frames = []
    obs, _ = env.reset(seed=seed)
    while len(frames) < num_frames:
        action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        frames.append(obs.copy())
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()

    frames = np.stack(frames[:num_frames])  # (N, H, W, 3) uint8

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, "frames.npy"), frames)
        print(f"Saved {len(frames)} frames to {os.path.join(save_dir, 'frames.npy')}")

    return frames


class CarRacingFrameDataset(Dataset):
    """Accepts one of three construction modes: numpy array frames / npy file path / image folder path."""

    def __init__(self, frames=None, npy_path=None, image_dir=None, image_size: int = 96):
        self.image_size = image_size
        if frames is not None:
            self.frames = frames
            self.mode = "array"
        elif npy_path is not None:
            self.frames = np.load(npy_path)
            self.mode = "array"
        elif image_dir is not None:
            self.paths = [
                os.path.join(image_dir, f)
                for f in sorted(os.listdir(image_dir))
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            self.mode = "dir"
        else:
            raise ValueError("Must provide one of: frames, npy_path, or image_dir")

    def __len__(self):
        return len(self.frames) if self.mode == "array" else len(self.paths)

    def __getitem__(self, idx):
        if self.mode == "array":
            img = self.frames[idx]
        else:
            img = np.array(
                Image.open(self.paths[idx]).convert("RGB").resize((self.image_size, self.image_size))
            )
        img = torch.from_numpy(img.copy()).float().permute(2, 0, 1) / 255.0
        return img


# ── Transition data collection and dataset (for world model training) ────────

def collect_transitions_from_env(
    num_transitions: int = 20000,
    env_id: str = "CarRacing-v3",
    seed: int = 0,
    render_mode: str | None = None,
    save_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect (frame_t, action_t, frame_{t+1}) transition triples using a random policy in CarRacing.

    Data format:
      - frames:       (N, H, W, 3) uint8   <- frame_t
      - actions:      (N, 3)       float32 <- [steering, gas, brake]
      - next_frames:  (N, H, W, 3) uint8   <- frame_{t+1}

    Continuous action space (CarRacing):
      action[0] = steering  ∈ [-1, 1]
      action[1] = gas       ∈ [ 0, 1]
      action[2] = brake     ∈ [ 0, 1]

    Args:
        save_path: If provided, saves results as .npz (can be loaded next time to avoid re-collecting).
    """
    import gymnasium as gym

    env = gym.make(env_id, continuous=True, render_mode=render_mode)
    frames, actions, next_frames = [], [], []

    obs, _ = env.reset(seed=seed)
    while len(frames) < num_transitions:
        action = env.action_space.sample()
        next_obs, _, terminated, truncated, _ = env.step(action)

        frames.append(obs.copy())
        actions.append(action.astype(np.float32))
        next_frames.append(next_obs.copy())

        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()

    frames      = np.stack(frames[:num_transitions])       # (N, H, W, 3)
    actions     = np.stack(actions[:num_transitions])      # (N, 3)
    next_frames = np.stack(next_frames[:num_transitions])  # (N, H, W, 3)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        np.savez(save_path, frames=frames, actions=actions, next_frames=next_frames)
        print(f"Saved {len(frames)} transitions to {save_path}")

    return frames, actions, next_frames


class TransitionDataset(Dataset):
    """Stores (current frame token map, action, next frame token map) triples.

    Frame tokens must be pre-encoded with VQ-VAE (see encode_transitions in train_world_model.py).

    Args:
        frame_t_tokens:    (N, latent_h, latent_w) int32/int64 numpy array
        actions:           (N, action_dim)          float32     numpy array
        frame_next_tokens: (N, latent_h, latent_w) int32/int64 numpy array
    """

    def __init__(
        self,
        frame_t_tokens: np.ndarray,
        actions: np.ndarray,
        frame_next_tokens: np.ndarray,
    ):
        self.frame_t_tokens    = torch.from_numpy(frame_t_tokens.astype(np.int64))
        self.actions           = torch.from_numpy(actions.astype(np.float32))
        self.frame_next_tokens = torch.from_numpy(frame_next_tokens.astype(np.int64))

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        return (
            self.frame_t_tokens[idx],      # (latent_h, latent_w)  int64
            self.actions[idx],             # (action_dim,)          float32
            self.frame_next_tokens[idx],   # (latent_h, latent_w)  int64
        )
