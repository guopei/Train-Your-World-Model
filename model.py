"""
VQ-VAE model definition (van den Oord et al., 2017, "Neural Discrete Representation Learning").
Assumes input images of size 96x96x3 (the raw observation from the gymnasium CarRacing environment).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """Discrete codebook quantization layer with straight-through gradient estimation."""

    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, z: torch.Tensor):
        # z: (B, C, H, W) -> (B, H, W, C)
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z.view(-1, self.embedding_dim)

        # Compute squared Euclidean distance from each vector to every codebook embedding
        distances = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2 * z_flat @ self.embedding.weight.t()
            + self.embedding.weight.pow(2).sum(1)
        )
        encoding_indices = distances.argmin(dim=1)
        z_q = self.embedding(encoding_indices).view(z.shape)

        # Codebook loss pulls codebook vectors toward encoder output;
        # commitment loss pulls encoder output toward the selected codebook vector
        codebook_loss = F.mse_loss(z_q, z.detach())
        commitment_loss = F.mse_loss(z_q.detach(), z)
        vq_loss = codebook_loss + self.commitment_cost * commitment_loss

        # Straight-through estimator: forward uses quantized value, backward passes gradients to encoder
        z_q = z + (z_q - z).detach()

        # Perplexity monitors codebook utilization (closer to num_embeddings is healthier)
        avg_probs = F.one_hot(encoding_indices, self.num_embeddings).float().mean(0)
        perplexity = torch.exp(-(avg_probs * torch.log(avg_probs + 1e-10)).sum())

        z_q = z_q.permute(0, 3, 1, 2).contiguous()
        encoding_indices = encoding_indices.view(z.shape[0], z.shape[1], z.shape[2])
        return z_q, vq_loss, perplexity, encoding_indices


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x):
        return x + self.block(x)


class Encoder(nn.Module):
    """Two stride=2 convolutions downsample by 4x (96 -> 48 -> 24), followed by residual blocks."""

    def __init__(self, in_channels=3, hidden_channels=128, embedding_dim=64, num_res_blocks=2):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, hidden_channels // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels // 2, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
        ]
        layers += [ResBlock(hidden_channels) for _ in range(num_res_blocks)]
        layers += [nn.Conv2d(hidden_channels, embedding_dim, kernel_size=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """Symmetric upsampling structure mirroring the Encoder, output clamped to [0, 1] via Sigmoid."""

    def __init__(self, out_channels=3, hidden_channels=128, embedding_dim=64, num_res_blocks=2):
        super().__init__()
        layers = [nn.Conv2d(embedding_dim, hidden_channels, kernel_size=3, padding=1)]
        layers += [ResBlock(hidden_channels) for _ in range(num_res_blocks)]
        layers += [
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels, hidden_channels // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels // 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class VQVAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 128,
        embedding_dim: int = 64,
        num_embeddings: int = 512,
        commitment_cost: float = 0.25,
        num_res_blocks: int = 2,
    ):
        super().__init__()
        self.encoder = Encoder(in_channels, hidden_channels, embedding_dim, num_res_blocks)
        self.quantizer = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.decoder = Decoder(in_channels, hidden_channels, embedding_dim, num_res_blocks)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        z_q, vq_loss, perplexity, indices = self.quantizer(z)
        x_recon = self.decoder(z_q)
        return x_recon, vq_loss, perplexity, indices

    @torch.no_grad()
    def encode_to_indices(self, x: torch.Tensor):
        """Encode images to discrete token indices (for training sequence models / world model)."""
        z = self.encoder(x)
        _, _, _, indices = self.quantizer(z)
        return indices

    @torch.no_grad()
    def sample(
        self,
        num_samples: int = 16,
        latent_h: int = 24,
        latent_w: int = 24,
        device: str | torch.device = "cpu",
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Generate new images by randomly sampling token indices from the codebook, then decoding.

        VQ-VAE itself has no explicit prior, so this uses a uniform random prior (each spatial
        position sampled independently and uniformly). For better generation quality, replace
        this with a trained PixelCNN / Transformer prior: generate indices with the prior
        network and call self.decode_indices().

        Args:
            num_samples:  Number of images to generate.
            latent_h/w:   Spatial size of the latent feature map (default 24x24 for 96x96 input).
            device:       Device for generation.
            temperature:  Sampling temperature; =1 uniform sampling, <1 biases toward low indices.

        Returns:
            Tensor of shape (num_samples, C, H, W), values in [0, 1].
        """
        num_tokens = latent_h * latent_w

        if temperature == 1.0:
            # Uniformly sample token indices at random
            indices = torch.randint(
                0, self.quantizer.num_embeddings,
                (num_samples * num_tokens,),
                device=device,
            )
        else:
            # Scale uniform logits by temperature to implement a soft prior
            logits = torch.zeros(num_samples * num_tokens, self.quantizer.num_embeddings, device=device)
            logits = logits / temperature
            indices = torch.multinomial(logits.softmax(dim=-1), num_samples=1).squeeze(1)

        return self.decode_indices(indices, num_samples, latent_h, latent_w)

    @torch.no_grad()
    def decode_indices(
        self,
        indices: torch.Tensor,
        num_samples: int,
        latent_h: int = 24,
        latent_w: int = 24,
    ) -> torch.Tensor:
        """Decode flattened token indices into images.

        Args:
            indices:  shape (num_samples * latent_h * latent_w,) or (num_samples, latent_h, latent_w)
        Returns:
            (num_samples, C, H, W) images in [0, 1].
        """
        indices = indices.reshape(-1)
        # Look up the corresponding embedding vectors from the codebook
        z_q = self.quantizer.embedding(indices)                           # (N*H*W, D)
        z_q = z_q.view(num_samples, latent_h, latent_w, -1)              # (N, H, W, D)
        z_q = z_q.permute(0, 3, 1, 2).contiguous()                       # (N, D, H, W)
        return self.decoder(z_q)                                           # (N, C, img_H, img_W)
