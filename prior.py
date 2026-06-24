"""
GPT-style autoregressive Transformer prior model for modeling VQ-VAE discrete token sequences.

The prior learns P(z_1, z_2, ..., z_T) = ∏ P(z_t | z_{<t})
where each z_t is a codebook index obtained after quantization by the VQ-VAE Encoder.

A trained prior model can:
  1. Sample new token sequences from P(z), then decode via the VQ-VAE Decoder to generate new images.
  2. Evaluate the log-likelihood of a given token sequence (as an image quality metric).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention layer with causal (lower-triangular) mask."""

    def __init__(self, d_model: int, n_head: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.scale = self.d_head ** -0.5

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Lower-triangular causal mask, registered as buffer (no gradients, saved/loaded with model)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, max_seq_len, max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)

        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)  # (B, nh, T, dh)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * self.scale           # (B, nh, T, T)
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block (LayerNorm before residual)."""

    def __init__(self, d_model: int, n_head: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TransformerPrior(nn.Module):
    """
    GPT-style autoregressive prior that models a VQ-VAE discrete token map (latent_h × latent_w).

    During training, accepts the full token sequence and computes losses at all positions in
    parallel via teacher forcing. During sampling, generates tokens autoregressively, supporting
    temperature / top-k / top-p sampling strategies.

    Args:
        num_embeddings: VQ-VAE codebook size (e.g. 512).
        seq_len:        Flattened token sequence length (latent_h * latent_w, e.g. 24*24=576).
        n_layer:        Number of Transformer blocks.
        n_head:         Number of attention heads.
        d_model:        Hidden dimension.
        dropout:        Dropout probability.
    """

    def __init__(
        self,
        num_embeddings: int = 512,
        seq_len: int = 576,
        n_layer: int = 6,
        n_head: int = 8,
        d_model: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.seq_len = seq_len
        self.bos_token = num_embeddings      # Use the num_embeddings-th index outside vocab as BOS

        max_seq = seq_len + 1                # max sequence length = BOS + all tokens
        self.tok_emb = nn.Embedding(num_embeddings + 1, d_model)  # +1 for BOS
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_head, max_seq, dropout)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_embeddings, bias=False)

        self._init_weights()
        num_params = sum(p.numel() for p in self.parameters())
        print(f"TransformerPrior parameters: {num_params / 1e6:.2f}M")

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            idx: (B, T) long token sequence, first element is BOS.
        Returns:
            logits: (B, T, num_embeddings)
        """
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)  # (1, T)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))  # (B, T, num_embeddings)

    @torch.no_grad()
    def sample(
        self,
        num_samples: int = 16,
        latent_h: int = 24,
        latent_w: int = 24,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Autoregressively sample token index sequences from the prior distribution.

        Algorithm:
          1. Start from [BOS] and predict the next token step by step.
          2. At each step, run a forward pass with the current sequence and take the logits at the last position.
          3. Apply temperature / top-k / top-p truncation to the logits, then sample via softmax.

        Args:
            num_samples: Number of samples to generate.
            latent_h/w:  Spatial size of the latent feature map (corresponds to VQ-VAE latent grid).
            temperature: Sampling temperature. >1 more random, <1 more focused, =1 original distribution.
            top_k:       Sample only from the top-k highest-probability tokens (None for no truncation).
            top_p:       Nucleus sampling — sample only from tokens whose cumulative probability <= p.
            device:      Inference device.

        Returns:
            indices: (num_samples, latent_h, latent_w) long token indices.
        """
        self.eval()
        seq_len = latent_h * latent_w

        # Initialize: all start from BOS token
        generated = torch.full(
            (num_samples, 1), self.bos_token, dtype=torch.long, device=device
        )

        for _ in range(seq_len):
            # Only need the logits at the last position (predicting the next token)
            logits = self(generated)[:, -1, :]          # (B, num_embeddings)
            logits = logits / max(temperature, 1e-8)

            # ── Top-k truncation ─────────────────────────────────────────────
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                kth_val = logits.topk(k).values[:, -1, None]
                logits[logits < kth_val] = float("-inf")

            # ── Top-p (nucleus) truncation ───────────────────────────────────
            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                # Keep tokens just until cumulative probability exceeds top_p, set rest to -inf
                to_remove = (cum_probs - sorted_probs) > top_p
                sorted_logits[to_remove] = float("-inf")
                # Restore logits in original order
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)   # (B, 1)
            generated = torch.cat([generated, next_tok], dim=1)

        # Remove BOS and reshape to spatial shape
        return generated[:, 1:].view(num_samples, latent_h, latent_w)
