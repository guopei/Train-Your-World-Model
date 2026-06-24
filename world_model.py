"""
Action-Conditioned World Model Prior.

Given the VQ-VAE token map of the current frame (latent_h × latent_w) and the executed action
(continuous vector), autoregressively generate the token map of the next frame, then decode it
through the VQ-VAE Decoder to pixel images.

Architecture: Encoder-Decoder Transformer
─────────────────────────────────────────────────────────────────────────────
Encoder (bidirectional attention):
  Input: [action embedding | current frame token_1 ... token_T]   length T+1
  Role: full bidirectional attention over the entire context, extracting rich conditional representations.

Decoder (causal attention + cross-attention):
  Input: [BOS | next frame token_1 ... token_{T-1}]    max length T+1
  Role: autoregressively predict each token of the next frame via
             causal self-attention (only sees history) +
             cross-attention (sees Encoder output)
─────────────────────────────────────────────────────────────────────────────
Training: Teacher-forcing, cross-entropy loss.
Inference: Autoregressive step-by-step sampling, supports temperature / top-k / top-p.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Encoder block (bidirectional self-attention) ────────────────────────────

class EncoderBlock(nn.Module):
    """Pre-LN bidirectional attention Transformer block."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        h, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + self.drop(h)
        x = x + self.ff(self.ln2(x))
        return x


# ── Decoder block (causal self-attention + cross-attention) ─────────────────

class DecoderBlock(nn.Module):
    """Pre-LN causal self-attention + cross-attention over Encoder output block."""

    def __init__(self, d_model: int, n_head: int, max_dec_len: int, dropout: float = 0.1):
        super().__init__()
        # 1. Causal self-attention
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )
        # 2. Cross-attention over Encoder context
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )
        # 3. FFN
        self.ln3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

        # Upper triangular bool mask: True positions are masked (cannot attend to future tokens)
        causal = torch.ones(max_dec_len, max_dec_len, dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("causal_mask", causal)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        mask = self.causal_mask[:T, :T]

        # Causal self-attention
        h = self.ln1(x)
        h, _ = self.self_attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.drop(h)

        # Cross-attention (full attention over Encoder output)
        h = self.ln2(x)
        h, _ = self.cross_attn(h, context, context, need_weights=False)
        x = x + self.drop(h)

        x = x + self.ff(self.ln3(x))
        return x


# ── World model prior ────────────────────────────────────────────────────────

class WorldModelPrior(nn.Module):
    """
    Action-conditioned encoder-decoder world model prior.

    Args:
        num_embeddings: VQ-VAE codebook size (e.g. 512).
        seq_len:        Flattened token sequence length (latent_h * latent_w, e.g. 24*24=576).
        action_dim:     Action dimension (CarRacing continuous action is 3: steering/gas/brake).
        n_enc_layer:    Number of Encoder layers.
        n_dec_layer:    Number of Decoder layers.
        n_head:         Number of attention heads.
        d_model:        Hidden dimension.
        dropout:        Dropout probability.
    """

    def __init__(
        self,
        num_embeddings: int = 512,
        seq_len: int = 576,
        action_dim: int = 3,
        n_enc_layer: int = 4,
        n_dec_layer: int = 4,
        n_head: int = 4,
        d_model: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.seq_len = seq_len
        self.bos_token = num_embeddings   # BOS uses the num_embeddings-th index outside the vocab

        enc_seq = seq_len + 1             # action token (1) + frame tokens (seq_len)

        # ── Encoder ─────────────────────────────────────────────────────────
        self.action_embed  = nn.Linear(action_dim, d_model)
        self.enc_tok_embed = nn.Embedding(num_embeddings, d_model)
        self.enc_pos_embed = nn.Embedding(enc_seq, d_model)
        self.enc_blocks    = nn.ModuleList([
            EncoderBlock(d_model, n_head, dropout) for _ in range(n_enc_layer)
        ])
        self.enc_ln = nn.LayerNorm(d_model)

        # ── Decoder ─────────────────────────────────────────────────────────
        dec_seq = seq_len + 1             # BOS (1) + next frame tokens (seq_len)
        self.dec_tok_embed = nn.Embedding(num_embeddings + 1, d_model)   # +1 for BOS
        self.dec_pos_embed = nn.Embedding(dec_seq, d_model)
        self.dec_blocks    = nn.ModuleList([
            DecoderBlock(d_model, n_head, dec_seq, dropout) for _ in range(n_dec_layer)
        ])
        self.dec_ln = nn.LayerNorm(d_model)
        self.head   = nn.Linear(d_model, num_embeddings, bias=False)

        self._init_weights()
        nparams = sum(p.numel() for p in self.parameters())
        print(f"WorldModelPrior parameters: {nparams / 1e6:.2f}M")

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

    # ── Encoder ─────────────────────────────────────────────────────────────

    def encode(self, frame_tokens: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Encode the current frame token map and action vector into a context sequence for the Decoder.

        Args:
            frame_tokens: (B, latent_h, latent_w) current frame token indices (int64)
            action:       (B, action_dim) normalized action vector (float32)
        Returns:
            context: (B, seq_len+1, d_model)
        """
        B = frame_tokens.shape[0]
        tokens_flat = frame_tokens.reshape(B, -1)              # (B, T)

        tok_emb = self.enc_tok_embed(tokens_flat)              # (B, T, d)
        act_emb = self.action_embed(action).unsqueeze(1)       # (B, 1, d)
        x = torch.cat([act_emb, tok_emb], dim=1)              # (B, T+1, d)

        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        x = x + self.enc_pos_embed(pos)

        for block in self.enc_blocks:
            x = block(x)
        return self.enc_ln(x)                                  # (B, T+1, d)

    # ── Decoder ─────────────────────────────────────────────────────────────

    def decode(self, context: torch.Tensor, dec_input: torch.Tensor) -> torch.Tensor:
        """
        Args:
            context:   (B, T_enc, d_model) Encoder output
            dec_input: (B, T_dec) Decoder input (token sequence starting with BOS)
        Returns:
            logits: (B, T_dec, num_embeddings)
        """
        B, T = dec_input.shape
        pos = torch.arange(T, device=dec_input.device).unsqueeze(0)
        x = self.dec_tok_embed(dec_input) + self.dec_pos_embed(pos)

        for block in self.dec_blocks:
            x = block(x, context)
        return self.head(self.dec_ln(x))                       # (B, T, V)

    # ── Training forward (teacher-forcing) ──────────────────────────────────

    def forward(
        self,
        frame_t_tokens: torch.Tensor,
        action: torch.Tensor,
        frame_next_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forcing forward pass, used during training.

        Args:
            frame_t_tokens:    (B, H, W) current frame token map (int64)
            action:            (B, action_dim) action (float32)
            frame_next_tokens: (B, H, W) next frame token map (int64, supervision signal)
        Returns:
            logits: (B, seq_len, num_embeddings), corresponding to frame_next_tokens.view(B,-1)
        """
        B = frame_t_tokens.shape[0]
        context = self.encode(frame_t_tokens, action)           # (B, T+1, d)

        next_flat = frame_next_tokens.reshape(B, -1)            # (B, T)
        bos = torch.full(
            (B, 1), self.bos_token, dtype=torch.long, device=next_flat.device
        )
        dec_inp = torch.cat([bos, next_flat[:, :-1]], dim=1)   # (B, T)  teacher-forcing input

        return self.decode(context, dec_inp)                    # (B, T, V)

    # ── Inference sampling ───────────────────────────────────────────────────

    @torch.no_grad()
    def sample(
        self,
        frame_t_tokens: torch.Tensor,
        action: torch.Tensor,
        latent_h: int = 24,
        latent_w: int = 24,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Given the current frame tokens and action, autoregressively sample the next frame tokens.

        Args:
            frame_t_tokens: (B, latent_h, latent_w) current frame token map
            action:         (B, action_dim) action vector
            temperature:    Sampling temperature (>1 more random, <1 more focused)
            top_k:          Top-k truncation (None for no truncation)
            top_p:          Nucleus sampling threshold (None for no truncation)
        Returns:
            indices: (B, latent_h, latent_w) next frame token map
        """
        self.eval()
        device = frame_t_tokens.device
        B = frame_t_tokens.shape[0]

        # Encode the entire current frame context once (reused at each decode step)
        context = self.encode(frame_t_tokens, action)            # (B, T+1, d)

        generated = torch.full(
            (B, 1), self.bos_token, dtype=torch.long, device=device
        )

        for _ in range(latent_h * latent_w):
            logits = self.decode(context, generated)[:, -1, :]  # (B, V)
            logits = logits / max(temperature, 1e-8)

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                kth = logits.topk(k).values[:, -1, None]
                logits[logits < kth] = float("-inf")

            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                to_remove = (cum - probs) > top_p
                sorted_logits[to_remove] = float("-inf")
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)  # (B, 1)
            generated = torch.cat([generated, next_tok], dim=1)

        return generated[:, 1:].view(B, latent_h, latent_w)
