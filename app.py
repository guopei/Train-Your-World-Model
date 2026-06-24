"""
Gradio Web Demo — CarRacing VQ-VAE + Prior + World Model

Launch:
    python app.py               # local, visit http://localhost:7860
    python app.py --share       # generate a public Gradio temporary link (valid 72 hours)

Deploy to Hugging Face Spaces:
    Upload the entire project folder, select Gradio SDK in Space settings,
    HF will auto-install requirements.txt and run app.py.
"""

import argparse
import os

import gradio as gr
import numpy as np
import torch
from PIL import Image

from model import VQVAE
from prior import TransformerPrior
from world_model import WorldModelPrior

# ── Config (must match training hyperparameters) ──────────────────────────────
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_SIZE     = 24
NUM_EMBEDDINGS  = 512
EMBEDDING_DIM   = 64
HIDDEN_CHANNELS = 128
ACTION_DIM      = 3

VQVAE_CKPT  = "checkpoints/vqvae_best.pt"
PRIOR_CKPT  = "checkpoints/prior/prior_best.pt"
WM_CKPT     = "checkpoints/world_model/wm_best.pt"


# ── Model loading ─────────────────────────────────────────────────────────────

def _load(model, path, label):
    if path and os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        print(f"✓ {label} loaded from {path}")
    else:
        print(f"⚠ {label} weights not found ({path}), using random initialization for demo)")
    return model.eval().to(DEVICE)


vqvae = _load(
    VQVAE(in_channels=3, hidden_channels=HIDDEN_CHANNELS,
          embedding_dim=EMBEDDING_DIM, num_embeddings=NUM_EMBEDDINGS),
    VQVAE_CKPT, "VQ-VAE",
)
prior = _load(
    TransformerPrior(num_embeddings=NUM_EMBEDDINGS, seq_len=LATENT_SIZE**2),
    PRIOR_CKPT, "TransformerPrior",
)
world_model = _load(
    WorldModelPrior(num_embeddings=NUM_EMBEDDINGS, seq_len=LATENT_SIZE**2,
                    action_dim=ACTION_DIM),
    WM_CKPT, "WorldModelPrior",
)
print(f"Inference device: {DEVICE}")


# ── Utility functions ─────────────────────────────────────────────────────────

def _to_tensor(pil_img: Image.Image) -> torch.Tensor:
    """PIL (H,W,3) -> tensor (1,3,96,96) in [0,1]"""
    img = pil_img.convert("RGB").resize((96, 96), Image.LANCZOS)
    x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1) / 255.0
    return x.unsqueeze(0).to(DEVICE)


def _to_pil(t: torch.Tensor) -> Image.Image:
    """tensor (C,H,W) in [0,1] -> PIL"""
    arr = (t.clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def _token_heatmap(indices: torch.Tensor, size: int = 192) -> Image.Image:
    """(H,W) int -> colormap PIL, pixel color represents codebook index position."""
    norm = indices.cpu().float().numpy() / NUM_EMBEDDINGS          # [0, 1]
    # Use matplotlib turbo colormap
    import matplotlib.pyplot as plt
    rgba = plt.colormaps["turbo"](norm)
    rgb  = (rgba[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((size, size), Image.NEAREST)


def _grid(images: list[Image.Image], cols: int = 4) -> Image.Image:
    """Arrange a list of PIL Images into a grid."""
    n    = len(images)
    rows = (n + cols - 1) // cols
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w, rows * h), (240, 240, 240))
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        grid.paste(img, (c * w, r * h))
    return grid


# ── Tab 1: VQ-VAE Reconstruction ─────────────────────────────────────────────

def fn_reconstruct(pil_img):
    if pil_img is None:
        return None, None, "Please upload an image first"
    x = _to_tensor(pil_img)
    with torch.no_grad():
        x_recon, vq_loss, perplexity, indices = vqvae(x)
    recon    = _to_pil(x_recon[0])
    tok_map  = _token_heatmap(indices[0])
    info = (f"Reconstruction MSE: {((x_recon - x)**2).mean().item():.4f}  |  "
            f"VQ loss: {vq_loss.item():.4f}  |  "
            f"Perplexity: {perplexity.item():.1f}  |  "
            f"Distinct tokens used: {indices[0].unique().numel()} / {NUM_EMBEDDINGS}")
    return recon, tok_map, info


# ── Tab 2: Unconditional Generation (Prior) ───────────────────────────────────

def fn_generate(num_samples, temperature, top_k, top_p_enable, top_p):
    n    = int(num_samples)
    tk   = int(top_k)
    tp   = float(top_p) if top_p_enable else None
    with torch.no_grad():
        indices = prior.sample(
            num_samples=n,
            latent_h=LATENT_SIZE, latent_w=LATENT_SIZE,
            temperature=float(temperature),
            top_k=tk, top_p=tp,
            device=DEVICE,
        )
        imgs_t = vqvae.decode_indices(indices, n, LATENT_SIZE, LATENT_SIZE)
    pil_list = [_to_pil(imgs_t[i]).resize((128, 128)) for i in range(n)]
    return _grid(pil_list, cols=min(4, n))


# ── Tab 3: World Model Sequential Prediction ──────────────────────────────────

def fn_predict(pil_img, steering, gas, brake, n_steps,
               temperature, top_k, top_p_enable, top_p, token_state):
    tokens_np = token_state.get("tokens") if token_state else None
    step      = token_state.get("step", 0)  if token_state else 0

    # ── Determine starting frame tokens ──────────────────────────────────────
    if tokens_np is None:
        if pil_img is None:
            return None, None, None, None, "Please upload a starting frame image first", token_state
        with torch.no_grad():
            frame_t_idx = vqvae.encode_to_indices(_to_tensor(pil_img))
        source = "Starting from: uploaded image"
    else:
        frame_t_idx = torch.from_numpy(tokens_np).unsqueeze(0).to(DEVICE)
        source = f"Starting from: step {step} prediction (continuous rollout)"

    action = torch.tensor([[float(steering), float(gas), float(brake)]],
                          dtype=torch.float32, device=DEVICE)
    tp = float(top_p) if top_p_enable else None
    n  = int(n_steps)

    # ── Multi-step prediction ─────────────────────────────────────────────────
    orig_idx = frame_t_idx.clone()
    strip_frames = []
    curr_idx     = frame_t_idx

    with torch.no_grad():
        init_img = vqvae.decode_indices(curr_idx, 1, LATENT_SIZE, LATENT_SIZE)

        for _ in range(n):
            next_idx = world_model.sample(
                frame_t_tokens=curr_idx, action=action,
                latent_h=LATENT_SIZE, latent_w=LATENT_SIZE,
                temperature=float(temperature),
                top_k=int(top_k), top_p=tp,
            )
            decoded = vqvae.decode_indices(next_idx, 1, LATENT_SIZE, LATENT_SIZE)
            strip_frames.append(_to_pil(decoded[0]).resize((96, 96)))
            curr_idx = next_idx

        final_img = vqvae.decode_indices(curr_idx, 1, LATENT_SIZE, LATENT_SIZE)

        # Amplified difference image (x8, to make small pixel changes visible)
        diff = ((final_img - init_img).abs() * 8).clamp(0, 1)
        diff_pil = _to_pil(diff[0])

    # Changed token heatmap (red=changed position, dark=unchanged)
    changed = (curr_idx[0] != orig_idx[0]).cpu().numpy().astype(np.float32)  # (H, W)
    heat    = np.stack([changed, np.zeros_like(changed), 1 - changed], axis=-1)
    change_pil = Image.fromarray((heat * 255).astype(np.uint8)).resize(
        (192, 192), Image.NEAREST)

    # Frame strip
    cols        = min(n, 8)
    strip_pil   = _grid(strip_frames, cols=cols)

    change_pct  = changed.mean() * 100
    info = (
        f"Steps {step + 1} ~ {step + n}  |  {source}\n"
        f"Action: steering={steering:.2f}  gas={gas:.2f}  brake={brake:.2f}\n"
        f"Token change rate: {change_pct:.1f}%  ({int(changed.sum())}/{LATENT_SIZE**2} tokens changed)\n"
        f"  -> Low change rate means the model predicts small inter-frame differences "
        f"(try increasing temperature or steps to observe cumulative effects)"
    )

    new_state = {"tokens": curr_idx[0].cpu().numpy(), "step": step + n}
    return (
        _to_pil(init_img[0]),   # starting frame
        _to_pil(final_img[0]),  # final predicted frame
        strip_pil,              # intermediate frame strip
        diff_pil,               # amplified difference image
        change_pil,             # changed token position map
        info,
        new_state,
    )


def fn_reset():
    return {"tokens": None, "step": 0}


# ── Gradio interface ──────────────────────────────────────────────────────────

CSS = """
.info-box {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    font-family: monospace;
}
"""

with gr.Blocks(css=CSS, title="CarRacing World Model") as demo:

    gr.Markdown("# 🏎️ CarRacing VQ-VAE World Model Demo")
    gr.Markdown(
        "**VQ-VAE** (frame compressor) + **Transformer Prior** (unconditional generation)"
        " + **World Model** (action-conditioned next frame prediction)\n\n"
        f"Inference device: `{DEVICE}` | Codebook size: {NUM_EMBEDDINGS} | Latent grid: {LATENT_SIZE}×{LATENT_SIZE}"
    )

    # ── Tab 1 ──────────────────────────────────────────────────────────────
    with gr.Tab("🔁 VQ-VAE Reconstruction"):
        gr.Markdown("Upload a racing screenshot to see the VQ-VAE pixel reconstruction and discrete Codebook Token distribution.")
        with gr.Row():
            with gr.Column(scale=1):
                t1_input = gr.Image(type="pil", label="Input Frame")
                t1_btn   = gr.Button("Reconstruct", variant="primary")
            with gr.Column(scale=1):
                t1_recon = gr.Image(label="VQ-VAE Reconstruction")
            with gr.Column(scale=1):
                t1_token = gr.Image(label="Token Distribution Heatmap (color = Token ID)")
        t1_info = gr.Textbox(label="Quantization Metrics", interactive=False, elem_classes="info-box")
        t1_btn.click(fn_reconstruct, inputs=t1_input, outputs=[t1_recon, t1_token, t1_info])

    # ── Tab 2 ──────────────────────────────────────────────────────────────
    with gr.Tab("✨ Unconditional Generation (Prior)"):
        gr.Markdown(
            "The Transformer Prior starts from a BOS token and autoregressively samples 576 discrete tokens, "
            "then decodes them via the VQ-VAE Decoder into brand-new racing scene images."
        )
        with gr.Row():
            with gr.Column(scale=1):
                t2_n    = gr.Slider(1, 16, value=8, step=1, label="Number of samples")
                t2_temp = gr.Slider(0.1, 2.0, value=1.0, step=0.1, label="Temperature (↑ more random)")
                t2_topk = gr.Slider(1, 512, value=100, step=1, label="Top-k truncation")
                with gr.Row():
                    t2_top_p_en = gr.Checkbox(label="Enable Top-p (Nucleus)", value=False)
                    t2_top_p    = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p threshold")
                t2_btn = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                t2_out = gr.Image(label="Generated results (each image is a fresh sample)")
        t2_btn.click(
            fn_generate,
            inputs=[t2_n, t2_temp, t2_topk, t2_top_p_en, t2_top_p],
            outputs=t2_out,
        )

    # ── Tab 3 ──────────────────────────────────────────────────────────────
    with gr.Tab("🌍 World Model Sequential Prediction"):
        gr.Markdown(
            "Upload a starting frame, set an action and **prediction steps**, click to roll forward N steps.\n"
            "- **Frame strip**: intermediate result at each step\n"
            "- **Amplified difference** (×8): makes tiny pixel changes visible\n"
            "- **Changed token map**: red=changed position, dark=unchanged position"
        )
        t3_state = gr.State({"tokens": None, "step": 0})

        with gr.Row():
            with gr.Column(scale=1):
                t3_input  = gr.Image(type="pil", label="Starting frame (used only on first click)")
                t3_steer  = gr.Slider(-1.0, 1.0, value=0.0,  step=0.05, label="Steering")
                t3_gas    = gr.Slider( 0.0, 1.0, value=0.5,  step=0.05, label="Gas")
                t3_brake  = gr.Slider( 0.0, 1.0, value=0.0,  step=0.05, label="Brake")
                t3_nsteps = gr.Slider(1, 20, value=5, step=1,
                                      label="Prediction steps (more steps = more accumulated change)")
                t3_temp   = gr.Slider( 0.1, 2.0, value=1.0,  step=0.1,  label="Temperature")
                t3_topk   = gr.Slider(   1, 512, value=100,  step=1,    label="Top-k")
                with gr.Row():
                    t3_tp_en = gr.Checkbox(label="Enable Top-p", value=False)
                    t3_tp    = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p")
                with gr.Row():
                    t3_btn   = gr.Button("Predict N steps →", variant="primary")
                    t3_reset = gr.Button("🔄 Reset")

            with gr.Column(scale=2):
                with gr.Row():
                    t3_curr = gr.Image(label="Starting frame")
                    t3_pred = gr.Image(label="Final predicted frame (after N steps)")
                t3_strip = gr.Image(label="Intermediate frame strip (left to right, one cell per step)")

            with gr.Column(scale=1):
                t3_diff   = gr.Image(label="Amplified difference (pixel diff ×8)")
                t3_cmap   = gr.Image(label="Changed token map (red=changed, blue=unchanged)")
                t3_info   = gr.Textbox(label="Diagnostics", interactive=False,
                                       lines=5, elem_classes="info-box")

        t3_btn.click(
            fn_predict,
            inputs=[t3_input, t3_steer, t3_gas, t3_brake, t3_nsteps,
                    t3_temp, t3_topk, t3_tp_en, t3_tp, t3_state],
            outputs=[t3_curr, t3_pred, t3_strip, t3_diff, t3_cmap, t3_info, t3_state],
        )
        t3_reset.click(fn_reset, inputs=[], outputs=[t3_state])

    gr.Markdown(
        "---\n"
        "**References**: VQ-VAE ([van den Oord et al., 2017](https://arxiv.org/abs/1711.00937)) · "
        "GPT ([Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf))"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share",  action="store_true", help="generate a public temporary link (valid 72 hours)")
    parser.add_argument("--port",   type=int, default=7860)
    parser.add_argument("--host",   type=str, default="0.0.0.0")
    args = parser.parse_args()

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
