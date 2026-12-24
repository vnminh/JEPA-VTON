"""FLUX.2 klein as a try-on DiT: [noisy person | agnostic | pose | garment] in one sequence."""

from pathlib import Path

import torch
import torch.nn as nn
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline, compute_empirical_mu
from peft import LoraConfig

PATCH = 16
CONDITIONS = ("agnostic", "pose", "garment")  # garment is always last
# Attention layers only. In single blocks Q, K, V and the MLP share one fused Linear, so LoRA covers both.
LORA_TARGETS = (
    r"transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
    r"|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out)"
)
TINY = dict(
    in_channels=128, num_layers=1, num_single_layers=3, attention_head_dim=32, num_attention_heads=4,
    joint_attention_dim=64, axes_dims_rope=(8, 8, 8, 8), guidance_embeds=False, rope_theta=2000,
)


def make_ids(grid, text_len, n_cond=len(CONDITIONS)):
    """Same (T, H, W, L) layout as Flux2KleinPipeline: noisy image at T=0, references at T=10, 20, ..."""
    h, w = grid
    def image(t):
        return torch.cartesian_prod(torch.tensor([t]), torch.arange(h), torch.arange(w), torch.arange(1))
    zero = torch.arange(1)
    txt = torch.cartesian_prod(zero, zero, zero, torch.arange(text_len))
    return torch.cat([image(10 * i) for i in range(n_cond + 1)]), txt


class TryOnDiT(nn.Module):
    def __init__(self, transformer, grid, text_len, lora_rank=32, gradient_checkpointing=True):
        super().__init__()
        self.transformer = transformer
        self.grid, self.n_tok = tuple(grid), grid[0] * grid[1]
        img_ids, txt_ids = make_ids(grid, text_len)
        self.register_buffer("img_ids", img_ids, persistent=False)
        self.register_buffer("txt_ids", txt_ids, persistent=False)

        transformer.requires_grad_(False)
        transformer.add_adapter(
            LoraConfig(r=lora_rank, lora_alpha=lora_rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS)
        )
        for p in self.lora_parameters():
            p.data = p.data.float()
        if gradient_checkpointing:
            transformer.enable_gradient_checkpointing()

        self._capture, self._store = frozenset(), {}
        n_double = len(transformer.transformer_blocks)
        blocks = [*transformer.transformer_blocks, *transformer.single_transformer_blocks]
        self.n_blocks = len(blocks)
        self._blocks, self._hooks = blocks, {}  # plain list on purpose: the blocks are registered in transformer
        for i, block in enumerate(blocks):
            # Double blocks normalise the image stream alone; single blocks see text + image.
            offset = 0 if i < n_double else text_len
            self._hooks[i] = (
                block.attn.norm_q.register_forward_hook(self._hook(i, "q", offset)),
                block.attn.norm_k.register_forward_hook(self._hook(i, "k", offset + len(CONDITIONS) * self.n_tok)),
            )

    def compile_blocks(self, keep=()):
        """torch.compile every block except `keep`; only those can be captured afterwards."""
        for i, block in enumerate(self._blocks):
            if i not in keep and i in self._hooks:
                for h in self._hooks.pop(i):
                    h.remove()
                block.compile()

    def _hook(self, block, name, start):
        def hook(module, args, out):
            # Not stored when gradient checkpointing re-runs the block in backward (_capture is empty then).
            if block in self._capture:
                self._store[block, name] = out[:, start:start + self.n_tok]
        return hook

    def lora_parameters(self):
        return [p for p in self.transformer.parameters() if p.requires_grad]

    def lora_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.transformer.named_parameters() if p.requires_grad}

    def load_lora(self, state):
        own = {n: p for n, p in self.transformer.named_parameters() if p.requires_grad}
        if own.keys() != state.keys():
            raise ValueError(f"LoRA keys differ: {sorted(own.keys() ^ state.keys())[:4]}")
        with torch.no_grad():
            for n, p in own.items():
                p.copy_(state[n])

    def _rope(self, x, ids):
        return apply_rotary_emb(x, self.transformer.pos_embed(ids), sequence_dim=1)

    def forward(self, x_t, cond, t, text, capture=()):
        """
        x_t: [B, N, 128]; cond: [B, 3, N, 128] ordered as CONDITIONS; t: [B] in [0, 1]; text: [1, L, D].
        Returns velocity [B, N, 128] and {block: (q, k)}, q/k: [B, H, N, d] after QK-norm and RoPE.
        """
        b = x_t.shape[0]
        if not set(capture) <= self._hooks.keys():
            raise ValueError("Cannot capture compiled blocks, list them in compile_blocks(keep=...)")
        self._capture, self._store = frozenset(capture), {}
        try:
            v = self.transformer(
                hidden_states=torch.cat([x_t, cond.flatten(1, 2)], dim=1),
                encoder_hidden_states=text.expand(b, -1, -1),
                timestep=t, img_ids=self.img_ids, txt_ids=self.txt_ids, return_dict=False,
            )[0][:, :self.n_tok]
        finally:
            store, self._capture, self._store = self._store, frozenset(), {}
        qk = {}
        for i in capture:
            q = self._rope(store[i, "q"], self.img_ids[:self.n_tok])
            k = self._rope(store[i, "k"], self.img_ids[-self.n_tok:])
            qk[i] = (q.transpose(1, 2), k.transpose(1, 2))
        return v, qk


def token_grid(cfg):
    h, w = cfg.data.height, cfg.data.width
    if h % PATCH or w % PATCH:
        raise ValueError("height and width must be multiples of 16")
    return h // PATCH, w // PATCH


def build_model(cfg, device):
    if cfg.model.tiny:
        torch.manual_seed(0)
        tr = Flux2Transformer2DModel(**TINY)
    else:
        tr = Flux2Transformer2DModel.from_pretrained(cfg.model.repo, subfolder="transformer", torch_dtype=torch.bfloat16)
    torch.manual_seed(cfg.train.seed)  # LoRA init
    model = TryOnDiT(tr, token_grid(cfg), cfg.model.text_len, cfg.model.lora_rank, cfg.model.gradient_checkpointing)
    return model.to(device)


class VAE:
    """Images in [-1, 1] <-> normalised tokens [B, N, 128]."""

    def __init__(self, repo, device, dtype=torch.float32):
        self.vae = AutoencoderKLFlux2.from_pretrained(repo, subfolder="vae", torch_dtype=dtype).to(device).eval()
        self.vae.requires_grad_(False)
        self.device, self.dtype = device, dtype
        bn = self.vae.bn
        self.mean = bn.running_mean.view(1, -1, 1, 1)
        self.std = (bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).sqrt()

    @torch.no_grad()
    def encode(self, x):
        z = self.vae.encode(x.to(self.device, self.dtype)).latent_dist.mode()
        z = (Flux2KleinPipeline._patchify_latents(z) - self.mean) / self.std
        return z.flatten(2).transpose(1, 2).float()

    @torch.no_grad()
    def decode(self, tokens, grid):
        z = tokens.transpose(1, 2).unflatten(2, tuple(grid)).to(self.device, self.dtype)
        z = Flux2KleinPipeline._unpatchify_latents(z * self.std + self.mean)
        return self.vae.decode(z, return_dict=False)[0].float().clamp(-1, 1)


@torch.no_grad()
def encode_prompt(cfg, device):
    """The prompt never changes, so this runs once and the text encoder is freed."""
    if cfg.model.tiny:
        return torch.randn(1, cfg.model.text_len, TINY["joint_attention_dim"], generator=torch.Generator().manual_seed(0))
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(cfg.model.repo, subfolder="tokenizer")
    enc = Qwen3ForCausalLM.from_pretrained(cfg.model.repo, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device)
    out = Flux2KleinPipeline._get_qwen3_prompt_embeds(enc, tok, cfg.model.prompt, max_sequence_length=cfg.model.text_len)
    return out.float().cpu()


def load_prompt(cfg, device):
    path = Path(cfg.paths.cache) / "prompt.pt"
    saved = torch.load(path)
    if (saved["prompt"], saved["text_len"], saved["tiny"]) != (cfg.model.prompt, cfg.model.text_len, cfg.model.tiny):
        raise ValueError("Cached prompt does not match the config, delete cache/prompt.pt and rerun scripts/precompute.py")
    return saved["embeds"].to(device)


def sample_noise(seeds, shape):
    """One CPU generator per image, so a result does not depend on batch size or on the model variant."""
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(s)) for s in seeds])


@torch.no_grad()
def generate(model, cond, text, seeds, steps):
    """Euler sampling with the same shifted schedule as Flux2KleinPipeline, no CFG (the prompt is constant)."""
    device = cond.device
    s = torch.linspace(1.0, 1.0 / steps, steps)
    mu = torch.tensor(compute_empirical_mu(model.n_tok, steps)).exp()
    s = torch.cat([mu / (mu + 1 / s - 1), torch.zeros(1)]).to(device)
    x = sample_noise(seeds, (model.n_tok, cond.shape[-1])).to(device)
    for i in range(steps):
        with torch.autocast(device.type, torch.bfloat16):
            v, _ = model(x, cond, s[i].expand(len(x)), text)
        x = x + (s[i + 1] - s[i]) * v.float()
    return x
