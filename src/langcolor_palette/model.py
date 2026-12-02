from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable, Optional, Sequence

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

N_COLORS = 5
COLOR_DIM = 3
TEXT_DIM = 512
HIDDEN_SIZE = 384
CLIP_MODEL = "ViT-B-32"
CLIP_REPO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
CLIP_REVISION = "1a25a446712ba5ee05982a381eed697ef9b435cf"
CLIP_SHA256 = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PositionalEncoding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        angles = torch.arange(N_COLORS, dtype=torch.float32)[:, None] * torch.exp(
            torch.arange(0, HIDDEN_SIZE, 2) * (-math.log(10000.0) / HIDDEN_SIZE)
        )
        encoding = torch.empty(N_COLORS, HIDDEN_SIZE)
        encoding[:, 0::2], encoding[:, 1::2] = angles.sin(), angles.cos()
        self.register_buffer("pe", encoding[None])

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        return queries + self.pe[:, :queries.size(1)]


class TextProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        h = HIDDEN_SIZE
        self.proj = nn.Sequential(
            nn.Linear(TEXT_DIM, 2 * h), nn.GELU(), nn.LayerNorm(2 * h),
            nn.Linear(2 * h, h), nn.GELU(),
        )
        self.token_gen = nn.Sequential(nn.Linear(TEXT_DIM, N_COLORS * h), nn.GELU())
        self.fc_mu = nn.Linear(h, h)
        self.fc_logvar = nn.Linear(h, h)

    def forward(self, features, *, sample=False, rng=None):
        tokens = self.token_gen(features).reshape(-1, N_COLORS, HIDDEN_SIZE)
        condition = self.proj(features)
        memory = self.fc_mu(tokens)
        if sample:
            logvar = self.fc_logvar(tokens).clamp(-4, 4)
            noise = torch.randn(memory.shape, device=memory.device, dtype=memory.dtype, generator=rng)
            memory = memory + logvar.mul(0.5).exp() * noise
        return memory, condition


class PaletteDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        h = HIDDEN_SIZE
        self.color_queries = nn.Parameter(torch.empty(N_COLORS, h))
        nn.init.normal_(self.color_queries, std=0.02)
        self.pos_enc = PositionalEncoding()
        self.cond_proj = nn.Linear(h, h)
        layer = nn.TransformerDecoderLayer(
            d_model=h, nhead=12, dim_feedforward=2048, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=6)
        self.output_head = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, COLOR_DIM), nn.Sigmoid(),
        )

    def forward(self, memory, condition):
        queries = self.color_queries[None] + self.cond_proj(condition)[:, None]
        return self.output_head(self.transformer(self.pos_enc(queries), memory))


class E210Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = TextProjection()
        self.decoder = PaletteDecoder()

    def forward(self, features, *, sample=False, rng=None):
        return self.decoder(*self.proj(features, sample=sample, rng=rng))


def lab_to_hex(triplet: Sequence[float]) -> str:
    """Convert the checkpoint's normalized D65 Lab to clipped sRGB."""
    lightness, a, b = map(float, triplet)
    fy = (lightness * 100 + 16) / 116
    fx = fy + (a * 256 - 128) / 500
    fz = fy - (b * 256 - 128) / 200

    def invf(t):
        return t ** 3 if t ** 3 > 0.008856 else (t - 16 / 116) / 7.787

    x, y, z = invf(fx) * 95.047 / 100, invf(fy) * 100 / 100, invf(fz) * 108.883 / 100
    rgb = (
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    )

    def byte(c):
        c = min(1.0, max(0.0, c))
        srgb = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        return round(min(1.0, max(0.0, srgb)) * 255)

    return "#" + "".join(f"{byte(c):02X}" for c in rgb)


class PaletteGenerator:
    """Generate fixed-length palettes with the archived E210 checkpoint."""

    def __init__(self, weights, *, clip_weights=None, device="auto") -> None:
        import open_clip

        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available in this PyTorch installation")

        weights = Path(weights)
        if weights.suffix != ".safetensors":
            raise ValueError("E210 weights must be a .safetensors file")
        self.generator = E210Generator()
        self.generator.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
        self.generator.eval().to(self.device)

        if clip_weights is None:
            from huggingface_hub import hf_hub_download

            clip_weights = hf_hub_download(
                CLIP_REPO, "open_clip_model.safetensors", revision=CLIP_REVISION,
            )
        clip_weights = Path(clip_weights)
        if clip_weights.suffix != ".safetensors" or sha256_file(clip_weights) != CLIP_SHA256:
            raise ValueError("CLIP weights must match the pinned OpenCLIP .safetensors file")
        self.encoder = open_clip.create_model(CLIP_MODEL, pretrained=str(clip_weights))
        del self.encoder.visual
        self.encoder.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL)

    def generate(self, text: str, *, sample: bool = False, seed: Optional[int] = None) -> list[str]:
        return self.generate_batch([text], sample=sample, seed=seed)[0]

    @torch.inference_mode()
    def generate_batch(
        self, texts: Iterable[str], *, sample: bool = False, seed: Optional[int] = None,
    ) -> list[list[str]]:
        if isinstance(texts, str):
            raise TypeError("Pass a sequence of prompts to generate_batch, or use generate")
        prompts = list(texts)
        if not prompts or any(not isinstance(text, str) or not text.strip() for text in prompts):
            raise ValueError("at least one non-empty text prompt is required")
        if seed is not None and not sample:
            raise ValueError("seed is only used with sample=True")
        rng = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        tokens = self.tokenizer(prompts).to(self.device)
        embedding = F.normalize(self.encoder.encode_text(tokens).float(), dim=-1)
        palettes = self.generator(embedding, sample=sample, rng=rng).cpu().tolist()
        return [[lab_to_hex(color) for color in palette] for palette in palettes]
