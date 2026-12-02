# LangColor Palette

Generate five sRGB HEX colors from a text prompt. LangColor E210 uses a pinned OpenCLIP text encoder and a six-layer Transformer that decodes all five colors in one pass. The package is local and has no server, API key, or telemetry.

The generator is distributed separately on [Hugging Face](https://huggingface.co/longyu1315/langcolor-palette-e210). This repository does not include the training data or generator weights. No reuse license is specified for this code or the generator. See the [model card](MODEL_CARD.md) and [related work](RELATED_WORK.md).

## Run locally

With Python 3.9+, download [langcolor-e210.safetensors](https://huggingface.co/longyu1315/langcolor-palette-e210/resolve/main/langcolor-e210.safetensors) and verify it against [weights.json](weights.json):

```bash
python -m pip install .
langcolor-palette --weights /path/to/langcolor-e210.safetensors --device cpu \
  "ocean blue summer beach"
```

```json
[
  {
    "prompt": "ocean blue summer beach",
    "palettes": [["#1E5ED9", "#2BB2DD", "#EAE1CB", "#997F5D", "#675335"]]
  }
]
```

The first run fetches the pinned [OpenCLIP base weights](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/1a25a446712ba5ee05982a381eed697ef9b435cf), approximately 577 MiB, and verifies their SHA-256 before loading. For offline use, pass `--clip-weights /path/to/open_clip_model.safetensors`. `--device auto` uses CUDA when available and CPU otherwise; the tested environment is CPU. For CUDA, install the matching PyTorch and torchvision wheels for your platform.

Pass multiple quoted prompts for a batch. To get reproducible variations in one environment, use `--sample --seed 42 --count 3`. The default is deterministic, with one palette per prompt.

## Python API

```python
from langcolor_palette import PaletteGenerator

model = PaletteGenerator("/path/to/langcolor-e210.safetensors", device="cpu")
palette = model.generate("a quiet library under amber light")
variants = model.generate_batch(["ocean blue summer beach"] * 3, sample=True, seed=42)
```

The deployed generator archive has two commonly confused versions of the inference script. This package follows the six-layer implementation that matches the checkpoint. The optional `tools/convert_e210.py` tool converts only the SHA-256-verified original checkpoint, using a restricted weight loader. See [weights.json](weights.json) for both hashes.

## Tests

```bash
python -m unittest discover -s tests -v
```

To include the offline inference tests, set `LANGCOLOR_E210_WEIGHTS` and `LANGCOLOR_CLIP_WEIGHTS` to the two local safetensors files before running the command. No weights or original training data are needed for the unit tests.
