# 🎨 LangColor Palette

**Describe a mood. Steer the colors. Get five HEX values.** LangColor runs locally on CPU without an API key or a GPU.

[🎯 Color control](#color-control) · [⚡ Quickstart](#run-locally) · [🖼️ Gallery](#example-gallery) · [🤗 Weights](https://huggingface.co/longyu1315/langcolor-palette)

![A bright blue wave breaking onto a sandy summer beach](examples/summer-coast.jpg)

🌊 `ocean blue summer beach` → `#1E5ED9` `#2BB2DD` `#EAE1CB` `#997F5D` `#675335`

## Color control

🎯 Append a color name as **`description;color name`**, for example `ocean blue summer beach;red`. The public model uses the whole string as a prompt: this is color guidance, **not an exact HEX lock**. In the example below, `;red` introduces `#FB041B`; putting `;#FF0000` in the prompt does not guarantee `#FF0000` in the result.

![Actual swatches for the beach prompt with no hint and with red, blue or green appended](examples/color-directions.png)

⚡ **16 ms median warm inference on CPU.** On an Apple M4, with two PyTorch threads and the weights already loaded, 60 single-prompt runs measured 16.0 ms median and 16.5 ms p95. Peak process RSS, including loading, was about 1.52 GiB. The generator download is about 72 MiB, plus a separate 577 MiB OpenCLIP encoder. The cached model loaded in 3.6 s in this run, excluding Python and PyTorch imports.

## Run locally

From a checkout of this repository, use Python 3.11 (tested). Download [the generator weights](https://huggingface.co/longyu1315/langcolor-palette/resolve/main/langcolor-e210.safetensors) and verify the SHA-256 in [weights.json](weights.json).

```bash
python -m pip install .
langcolor-palette --weights /path/to/langcolor-e210.safetensors --device cpu \
  "ocean blue summer beach;red"
```

```json
[
  {
    "prompt": "ocean blue summer beach;red",
    "palettes": [["#FB041B", "#F99300", "#F5FFFF", "#25C3D3", "#225F7C"]]
  }
]
```

The first run fetches the pinned [OpenCLIP base weights](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/1a25a446712ba5ee05982a381eed697ef9b435cf), approximately 577 MiB, and verifies their SHA-256 before loading. For offline use, pass `--clip-weights /path/to/open_clip_model.safetensors`. `--device auto` uses CUDA when available and CPU otherwise; the tested environment is CPU. For CUDA, install the matching PyTorch and torchvision wheels for your platform.

Pass multiple quoted prompts for a batch. To get reproducible variations in one environment, use `--sample --seed 42 --count 3`. The default is deterministic, with one palette per prompt.

## Example gallery

| 🏺 Terracotta studio | 🌃 Neon city |
| --- | --- |
| ![Three terracotta vessels on warm sandstone](examples/terracotta-studio.jpg) | ![Rain-wet city passage lit by pink and blue neon](examples/neon-city.jpg) |
| `terracotta pottery and warm sand` | `neon pink and electric blue in a city at night` |
| `#FDCB64` `#E08F46` `#BD6637` `#AA5630` `#84462A` | `#A800C1` `#2DA4F6` `#100021` `#FF00DC` `#FF0084` |

![Six text prompts and their five-color LangColor palettes](examples/palette-gallery.png)

The illustrated swatches show the released model's CPU outputs in order. The beach, studio and city images are separately created AI mood references. LangColor takes text and returns colors; it neither analyzes the photos nor generates them.

### 🎲 Try the prompts or sample alternatives

After installation, run these commands from the directory containing the downloaded `langcolor-e210.safetensors`:

```bash
langcolor-palette --weights langcolor-e210.safetensors --device cpu \
  "ocean blue summer beach" \
  "moss green forest after the rain" \
  "warm candlelight in a quiet library" \
  "neon pink and electric blue in a city at night" \
  "lavender fields at dusk" \
  "terracotta pottery and warm sand"

langcolor-palette --weights langcolor-e210.safetensors --device cpu \
  --sample --seed 42 --count 3 "ocean blue summer beach"
```

![Three LangColor palette variations from the same beach prompt with seed 42](examples/seeded-variations.png)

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

The package runs locally with no server or telemetry. This repository does not include the training data or generator weights. No reuse license is specified for this code or the generator. See the [model card](MODEL_CARD.md) and [related work](RELATED_WORK.md).
