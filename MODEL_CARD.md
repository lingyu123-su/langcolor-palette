# LangColor E210 model card

## Model details

- **Task:** A text prompt maps to a fixed-length ordered list of five sRGB HEX colors. Latent sampling can produce alternatives. There is no image input or output.
- **Encoder:** OpenCLIP ViT-B/32, LAION-2B `laion2b_s34b_b79k`; 512-dimensional normalized pooled features. The original tokenizer has a 77-token context. Encoder weights do not ship with the generator.
- **Generator:** E210, approximately 18.83M parameters. Five learned queries attend to conditional latent tokens in a six-layer Transformer decoder (hidden 384, 12 heads, FFN 2048). Outputs are normalized Lab coordinates converted to sRGB with gamut clipping.
- **Provenance:** The legacy E210 checkpoint matches the archived deployment byte for byte. The safetensors release contains the same tensor values and positional-encoding buffer, without pickle, optimizer state or application files. [Download](https://huggingface.co/longyu1315/langcolor-palette-e210) and [artifact hashes](weights.json).

## Data and training

The exact training subset, split membership and run configuration for E210 could not be established. The historical corpus is **not** part of this release. The checkpoint field `best_sl1` is not independent evaluation or a user-preference metric.

## Evaluation and limitations

- The CPU port matched the legacy deployment on six deterministic prompts and eight seeded stochastic outputs, down to the resulting HEX strings. That is a compatibility check, not a claim about quality, all prompts or other hardware.
- The locked-color behavior of the production application is not included. A direct request for a HEX code or color name does not guarantee it appears in the result. There is no aesthetic reranker or contrast/accessibility certification.
- The English-centric encoder and available training data make quality in other languages uncertain. Long prompts are truncated by the text tokenizer, and diverse cultural associations may not be represented.
- Historical benchmark outputs are not a validated generalization test. In particular, a separate later v9 candidate holdout overlaps the archived v9 corpus; it must not be used to substantiate E210 performance.

## Rights and attribution

The [upstream OpenCLIP checkpoint card](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) lists MIT. This is not a license for LangColor code, the LangColor generator, or any training examples. No separate reuse license is specified for the LangColor release. The training dataset is not released. See [related work](RELATED_WORK.md) for research attribution.
