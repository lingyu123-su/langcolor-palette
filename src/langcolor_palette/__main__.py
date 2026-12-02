import argparse
import json

from .model import PaletteGenerator


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate five-color palettes from text.")
    parser.add_argument("--weights", required=True, help="Path to the E210 .safetensors file")
    parser.add_argument("--clip-weights", help="Path to pinned OpenCLIP weights for offline use")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device (e.g. cuda:0)")
    parser.add_argument("--sample", action="store_true", help="Sample the latent distribution")
    parser.add_argument("--seed", type=int, help="Optional sampling seed")
    parser.add_argument("--count", type=int, default=1, help="Palettes per prompt (requires --sample if >1)")
    parser.add_argument("prompts", nargs="+")
    args = parser.parse_args(argv)
    if args.count < 1 or (args.count > 1 and not args.sample):
        parser.error("--count must be positive; values above one require --sample")
    if args.seed is not None and not args.sample:
        parser.error("--seed requires --sample")
    if any(not prompt.strip() for prompt in args.prompts):
        parser.error("prompts must not be blank")

    model = PaletteGenerator(args.weights, clip_weights=args.clip_weights, device=args.device)
    palettes = model.generate_batch(
        [prompt for prompt in args.prompts for _ in range(args.count)],
        sample=args.sample,
        seed=args.seed,
    )
    result = [
        {"prompt": prompt, "palettes": palettes[i * args.count:(i + 1) * args.count]}
        for i, prompt in enumerate(args.prompts)
    ]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
