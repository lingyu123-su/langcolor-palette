"""Convert only the verified legacy E210 checkpoint for release review."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from langcolor_palette.model import E210Generator, sha256_file

SOURCE_SHA256 = "af11485f385f98b412b04a0bf3ca1c341df4d2b8998c478480b25ec2830aac06"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.suffix != ".safetensors" or args.destination.exists():
        parser.error("destination must be a new .safetensors file")
    if sha256_file(args.source) != SOURCE_SHA256:
        parser.error("source does not match the verified E210 checkpoint")
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if source["epoch"] != 210:
        parser.error("checkpoint is not E210")
    state = {
        f"{prefix}.{name}": tensor.contiguous()
        for prefix, group in (("proj", "encoder"), ("decoder", "decoder"))
        for name, tensor in source[group].items()
    }
    E210Generator().load_state_dict(state, strict=True)
    save_file(state, str(args.destination))
    print(f"{sha256_file(args.destination)}  {args.destination.name}")


if __name__ == "__main__":
    main()
