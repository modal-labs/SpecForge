import argparse
import os

import torch

from specforge.modeling.auto import AutoDraftModelConfig, AutoEagle3DraftModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Materialize a random EAGLE3 draft checkpoint from a draft config."
    )
    parser.add_argument("--draft-config-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    config = AutoDraftModelConfig.from_file(args.draft_config_path)
    dtype = getattr(torch, args.torch_dtype)
    model = AutoEagle3DraftModel.from_config(config, torch_dtype=dtype)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    config.save_pretrained(output_dir)
    print(f"Saved random EAGLE3 draft checkpoint to {output_dir}")


if __name__ == "__main__":
    main()
