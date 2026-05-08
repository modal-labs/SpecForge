import argparse
import json
import os
import sys
from pathlib import Path

from specforge.utils import generate_draft_model_config, save_draft_model_config


def _add_sglang_to_path():
    script_path = Path(__file__).resolve()
    fathom_root = script_path.parents[4]
    sglang_python = fathom_root / "sglang" / "python"
    if str(sglang_python) not in sys.path:
        sys.path.insert(0, str(sglang_python))


_add_sglang_to_path()

from sglang.srt.configs.vibevoice_asr import VibeVoiceConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create a full-vocab EAGLE3 draft config aligned to a VibeVoice target model."
        )
    )
    parser.add_argument("--target-model-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--template-config-path", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--num-hidden-layers",
        type=int,
        default=1,
        help="Number of transformer layers in the draft model (default: 1)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    target_config = VibeVoiceConfig.from_pretrained(
        args.target_model_path,
        cache_dir=args.cache_dir,
    )
    draft_config = generate_draft_model_config(
        args.target_model_path,
        template_config_path=args.template_config_path,
        cache_dir=args.cache_dir,
    )

    base_config = target_config
    if getattr(target_config, "model_type", None) == "vibevoice":
        base_config = getattr(target_config, "decoder_config", target_config)

    vocab_size = getattr(base_config, "vocab_size", None)
    if vocab_size is None:
        raise ValueError(
            f"Could not determine decoder vocab_size from target config {target_config}."
        )

    hidden_size = getattr(base_config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError(
            f"Could not determine decoder hidden_size from target config {target_config}."
        )

    draft_config["draft_vocab_size"] = vocab_size
    draft_config["vocab_size"] = vocab_size
    draft_config["architectures"] = ["Qwen2ForCausalLMEagle3"]
    draft_config["model_type"] = "qwen2"
    draft_config["target_hidden_size"] = hidden_size
    draft_config["num_hidden_layers"] = args.num_hidden_layers
    draft_config["layer_types"] = ["full_attention"] * args.num_hidden_layers
    draft_config["tie_word_embeddings"] = False

    output_dir = os.path.dirname(args.output_path) or "."
    os.makedirs(output_dir, exist_ok=True)
    save_draft_model_config(draft_config, args.output_path)
    print(json.dumps(draft_config, indent=2))


if __name__ == "__main__":
    main()
