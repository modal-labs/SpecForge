import argparse
import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen2Config


def _add_sglang_to_path():
    script_path = Path(__file__).resolve()
    fathom_root = script_path.parents[4]
    sglang_python = fathom_root / "sglang" / "python"
    if str(sglang_python) not in sys.path:
        sys.path.insert(0, str(sglang_python))


_add_sglang_to_path()

import sglang.srt.layers.linear as linear_module
import sglang.srt.layers.activation as activation_module
import sglang.srt.layers.rotary_embedding.base as rotary_base_module
import sglang.srt.layers.vocab_parallel_embedding as embedding_module
import sglang.srt.distributed.parallel_state as parallel_state_module
import sglang.srt.models.qwen2_eagle3 as qwen2_eagle3_module
import sglang.srt.models.qwen2 as qwen2_module
import sglang.srt.server_args as server_args_module


class _DummyTPGroup:
    world_size = 1
    rank_in_group = 0


class _DummyServerArgs:
    rl_on_policy_target = None
    enable_dp_lm_head = False

    def __getattr__(self, _name):
        return False


def _patch_single_rank_tp():
    dummy_group = _DummyTPGroup()
    dummy_server_args = _DummyServerArgs()

    embedding_module.get_tensor_model_parallel_rank = lambda: 0
    embedding_module.get_tensor_model_parallel_world_size = lambda: 1
    embedding_module.get_tp_group = lambda: dummy_group

    linear_module.get_tensor_model_parallel_rank = lambda: 0
    linear_module.get_tensor_model_parallel_world_size = lambda: 1
    linear_module.get_tp_group = lambda: dummy_group

    qwen2_module.get_tensor_model_parallel_rank = lambda: 0
    qwen2_module.get_tensor_model_parallel_world_size = lambda: 1

    qwen2_eagle3_module.get_pp_group = lambda: None
    parallel_state_module._TP = dummy_group
    server_args_module._global_server_args = dummy_server_args
    server_args_module.get_global_server_args = lambda: dummy_server_args
    rotary_base_module.get_global_server_args = lambda: dummy_server_args
    rotary_base_module._is_cpu = True
    activation_module.get_global_server_args = lambda: dummy_server_args


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Materialize a random full-vocab Qwen2 EAGLE3 draft checkpoint for "
            "VibeVoice bootstrap serving."
        )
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

    with open(args.draft_config_path, "r") as f:
        config_dict = json.load(f)

    config = Qwen2Config.from_dict(config_dict)
    config.tie_word_embeddings = False
    if getattr(config, "draft_vocab_size", None) is None:
        config.draft_vocab_size = config.vocab_size

    _patch_single_rank_tp()
    model = qwen2_eagle3_module.Qwen2ForCausalLMEagle3(config)
    model = model.to(dtype=getattr(torch, args.torch_dtype))
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(output_dir / "model.safetensors"))
    config.save_pretrained(output_dir)

    print(f"Saved random Qwen2 EAGLE3 draft checkpoint to {output_dir}")


if __name__ == "__main__":
    main()
