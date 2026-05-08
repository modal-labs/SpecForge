import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.distributed as dist

from specforge.args import SGLangBackendArgs
from specforge.distributed import (
    destroy_distributed,
    get_tp_group,
    init_distributed,
    is_tp_rank_0,
)
from specforge.modeling.target import get_eagle3_target_model


def _add_sglang_to_path():
    script_path = Path(__file__).resolve()
    try:
        fathom_root = script_path.parents[4]
    except IndexError:
        return  # sglang already installed as a package (e.g. in Modal container)
    sglang_python = fathom_root / "sglang" / "python"
    if str(sglang_python) not in sys.path:
        sys.path.insert(0, str(sglang_python))


_add_sglang_to_path()

from sglang.srt.managers.schedule_batch import MultimodalInputs
from sglang.srt.managers.mm_utils import init_mm_embedding_cache
from sglang.srt.configs.vibevoice_asr import VibeVoiceConfig
from sglang.srt.models.vibevoice_asr_utils import VibeVoiceASRProcessor
from sglang.srt.multimodal.processors.vibevoice_asr import (
    VibeVoiceASRMultimodalProcessor,
)
from sglang.srt.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    process_content_for_template_format,
)


@dataclass
class DataPoint:
    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    hidden_state: torch.Tensor
    aux_hidden_state: Optional[torch.Tensor] = None


@dataclass
class PreparedSample:
    request_id: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    loss_mask: torch.Tensor
    multimodal_inputs: dict[str, Any]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate offline EAGLE3 hidden states for VibeVoice from canonical "
            "request JSONLs plus teacher responses."
        )
    )
    parser.add_argument("--target-model-path", type=str, required=True)
    parser.add_argument(
        "--requests-path",
        type=str,
        required=True,
        help="Directory of request JSONLs or a single request JSONL file.",
    )
    parser.add_argument(
        "--teacher-data-path",
        type=str,
        required=True,
        help=(
            "JSONL mapping request_id to assistant text. Supported value keys: "
            "assistant_response, response, completion, output, text."
        ),
    )
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--dist-timeout", type=int, default=2000)
    parser.add_argument("--cache-dir", type=str, default="./cache")
    parser.add_argument("--model-download-dir", type=str, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--aux-hidden-states-layers", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")

    sglang_group = parser.add_argument_group("sglang")
    SGLangBackendArgs.add_args(sglang_group)
    return parser.parse_args()


def _load_jsonl_records(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _iter_request_files(requests_path: str) -> List[Path]:
    path = Path(requests_path)
    if path.is_file():
        return [path]
    return sorted(path.rglob("*.jsonl"))


def _load_teacher_map(path: str) -> Dict[str, str]:
    value_keys = (
        "assistant_response",
        "response",
        "completion",
        "output",
        "text",
    )
    teacher_map: Dict[str, str] = {}
    for record in _load_jsonl_records(path):
        request_id = record.get("request_id") or record.get("id")
        if request_id is None:
            raise ValueError(
                "Teacher JSONL rows must include request_id or id fields."
            )
        response = None
        for key in value_keys:
            if key in record and record[key] is not None:
                response = record[key]
                break
        if response is None:
            raise ValueError(
                f"Teacher JSONL row for {request_id} is missing a response field."
            )
        teacher_map[str(request_id)] = response
    return teacher_map


def _normalize_request_record(path: Path) -> tuple[str, dict]:
    records = list(_load_jsonl_records(str(path)))
    if len(records) != 1:
        raise ValueError(
            f"Expected exactly one JSON object in request file {path}, got {len(records)}"
        )
    return path.stem, records[0]


def _render_input_text_and_audio(messages, tokenizer, add_generation_prompt: bool):
    chat_template = tokenizer.chat_template
    if chat_template is None:
        raise ValueError("Tokenizer does not expose a chat_template.")

    content_format = detect_jinja_template_content_format(chat_template)
    audio_data: List[str] = []
    image_data: List[Any] = []
    video_data: List[Any] = []
    modalities: List[Any] = []
    rendered_messages = []

    for message in messages:
        msg_dict = dict(message)
        if msg_dict.get("content") is None:
            msg_dict["content"] = ""
        rendered_messages.append(
            process_content_for_template_format(
                msg_dict,
                content_format,
                image_data,
                video_data,
                audio_data,
                modalities,
            )
        )

    input_text = tokenizer.apply_chat_template(
        rendered_messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )
    return input_text, audio_data


async def _process_messages(
    mm_processor: VibeVoiceASRMultimodalProcessor,
    tokenizer,
    messages: List[dict],
    add_generation_prompt: bool,
) -> dict[str, Any]:
    input_text, audio_data = _render_input_text_and_audio(
        messages, tokenizer, add_generation_prompt=add_generation_prompt
    )
    result = await mm_processor.process_mm_data_async(
        image_data=[],
        audio_data=audio_data,
        input_text=input_text,
    )
    if result is None:
        raise ValueError("Expected VibeVoice audio inputs but multimodal result is None.")
    return result


def _prepare_sample(
    mm_processor: VibeVoiceASRMultimodalProcessor,
    tokenizer,
    request_id: str,
    raw_request: dict,
    assistant_response: str,
) -> PreparedSample:
    raw_messages = raw_request["messages"]
    full_messages = list(raw_messages) + [
        {"role": "assistant", "content": assistant_response}
    ]

    prefix_result = asyncio.run(
        _process_messages(
            mm_processor,
            tokenizer,
            raw_messages,
            add_generation_prompt=True,
        )
    )
    full_result = asyncio.run(
        _process_messages(
            mm_processor,
            tokenizer,
            full_messages,
            add_generation_prompt=False,
        )
    )

    prefix_ids = prefix_result["input_ids"]
    full_ids = full_result["input_ids"]
    prefix_len = len(prefix_ids)
    if full_ids[:prefix_len] != prefix_ids:
        raise ValueError(
            f"Prompt prefix mismatch for request {request_id}; "
            "the assistant-appended prompt is not prefixed by the generation prompt."
        )

    loss_mask = torch.zeros((1, len(full_ids)), dtype=torch.long)
    loss_mask[:, prefix_len:] = 1
    input_ids = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.ones_like(loss_mask)

    return PreparedSample(
        request_id=request_id,
        input_ids=input_ids,
        attention_mask=attention_mask,
        loss_mask=loss_mask,
        multimodal_inputs=full_result,
    )


def _save_datapoint(output_dir: str, request_id: str, data_point: DataPoint):
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{request_id}.ckpt")
    torch.save(asdict(data_point), output_file)


def _save_metadata(output_dir: str, metadata: dict):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    if args.aux_hidden_states_layers is not None:
        args.aux_hidden_states_layers = [
            int(x) for x in args.aux_hidden_states_layers.split(",")
        ]

    init_distributed(timeout=args.dist_timeout, tp_size=args.tp_size)

    try:
        # The normal serving scheduler initializes the multimodal embedding cache
        # before chunked multimodal prefill. The offline export path bypasses that
        # scheduler setup, so initialize it explicitly here.
        init_mm_embedding_cache(
            int(os.environ.get("SGLANG_VLM_CACHE_SIZE_MB", "100")) * 1024 * 1024
        )

        teacher_map = _load_teacher_map(args.teacher_data_path)
        request_files = _iter_request_files(args.requests_path)
        if args.num_samples is not None:
            request_files = request_files[: args.num_samples]

        hf_config = VibeVoiceConfig.from_pretrained(
            args.target_model_path,
            cache_dir=args.model_download_dir,
        )
        processor = VibeVoiceASRProcessor.from_pretrained(
            args.target_model_path,
            trust_remote_code=args.trust_remote_code,
            cache_dir=args.model_download_dir,
        )
        mm_processor = VibeVoiceASRMultimodalProcessor(
            hf_config=hf_config,
            server_args=None,
            _processor=processor,
            transport_mode="cpu",
        )

        target_model_kwargs = SGLangBackendArgs.from_args(args).to_kwargs()
        # Offline hidden-state export does not need chunked prefill, and disabling
        # it avoids multimodal placeholder/embedding mismatches in the in-process
        # SGLang runner path for long VibeVoice sequences.
        target_model_kwargs["chunked_prefill_size"] = -1
        target_model = get_eagle3_target_model(
            pretrained_model_name_or_path=args.target_model_path,
            backend="sglang",
            torch_dtype=getattr(hf_config.decoder_config, "torch_dtype", None),
            device="cuda",
            cache_dir=args.model_download_dir,
            trust_remote_code=args.trust_remote_code,
            **target_model_kwargs,
        )
        target_model.set_aux_hidden_states_layers(args.aux_hidden_states_layers)

        output_dir = args.output_path
        prepared: List[PreparedSample] = []
        prepared_ids: List[str] = []
        processed_count = 0

        if is_tp_rank_0():
            _save_metadata(
                output_dir,
                {
                    "target_model_path": args.target_model_path,
                    "tp_size": args.tp_size,
                    "aux_hidden_states_layers": args.aux_hidden_states_layers,
                    "request_count": len(request_files),
                },
            )

        for path in request_files:
            request_id, request_payload = _normalize_request_record(path)
            if request_id not in teacher_map:
                continue

            output_file = os.path.join(output_dir, f"{request_id}.ckpt")
            if args.skip_existing and os.path.exists(output_file):
                continue

            sample = _prepare_sample(
                mm_processor,
                processor.tokenizer,
                request_id,
                request_payload,
                teacher_map[request_id],
            )
            prepared.append(sample)
            prepared_ids.append(request_id)

            if len(prepared) < args.batch_size:
                continue

            _, _, aux_hidden_states_list, last_hidden_states_list = target_model.extend(
                input_ids=[item.input_ids for item in prepared],
                attention_mask=[item.attention_mask for item in prepared],
                loss_mask=[item.loss_mask for item in prepared],
                multimodal_inputs=[item.multimodal_inputs for item in prepared],
                return_last_hidden_states=True,
                return_logits=False,
            )

            if is_tp_rank_0():
                for request_id, sample, aux_hidden_states, last_hidden_states in zip(
                    prepared_ids,
                    prepared,
                    aux_hidden_states_list,
                    last_hidden_states_list,
                ):
                    _save_datapoint(
                        output_dir,
                        request_id,
                        DataPoint(
                            input_ids=sample.input_ids.cpu().clone(),
                            loss_mask=sample.loss_mask.cpu().clone(),
                            hidden_state=last_hidden_states.cpu().clone().unsqueeze(0),
                            aux_hidden_state=(
                                aux_hidden_states.cpu().clone().unsqueeze(0)
                                if aux_hidden_states is not None
                                else None
                            ),
                        ),
                    )

            processed_count += len(prepared)
            prepared = []
            prepared_ids = []

        if prepared:
            _, _, aux_hidden_states_list, last_hidden_states_list = target_model.extend(
                input_ids=[item.input_ids for item in prepared],
                attention_mask=[item.attention_mask for item in prepared],
                loss_mask=[item.loss_mask for item in prepared],
                multimodal_inputs=[item.multimodal_inputs for item in prepared],
                return_last_hidden_states=True,
                return_logits=False,
            )

            if is_tp_rank_0():
                for request_id, sample, aux_hidden_states, last_hidden_states in zip(
                    prepared_ids,
                    prepared,
                    aux_hidden_states_list,
                    last_hidden_states_list,
                ):
                    _save_datapoint(
                        output_dir,
                        request_id,
                        DataPoint(
                            input_ids=sample.input_ids.cpu().clone(),
                            loss_mask=sample.loss_mask.cpu().clone(),
                            hidden_state=last_hidden_states.cpu().clone().unsqueeze(0),
                            aux_hidden_state=(
                                aux_hidden_states.cpu().clone().unsqueeze(0)
                                if aux_hidden_states is not None
                                else None
                            ),
                        ),
                    )
            processed_count += len(prepared)

        if is_tp_rank_0():
            print(f"Saved VibeVoice hidden states for {processed_count} samples to {output_dir}")

        dist.barrier(get_tp_group())
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
