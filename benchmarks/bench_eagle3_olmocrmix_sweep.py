"""Eagle3 olmOCR-mix sweep benchmark.

Sweeps Eagle3 speculative decoding configs against a baseline across
attention_backends x tp_sizes x concurrencies, measuring throughput,
acceptance length, and (optionally) CER/WER/BLEU on the olmOCR-mix dataset.

Unlike GSM8K (text-only), olmOCR-mix is multimodal (image + text OCR).
This script uses the SGLang native API (sgl.function + run_batch) for VLM
inference rather than the raw /generate HTTP endpoint.

Example usage:
  python bench_eagle3_olmocrmix_sweep.py \
      --draft-model /path/to/eagle3/checkpoint \
      --num-samples 200 --concurrencies 1,4,8,16

  python bench_eagle3_olmocrmix_sweep.py \
      --draft-model /path/to/eagle3/checkpoint \
      --skip-baseline --concurrencies 8,16 --tp-sizes 1 \
      --config-list 3,1,4 5,3,16 --eval
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Optional

import requests
import sglang as sgl
import torch
from sglang.srt.utils import get_device_sm, kill_process_tree
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    find_available_port,
    popen_launch_server,
)

# ---------------------------------------------------------------------------
# OCR prompt (same as benchmarker/olmocrmix.py and modal_generate_olmocrmix.py)
# ---------------------------------------------------------------------------

_OCR_PROMPT = (
    "Please provide a natural, plain text representation of the document, "
    "formatted in Markdown. Skip any headers and footers. For ALL mathematical "
    "expressions, use LaTeX notation with \\( and \\) for inline equations and "
    "\\[ and \\] for display equations. Convert any tables into Markdown format."
)


# ---------------------------------------------------------------------------
# Helpers (reused from bench_dflash_gsm8k_sweep.py)
# ---------------------------------------------------------------------------


def _parse_int_csv(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def _filter_attention_backends(backends: list[str], *, device_sm: int) -> list[str]:
    if not (80 <= device_sm <= 90):
        backends = [b for b in backends if b != "fa3"]
    if device_sm < 100:
        backends = [b for b in backends if b not in ("fa4", "trtllm_mha")]
    return backends or ["flashinfer"]


# ---------------------------------------------------------------------------
# Data loading (mirrors benchmarker/olmocrmix.py logic)
# ---------------------------------------------------------------------------


def _resolve_data_dir(data_dir: Optional[str]) -> str:
    if data_dir and os.path.isdir(data_dir):
        return os.path.abspath(data_dir)

    env_dir = os.environ.get("OLMOCR_MIX_DIR")
    if env_dir and os.path.isdir(env_dir):
        return os.path.abspath(env_dir)

    candidates = [
        "/data/olmocr-mix",
        "data/olmocr-mix",
        "../data/olmocr-mix",
        "../../data/olmocr-mix",
        "olmocr-mix",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return os.path.abspath(c)

    raise FileNotFoundError(
        "olmOCR-mix data not found. Set OLMOCR_MIX_DIR env var or place data "
        "at ./data/olmocr-mix/. Download with:\n"
        "  modal run modal_download_olmocrmix.py --step all"
    )


def _load_pages(
    data_dir: str, split: str, num_samples: int, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Load olmOCR-mix pages from page_index.jsonl + rendered PNGs.

    Uses stratified random sampling to preserve the categorical distribution
    (table / diagram / text-only) of the full split when truncating to
    num_samples.

    Returns (questions, labels) where:
      questions: [{"image_path": ..., "question": OCR_PROMPT}, ...]
      labels:    [{"id": ..., "natural_text": ..., "is_table": ..., "is_diagram": ...}, ...]
    """
    import random

    index_path = os.path.join(data_dir, "page_index.jsonl")
    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"page_index.jsonl not found at {data_dir}. "
            "Run modal_download_olmocrmix.py first."
        )

    png_dir = os.path.join(data_dir, "rendered_pngs")

    # Trust the index: it's written alongside the PNGs and only contains
    # entries whose materialization succeeded. Avoids N FUSE stats.
    all_entries: list[dict] = []

    with open(index_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if entry.get("split") != split:
                continue
            if not entry.get("natural_text"):
                continue
            all_entries.append(entry)

    if not all_entries:
        raise ValueError(
            f"No pages found for split='{split}' in {index_path}. "
            "Check that the split exists and PNGs are rendered."
        )

    # Stratified sampling to match the split's categorical distribution
    if len(all_entries) > num_samples:
        rng = random.Random(seed)

        table_entries = [e for e in all_entries if e.get("is_table")]
        diagram_entries = [
            e for e in all_entries if e.get("is_diagram") and not e.get("is_table")
        ]
        text_entries = [
            e for e in all_entries if not e.get("is_table") and not e.get("is_diagram")
        ]

        total = len(all_entries)
        table_n = (
            max(1, round(num_samples * len(table_entries) / total))
            if table_entries
            else 0
        )
        diagram_n = (
            max(1, round(num_samples * len(diagram_entries) / total))
            if diagram_entries
            else 0
        )
        text_n = num_samples - table_n - diagram_n

        rng.shuffle(table_entries)
        rng.shuffle(diagram_entries)
        rng.shuffle(text_entries)

        sampled = (
            table_entries[:table_n]
            + diagram_entries[:diagram_n]
            + text_entries[:text_n]
        )
        rng.shuffle(sampled)

        print(
            f"  Stratified sample: {table_n} table, {diagram_n} diagram, "
            f"{text_n} text (from {len(table_entries)}/{len(diagram_entries)}/"
            f"{len(text_entries)} in full {split} split)"
        )
    else:
        sampled = all_entries

    # Build questions and labels
    questions: list[dict] = []
    labels: list[dict] = []
    for entry in sampled:
        png_path = os.path.join(png_dir, f"{entry['id']}.png")
        questions.append({"image_path": png_path, "question": _OCR_PROMPT})
        labels.append(
            {
                "id": entry["id"],
                "natural_text": entry["natural_text"],
                "is_table": entry.get("is_table", False),
                "is_diagram": entry.get("is_diagram", False),
            }
        )

    print(f"  Loaded {len(questions)} {split} pages from olmOCR-mix")
    return questions, labels


# ---------------------------------------------------------------------------
# SGL function for VLM OCR (same as benchmarker/utils.py create_image_sgl_function)
# ---------------------------------------------------------------------------


def _create_ocr_sgl_function(max_tokens: int):
    @sgl.function
    def ocr_page(s, image_path, question):
        s += sgl.user(sgl.image(image_path) + question)
        s += sgl.assistant(sgl.gen("answer", max_tokens=max_tokens))

    return ocr_page


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepMetrics:
    latency_s: float
    num_samples: int
    output_tokens: int
    output_toks_per_s: float
    accept_length: float
    spec_verify_ct_sum: int
    cer: Optional[float] = None
    wer: Optional[float] = None
    bleu4: Optional[float] = None


def _extract_metrics_from_states(
    states, latency: float, expect_eagle3: bool
) -> tuple[int, int, float]:
    """Extract output_tokens, spec_verify_ct_sum, accept_length from sgl states."""
    output_tokens = 0
    spec_verify_ct_sum = 0

    for s in states:
        meta = s.get_meta_info("answer")
        output_tokens += int(meta.get("completion_tokens", 0))
        spec_verify_ct_sum += int(meta.get("spec_verify_ct", 0))

    if expect_eagle3 and spec_verify_ct_sum <= 0:
        raise RuntimeError(
            "Eagle3 sanity check failed: did not observe any `spec_verify_ct` in "
            "responses (Eagle3 speculative decoding may not have been enabled)."
        )

    if spec_verify_ct_sum > 0:
        accept_length = output_tokens / spec_verify_ct_sum
    else:
        accept_length = 1.0

    return output_tokens, spec_verify_ct_sum, accept_length


# ---------------------------------------------------------------------------
# Text similarity metrics (pure Python, no external deps)
# Inlined from benchmarker/olmocrmix.py to avoid triggering its import chain.
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def _levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            cost = 0 if c1 == c2 else 1
            curr_row.append(
                min(curr_row[j] + 1, prev_row[j + 1] + 1, prev_row[j] + cost)
            )
        prev_row = curr_row
    return prev_row[-1]


def _levenshtein_words(ref_words: list[str], hyp_words: list[str]) -> int:
    if len(ref_words) < len(hyp_words):
        return _levenshtein_words(hyp_words, ref_words)
    if len(hyp_words) == 0:
        return len(ref_words)
    prev_row = list(range(len(hyp_words) + 1))
    for i, w1 in enumerate(ref_words):
        curr_row = [i + 1]
        for j, w2 in enumerate(hyp_words):
            cost = 0 if w1 == w2 else 1
            curr_row.append(
                min(curr_row[j] + 1, prev_row[j + 1] + 1, prev_row[j] + cost)
            )
        prev_row = curr_row
    return prev_row[-1]


def _cer(reference: str, hypothesis: str) -> float:
    ref = _normalize_text(reference)
    hyp = _normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def _wer(reference: str, hypothesis: str) -> float:
    ref_words = _normalize_text(reference).split()
    hyp_words = _normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein_words(ref_words, hyp_words) / len(ref_words)


def _ngrams(tokens: list[str], n: int):
    from collections import Counter

    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _bleu4(reference: str, hypothesis: str) -> float:
    import math

    ref_tokens = _normalize_text(reference).split()
    hyp_tokens = _normalize_text(hypothesis).split()
    if not ref_tokens or not hyp_tokens:
        return 0.0
    bp = min(1.0, math.exp(1.0 - len(ref_tokens) / len(hyp_tokens)))
    log_precisions = 0.0
    for n in range(1, 5):
        ref_ng = _ngrams(ref_tokens, n)
        hyp_ng = _ngrams(hyp_tokens, n)
        clipped = sum(min(hyp_ng[ng], ref_ng[ng]) for ng in hyp_ng)
        total = max(sum(hyp_ng.values()), 1)
        precision = clipped / total
        if precision == 0:
            return 0.0
        log_precisions += math.log(precision) / 4.0
    return bp * math.exp(log_precisions)


# ---------------------------------------------------------------------------
# Optional CER/WER/BLEU evaluation
# ---------------------------------------------------------------------------


def _compute_eval_metrics(
    states, labels: list[dict], eval_enabled: bool
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute CER/WER/BLEU if --eval is set. Returns (cer, wer, bleu4) or (None, None, None)."""
    if not eval_enabled:
        return None, None, None

    cers, wers, bleus = [], [], []
    for state, label in zip(states, labels):
        hyp = state["answer"] or ""
        ref = label.get("natural_text", "")
        cers.append(_cer(ref, hyp))
        wers.append(_wer(ref, hyp))
        bleus.append(_bleu4(ref, hyp))

    n = max(len(cers), 1)
    return sum(cers) / n, sum(wers) / n, sum(bleus) / n


# ---------------------------------------------------------------------------
# Sample saving for manual consistency checking
# ---------------------------------------------------------------------------


def _save_samples(
    states,
    questions: list[dict],
    labels: list[dict],
    config_label: str,
    output_dir: str,
    num_samples: int,
):
    if num_samples <= 0:
        return
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    safe_label = config_label.replace("/", "_").replace(" ", "_")
    path = os.path.join(output_dir, f"samples_{safe_label}_{timestamp}.jsonl")

    n = min(num_samples, len(states))
    with open(path, "w") as f:
        # Meta header
        f.write(
            json.dumps({"_meta": True, "config": config_label, "timestamp": timestamp})
            + "\n"
        )
        for i in range(n):
            meta = states[i].get_meta_info("answer")
            output_text = states[i]["answer"] or ""
            comp_tokens = int(meta.get("completion_tokens", 0))
            verify_ct = int(meta.get("spec_verify_ct", 0))
            f.write(
                json.dumps(
                    {
                        "page_id": labels[i]["id"],
                        "image_path": questions[i]["image_path"],
                        "output_text": output_text[:2000],
                        "output_tokens": comp_tokens,
                        "spec_verify_ct": verify_ct,
                        "accept_length": (
                            comp_tokens / verify_ct if verify_ct > 0 else 1.0
                        ),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"  Saved {n} consistency samples to {path}")


# ---------------------------------------------------------------------------
# Server management
# ---------------------------------------------------------------------------


def _flush_cache(base_url: str) -> None:
    try:
        resp = requests.get(base_url + "/flush_cache", timeout=60)
        resp.raise_for_status()
    except Exception:
        # Some SGLang versions use POST
        try:
            resp = requests.post(base_url + "/flush_cache", timeout=60)
            resp.raise_for_status()
        except Exception:
            pass


def _build_common_server_args(
    args: argparse.Namespace, *, backend: str, tp: int
) -> list[str]:
    server_args: list[str] = [
        "--trust-remote-code",
        "--attention-backend",
        backend,
        "--tp-size",
        str(tp),
        "--dtype",
        str(args.dtype),
        "--max-running-requests",
        str(args.max_running_requests),
        "--cuda-graph-max-bs",
        str(args.cuda_graph_max_bs),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
    ]
    if args.disable_radix_cache:
        server_args.append("--disable-radix-cache")
    if args.page_size is not None:
        server_args.extend(["--page-size", str(int(args.page_size))])
    if args.server_extra_args:
        server_args.extend(args.server_extra_args)
    return server_args


def _build_eagle3_args(
    draft_model: str, steps: int, topk: int, num_draft_tokens: int
) -> list[str]:
    return [
        "--speculative-algorithm",
        "EAGLE3",
        "--speculative-num-steps",
        str(steps),
        "--speculative-eagle-topk",
        str(topk),
        "--speculative-num-draft-tokens",
        str(num_draft_tokens),
        "--speculative-draft-model-path",
        draft_model,
    ]


def _config_label(steps: int, topk: int, num_draft_tokens: int) -> str:
    if steps == 0:
        return "baseline"
    return f"eagle3(s={steps},k={topk},d={num_draft_tokens})"


# ---------------------------------------------------------------------------
# Run a single (backend, tp, config) across all concurrencies
# ---------------------------------------------------------------------------


def _run_config_for_backend_tp(
    *,
    mode_label: str,
    model_path: str,
    base_url: str,
    server_args: list[str],
    expect_eagle3: bool,
    sgl_function,
    questions: list[dict],
    labels: list[dict],
    concurrencies: list[int],
    args: argparse.Namespace,
) -> dict[int, SweepMetrics]:
    print(f"\n=== {mode_label} ===")
    server_start_timeout_s = int(max(DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, args.timeout_s))
    proc = popen_launch_server(
        model_path,
        base_url,
        timeout=server_start_timeout_s,
        other_args=server_args,
        env={
            "SGLANG_RECORD_STEP_TIME": "1",
            "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
            **os.environ,
        },
    )
    try:
        # Connect SGLang runtime
        backend = sgl.RuntimeEndpoint(base_url)
        sgl.set_default_backend(backend)

        # Quick smoke test
        @sgl.function
        def _smoke(s):
            s += sgl.user("Hello")
            s += sgl.assistant(sgl.gen("answer", max_tokens=8))

        _smoke.run()

        metrics_by_conc: dict[int, SweepMetrics] = {}
        for conc in concurrencies:
            _flush_cache(base_url)

            # Warmup: run first `conc` questions, excluded from metrics
            warmup_n = min(conc, len(questions))
            if warmup_n > 0 and len(questions) > warmup_n:
                print(
                    f"  [warmup] running {warmup_n} warmup samples (excluded from metrics)"
                )
                sgl_function.run_batch(
                    questions[:warmup_n],
                    temperature=0,
                    max_new_tokens=int(args.max_new_tokens),
                    num_threads=int(conc),
                    progress_bar=False,
                )

            # Timed run
            measure_questions = (
                questions[warmup_n:] if len(questions) > warmup_n else questions
            )
            measure_labels = labels[warmup_n:] if len(labels) > warmup_n else labels

            tic = time.perf_counter()
            states = sgl_function.run_batch(
                measure_questions,
                temperature=0,
                max_new_tokens=int(args.max_new_tokens),
                num_threads=int(conc),
                progress_bar=True,
            )
            latency = time.perf_counter() - tic

            output_tokens, spec_verify_ct_sum, accept_length = (
                _extract_metrics_from_states(states, latency, expect_eagle3)
            )
            toks_per_s = output_tokens / max(latency, 1e-6)

            # Optional eval
            cer, wer, bleu4 = _compute_eval_metrics(states, measure_labels, args.eval)

            metrics = SweepMetrics(
                latency_s=float(latency),
                num_samples=len(measure_questions),
                output_tokens=int(output_tokens),
                output_toks_per_s=float(toks_per_s),
                accept_length=float(accept_length),
                spec_verify_ct_sum=int(spec_verify_ct_sum),
                cer=cer,
                wer=wer,
                bleu4=bleu4,
            )
            metrics_by_conc[conc] = metrics

            line = (
                f"  [{mode_label}] conc={conc:>2} n={metrics.num_samples:<4} "
                f"toks/s={toks_per_s:,.1f} "
                f"latency={latency:.1f}s "
                f"accept_len={accept_length:.3f}"
            )
            if expect_eagle3:
                line += f" spec_verify_ct={spec_verify_ct_sum}"
            if cer is not None:
                line += f" CER={cer * 100:.1f}%"
            print(line)

            # Save consistency samples (from the measured run)
            _save_samples(
                states,
                measure_questions,
                measure_labels,
                f"{mode_label}_conc{conc}",
                args.output_dir,
                int(args.save_samples),
            )

        return metrics_by_conc
    finally:
        kill_process_tree(proc.pid)
        try:
            proc.wait(timeout=30)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Table formatting (adapted from bench_dflash_gsm8k_sweep.py)
# ---------------------------------------------------------------------------


def _format_table(
    *,
    tp_sizes: list[int],
    concurrencies: list[int],
    values: dict[tuple[int, int], Optional[float]],
    float_fmt: str,
) -> str:
    header = ["tp\\conc"] + [str(c) for c in concurrencies]
    rows: list[list[str]] = [header]
    for tp in tp_sizes:
        row = [str(tp)]
        for c in concurrencies:
            v = values.get((tp, c), None)
            row.append("N/A" if v is None else format(v, float_fmt))
        rows.append(row)

    col_widths = [
        max(len(row[col_idx]) for row in rows) for col_idx in range(len(rows[0]))
    ]

    lines: list[str] = []
    lines.append("  ".join(cell.rjust(col_widths[i]) for i, cell in enumerate(rows[0])))
    lines.append("  ".join("-" * w for w in col_widths))
    for row in rows[1:]:
        lines.append("  ".join(cell.rjust(col_widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def _collect_metric(
    *,
    results: dict[tuple[str, int, int, str], SweepMetrics],
    backend: str,
    tp_sizes: list[int],
    concurrencies: list[int],
    config_label: str,
    field: str,
) -> dict[tuple[int, int], Optional[float]]:
    out: dict[tuple[int, int], Optional[float]] = {}
    for tp in tp_sizes:
        for conc in concurrencies:
            m = results.get((backend, tp, conc, config_label), None)
            out[(tp, conc)] = None if m is None else getattr(m, field)
    return out


def _compute_speedup(
    baseline: dict[tuple[int, int], Optional[float]],
    eagle3: dict[tuple[int, int], Optional[float]],
) -> dict[tuple[int, int], Optional[float]]:
    return {
        key: None if (b is None or d is None or b <= 0) else (d / b)
        for key, b in baseline.items()
        for d in [eagle3.get(key, None)]
    }


def _print_kv_lines(items: list[tuple[str, object]]) -> None:
    for key, value in items:
        print(f"  {key}={value}")


def _print_summary(
    *,
    args: argparse.Namespace,
    attention_backends: list[str],
    tp_sizes: list[int],
    concurrencies: list[int],
    device_sm: int,
    config_labels: list[str],
    results: dict[tuple[str, int, int, str], SweepMetrics],
) -> None:
    print("\n" + "=" * 60)
    print("Eagle3 olmOCR-mix Sweep Summary")
    print("=" * 60)
    _print_kv_lines(
        [
            ("target_model", args.target_model),
            ("draft_model", args.draft_model),
            ("split", args.split),
            ("num_samples", args.num_samples),
            ("max_new_tokens", args.max_new_tokens),
            ("attention_backends", ",".join(attention_backends)),
            ("tp_sizes", ",".join(str(x) for x in tp_sizes)),
            ("concurrencies", ",".join(str(x) for x in concurrencies)),
            ("configs", " | ".join(config_labels)),
            ("device_sm", device_sm),
            ("eval", bool(args.eval)),
            ("skip_baseline", bool(args.skip_baseline)),
        ]
    )

    # Build section definitions: (title, config_label, field, fmt)
    section_fields: list[tuple[str, str, str, str]] = []
    for cl in config_labels:
        section_fields.append((f"{cl} output tok/s", cl, "output_toks_per_s", ",.1f"))
    for cl in config_labels:
        section_fields.append((f"{cl} acceptance length", cl, "accept_length", ".3f"))
    if args.eval:
        for cl in config_labels:
            section_fields.append((f"{cl} CER", cl, "cer", ".4f"))

    for backend in attention_backends:
        print(f"\n--- Backend: {backend} ---")

        # Collect all metric maps
        metrics_map: dict[tuple[str, str], dict[tuple[int, int], Optional[float]]] = {}
        for _, cl, field, _ in section_fields:
            metrics_map[(cl, field)] = _collect_metric(
                results=results,
                backend=backend,
                tp_sizes=tp_sizes,
                concurrencies=concurrencies,
                config_label=cl,
                field=field,
            )

        # Print throughput tables
        for title, cl, field, fmt in section_fields:
            print(f"\n  {title}")
            print(
                _format_table(
                    tp_sizes=tp_sizes,
                    concurrencies=concurrencies,
                    values=metrics_map[(cl, field)],
                    float_fmt=fmt,
                )
            )

        # Speedup tables (each Eagle3 config vs baseline)
        baseline_tps = metrics_map.get(("baseline", "output_toks_per_s"))
        if baseline_tps is not None:
            for cl in config_labels:
                if cl == "baseline":
                    continue
                eagle3_tps = metrics_map.get((cl, "output_toks_per_s"))
                if eagle3_tps is None:
                    continue
                print(f"\n  Speedup ({cl} / baseline)")
                print(
                    _format_table(
                        tp_sizes=tp_sizes,
                        concurrencies=concurrencies,
                        values=_compute_speedup(baseline_tps, eagle3_tps),
                        float_fmt=".3f",
                    )
                )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eagle3 olmOCR-mix sweep benchmark.")

    # Model
    parser.add_argument(
        "--target-model",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument(
        "--draft-model",
        default=None,
        help="Path to Eagle3 draft model checkpoint (required for non-baseline configs).",
    )

    # Data
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to benchmark on (default: train).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=200,
        help="Maximum number of pages to load from the split.",
    )

    # Sweep dimensions
    parser.add_argument("--tp-sizes", default="1,2,4,8")
    parser.add_argument("--concurrencies", default="1,4,8,16")
    parser.add_argument(
        "--attention-backends",
        default="flashinfer,fa3,trtllm_mha,fa4",
    )
    parser.add_argument(
        "--config-list",
        type=str,
        nargs="+",
        default=["0,0,0", "3,1,4", "5,3,16"],
        help=(
            "Eagle3 config tuples: steps,topk,num_draft_tokens. "
            "'0,0,0' means baseline (no speculation). "
            "Default: '0,0,0' '3,1,4' '5,3,16'"
        ),
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip baseline (steps=0) configs.",
    )

    # Server
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-running-requests", type=int, default=32)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=32)
    parser.add_argument("--timeout-s", type=int, default=3600)
    parser.add_argument("--disable-radix-cache", action="store_true")
    parser.add_argument("--page-size", type=int, default=None)
    parser.add_argument("--server-extra-args", action="append", default=[])

    # Evaluation
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Compute CER/WER/BLEU against ground truth natural_text.",
    )

    # Output
    parser.add_argument("--save-samples", type=int, default=10)
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--name", default=None)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this sweep.")

    visible_gpus = int(torch.cuda.device_count())
    tp_sizes = _parse_int_csv(args.tp_sizes)
    tp_sizes = [tp for tp in tp_sizes if 1 <= tp <= visible_gpus]
    if not tp_sizes:
        raise RuntimeError(
            f"No tp sizes are runnable with visible_gpus={visible_gpus}. "
            "Set CUDA_VISIBLE_DEVICES accordingly."
        )

    concurrencies = _parse_int_csv(args.concurrencies)
    concurrencies = [c for c in concurrencies if c >= 1]
    if not concurrencies:
        raise RuntimeError("No concurrencies specified.")

    # Parse Eagle3 config tuples: steps,topk,num_draft_tokens
    configs: list[tuple[int, int, int]] = []
    for cfg_str in args.config_list:
        parts = [int(x) for x in cfg_str.split(",") if x.strip()]
        if len(parts) != 3:
            raise ValueError(
                f"Config must be 'steps,topk,num_draft_tokens', got: '{cfg_str}'"
            )
        configs.append((parts[0], parts[1], parts[2]))

    if args.skip_baseline:
        configs = [(s, k, d) for s, k, d in configs if s > 0]

    has_eagle3_config = any(s > 0 for s, _, _ in configs)
    if has_eagle3_config and not args.draft_model:
        raise RuntimeError(
            "--draft-model is required when config-list includes Eagle3 configs "
            "(steps > 0)."
        )

    if not configs:
        raise RuntimeError("No configs to run (all filtered out).")

    config_labels = [_config_label(s, k, d) for s, k, d in configs]

    attention_backends = [
        s.strip() for s in args.attention_backends.split(",") if s.strip()
    ]
    device_sm = get_device_sm()
    attention_backends = _filter_attention_backends(
        attention_backends, device_sm=device_sm
    )

    # Load data
    data_dir = _resolve_data_dir(args.data_dir)
    questions, labels = _load_pages(data_dir, args.split, args.num_samples)

    # Create SGL function
    sgl_function = _create_ocr_sgl_function(max_tokens=int(args.max_new_tokens))

    # Results indexed by (backend, tp, concurrency, config_label)
    results: dict[tuple[str, int, int, str], SweepMetrics] = {}
    # Baseline is backend-agnostic; cache by tp and reuse across backends
    baseline_cache_by_tp: dict[int, dict[int, SweepMetrics]] = {}

    os.makedirs(args.output_dir, exist_ok=True)

    for backend_idx, backend in enumerate(attention_backends):
        for tp in tp_sizes:
            common_server_args = _build_common_server_args(args, backend=backend, tp=tp)

            for cfg_idx, (steps, topk, num_draft_tokens) in enumerate(configs):
                cl = config_labels[cfg_idx]
                is_baseline = steps == 0

                # Reuse cached baseline across backends
                if is_baseline and backend_idx > 0 and tp in baseline_cache_by_tp:
                    mode_metrics = baseline_cache_by_tp[tp]
                else:
                    # Build full server args
                    full_server_args = list(common_server_args)
                    if not is_baseline:
                        full_server_args += _build_eagle3_args(
                            args.draft_model, steps, topk, num_draft_tokens
                        )

                    port = find_available_port(20000 + cfg_idx)
                    base_url = f"http://127.0.0.1:{port}"

                    mode_metrics = _run_config_for_backend_tp(
                        mode_label=(f"backend={backend} tp={tp} {cl}"),
                        model_path=args.target_model,
                        base_url=base_url,
                        server_args=full_server_args,
                        expect_eagle3=not is_baseline,
                        sgl_function=sgl_function,
                        questions=questions,
                        labels=labels,
                        concurrencies=concurrencies,
                        args=args,
                    )

                    if is_baseline:
                        baseline_cache_by_tp[tp] = mode_metrics

                for conc, metrics in mode_metrics.items():
                    results[(backend, tp, conc, cl)] = metrics

    # Print summary
    _print_summary(
        args=args,
        attention_backends=attention_backends,
        tp_sizes=tp_sizes,
        concurrencies=concurrencies,
        device_sm=device_sm,
        config_labels=config_labels,
        results=results,
    )

    # Save full results to JSON
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(
        args.output_dir,
        f"{args.name + '_' if args.name else ''}sweep_results_{timestamp}.json",
    )
    serializable = {}
    for key, m in results.items():
        str_key = f"{key[0]}_tp{key[1]}_conc{key[2]}_{key[3]}"
        serializable[str_key] = asdict(m)
    with open(result_file, "w") as f:
        json.dump(
            {
                "target_model": args.target_model,
                "draft_model": args.draft_model,
                "split": args.split,
                "configs": [list(c) for c in configs],
                "config_labels": config_labels,
                "attention_backends": attention_backends,
                "tp_sizes": tp_sizes,
                "concurrencies": concurrencies,
                "results": serializable,
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to {result_file}")


if __name__ == "__main__":
    main()
