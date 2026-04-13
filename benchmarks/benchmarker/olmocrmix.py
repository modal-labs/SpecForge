"""
olmOCR-mix benchmark evaluation for SpecForge.

Evaluates OCR quality on the olmOCR-mix test split using text similarity
metrics (CER, WER, BLEU-4) against ground truth natural_text.

Unlike olmocrbench (structured test cases from olmOCR-bench), this benchmarker
uses the large-scale olmOCR-mix dataset split into train/test and compares
raw model OCR output to ground truth markdown.
"""

import json
import math
import os
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .base import Benchmarker
from .registry import BENCHMARKS
from .utils import BenchmarkMetrics, create_image_sgl_function

# Standard OCR prompt (same as olmocrbench)
_OCR_PROMPT = (
    "Please provide a natural, plain text representation of the document, "
    "formatted in Markdown. Skip any headers and footers. For ALL mathematical "
    "expressions, use LaTeX notation with \\( and \\) for inline equations and "
    "\\[ and \\] for display equations. Convert any tables into Markdown format."
)


# ---------------------------------------------------------------------------
# Text similarity metrics (pure Python, no external dependencies)
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: strip, collapse whitespace, normalize unicode."""
    text = unicodedata.normalize("NFC", text)
    # Collapse all whitespace runs to single space
    return " ".join(text.split())


def _levenshtein(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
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
                min(
                    curr_row[j] + 1,  # insert
                    prev_row[j + 1] + 1,  # delete
                    prev_row[j] + cost,  # substitute
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def _levenshtein_words(ref_words: List[str], hyp_words: List[str]) -> int:
    """Compute Levenshtein edit distance at word level."""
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
                min(
                    curr_row[j] + 1,
                    prev_row[j + 1] + 1,
                    prev_row[j] + cost,
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def _cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate: edit_distance(ref, hyp) / max(len(ref), 1)."""
    ref = _normalize_text(reference)
    hyp = _normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def _wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate: word-level edit distance / max(len(ref_words), 1)."""
    ref_words = _normalize_text(reference).split()
    hyp_words = _normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein_words(ref_words, hyp_words) / len(ref_words)


def _ngrams(tokens: List[str], n: int) -> Counter:
    """Count n-grams in a token list."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _bleu4(reference: str, hypothesis: str) -> float:
    """BLEU-4 score with brevity penalty."""
    ref_tokens = _normalize_text(reference).split()
    hyp_tokens = _normalize_text(hypothesis).split()

    if not ref_tokens or not hyp_tokens:
        return 0.0

    # Brevity penalty
    bp = min(1.0, math.exp(1.0 - len(ref_tokens) / len(hyp_tokens)))

    # n-gram precisions (1-4)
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
# Data directory resolution
# ---------------------------------------------------------------------------


def _resolve_data_dir() -> str:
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


# ---------------------------------------------------------------------------
# Benchmarker
# ---------------------------------------------------------------------------


@BENCHMARKS.register("olmocrmix")
class OlmOCRMixBenchmarker(Benchmarker):
    """Benchmark OCR quality on the olmOCR-mix test split via text similarity."""

    # Category name constants
    _CAT_TABLE = "table"
    _CAT_DIAGRAM = "diagram"
    _CAT_TEXT = "text-only"

    def __init__(
        self,
        num_samples: Optional[int] = None,
        subset: Optional[List[str]] = None,
        data_dir: Optional[str] = None,
    ):
        super().__init__(num_samples, subset)
        self.data_dir = data_dir or _resolve_data_dir()
        self._category_scores: Dict[str, float] = {}

    def _categorize(self, label: Dict[str, Any]) -> str:
        if label.get("is_table"):
            return self._CAT_TABLE
        if label.get("is_diagram"):
            return self._CAT_DIAGRAM
        return self._CAT_TEXT

    def load_data(self) -> Tuple[List[Dict[str, Any]], List[Any]]:
        index_path = os.path.join(self.data_dir, "page_index.jsonl")
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"page_index.jsonl not found at {self.data_dir}. "
                f"Run modal_download_olmocrmix.py first."
            )

        # Load test-split entries
        entries = []
        with open(index_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("split") != "test":
                    continue
                # Skip blank pages
                if not entry.get("natural_text"):
                    continue
                entries.append(entry)

        # Filter by subset categories if specified
        if self.subset:
            valid_cats = set(self.subset)
            filtered = []
            for e in entries:
                cat = self._categorize(e)
                if cat in valid_cats:
                    filtered.append(e)
            entries = filtered

        if not entries:
            raise ValueError(
                f"No test entries found in {index_path} "
                f"(subset={self.subset})"
            )

        # Truncate if num_samples set
        if self.num_samples is not None:
            entries = entries[: self.num_samples]

        # Build questions and labels
        questions: List[Dict[str, Any]] = []
        labels: List[Dict[str, Any]] = []
        png_dir = os.path.join(self.data_dir, "rendered_pngs")
        skipped = 0

        for entry in entries:
            png_path = os.path.join(png_dir, f"{entry['id']}.png")
            if not os.path.exists(png_path):
                skipped += 1
                continue
            questions.append({"image_path": png_path, "question": _OCR_PROMPT})
            labels.append(
                {
                    "id": entry["id"],
                    "natural_text": entry["natural_text"],
                    "is_table": entry.get("is_table", False),
                    "is_diagram": entry.get("is_diagram", False),
                }
            )

        print(
            f"  Loaded {len(questions)} test pages from olmOCR-mix"
            + (f" ({skipped} skipped — missing PNGs)" if skipped else "")
        )
        return questions, labels

    def create_sgl_function(self):
        return create_image_sgl_function(
            function_name="get_olmocrmix_answer",
            answer_key="answer",
            max_tokens=self.get_max_new_tokens(),
        )

    def extract_answer(
        self, output: str, label: Optional[Any] = None
    ) -> Optional[str]:
        return output  # Raw markdown is the prediction

    def compute_accuracy(
        self, predictions: List[Any], labels: List[Any]
    ) -> Optional[float]:
        if not labels:
            return None

        # Per-category accumulators: {cat: {"cer": [], "wer": [], "bleu": []}}
        cat_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: {"cer": [], "wer": [], "bleu": []}
        )
        all_cers: List[float] = []

        for prediction, label_info in zip(predictions, labels):
            ref = label_info.get("natural_text", "")
            hyp = prediction if prediction else ""
            cat = self._categorize(label_info)

            cer_val = _cer(ref, hyp)
            wer_val = _wer(ref, hyp)
            bleu_val = _bleu4(ref, hyp)

            cat_metrics[cat]["cer"].append(cer_val)
            cat_metrics[cat]["wer"].append(wer_val)
            cat_metrics[cat]["bleu"].append(bleu_val)
            all_cers.append(cer_val)

        # Print per-category results
        print("\n  olmOCR-mix per-category results:")
        print(f"    {'Category':20s}  {'CER':>8s}  {'WER':>8s}  {'BLEU-4':>8s}  {'Count':>6s}")
        print(f"    {'-' * 56}")

        for cat in sorted(cat_metrics.keys()):
            m = cat_metrics[cat]
            n = len(m["cer"])
            avg_cer = sum(m["cer"]) / n
            avg_wer = sum(m["wer"]) / n
            avg_bleu = sum(m["bleu"]) / n
            self._category_scores[cat] = 1.0 - avg_cer
            print(
                f"    {cat:20s}  "
                f"{avg_cer * 100:7.1f}%  "
                f"{avg_wer * 100:7.1f}%  "
                f"{avg_bleu * 100:7.1f}%  "
                f"{n:6d}"
            )

        # Overall
        overall_cer = sum(all_cers) / len(all_cers) if all_cers else 1.0
        overall_accuracy = 1.0 - overall_cer
        print(
            f"\n  Overall olmOCR-mix: CER={overall_cer * 100:.1f}%, "
            f"accuracy (1-CER)={overall_accuracy * 100:.1f}%"
        )
        return overall_accuracy

    def get_max_new_tokens(self) -> int:
        return 8192

    def run(self, *args, **kwargs):
        metrics_list = super().run(*args, **kwargs)
        # Attach per-category breakdown to each metric
        if metrics_list and self._category_scores:
            cat_perf = {
                cat: BenchmarkMetrics(
                    latency=0,
                    output_throughput=0,
                    accept_length=0,
                    accuracy=score,
                )
                for cat, score in self._category_scores.items()
            }
            for m in metrics_list:
                m.categorical_performance = cat_perf
        return metrics_list
