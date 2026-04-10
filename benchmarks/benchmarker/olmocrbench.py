"""
olmOCR-bench benchmark evaluation for SpecForge - references https://github.com/allenai/olmocr/tree/main/olmocr/bench
"""

import base64
import glob
import json
import os
import shutil
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .base import Benchmarker
from .registry import BENCHMARKS
from .utils import BenchmarkMetrics, create_image_sgl_function

try:
    from olmocr.bench.tests import BaselineTest, BasePDFTest, load_single_test
    from olmocr.data.renderpdf import render_pdf_to_base64png

    _HAS_OLMOCR = True
except ImportError:
    _HAS_OLMOCR = False

# Standard olmOCR-bench prompt (from olmocr.bench.prompts.build_basic_prompt)
_OCR_PROMPT = (
    "Please provide a natural, plain text representation of the document, "
    "formatted in Markdown. Skip any headers and footers. For ALL mathematical "
    "expressions, use LaTeX notation with \\( and \\) for inline equations and "
    "\\[ and \\] for display equations. Convert any tables into Markdown format."
)


def _resolve_data_dir() -> str:

    env_dir = os.environ.get("OLMOCR_BENCH_DIR")
    if env_dir and os.path.isdir(env_dir):
        return os.path.abspath(env_dir)

    candidates = [
        "data/olmOCR-bench/bench_data",
        "../data/olmOCR-bench/bench_data",
        "../../data/olmOCR-bench/bench_data",
        "olmOCR-bench/bench_data",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return os.path.abspath(c)

    raise FileNotFoundError(
        "olmOCR-bench data not found. Set OLMOCR_BENCH_DIR env var or place data "
        "at ./data/olmOCR-bench/bench_data/. Download with:\n"
        "  huggingface-cli download --repo-type dataset allenai/olmOCR-bench --local-dir ./olmOCR-bench"
    )


@BENCHMARKS.register("olmocrbench")
class OlmOCRBenchmarker(Benchmarker):

    def __init__(
        self,
        num_samples: Optional[int] = None,
        subset: Optional[List[str]] = None,
        include_math: bool = True,
    ):
        super().__init__(num_samples, subset)
        self.data_dir = _resolve_data_dir()
        self.cache_dir: Optional[str] = None
        self._owns_cache = False
        self._include_math = include_math
        self.test_to_jsonl: Dict[str, str] = {}
        self._math_tests_skipped = 0

    def _load_tests_from_jsonl(self, jsonl_file: str) -> List[BasePDFTest]:
        """Load tests from a JSONL file, skipping math tests and failures."""
        tests = []
        jsonl_basename = os.path.basename(jsonl_file)
        with open(jsonl_file, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    print(f"  Warning: invalid JSON on line {line_num} of {jsonl_basename}")
                    continue

                # Skip math tests (require KaTeX + playwright, very slow to load)
                if not self._include_math and data.get("type") == "math":
                    self._math_tests_skipped += 1
                    continue

                try:
                    test = load_single_test(data)
                    tests.append(test)
                    self.test_to_jsonl[test.id] = jsonl_basename
                except Exception as e:
                    if data.get("type") == "math":
                        self._math_tests_skipped += 1
                    else:
                        print(f"  Warning: skipped test on line {line_num} of {jsonl_basename}: {e}")
        return tests

    def _render_page(self, pdf_path: str, page: int, output_path: str):
        base64_png = render_pdf_to_base64png(
            pdf_path, page_num=page, target_longest_image_dim=2048
        )
        png_bytes = base64.b64decode(base64_png)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(png_bytes)

    def load_data(self) -> Tuple[List[Dict[str, Any]], List[Any]]:
        if not _HAS_OLMOCR:
            raise ImportError(
                "olmocr package required for olmOCR-bench. "
                "Install with: pip install olmocr[bench]"
            )

        # Find and filter JSONL files
        jsonl_files = sorted(glob.glob(os.path.join(self.data_dir, "*.jsonl")))
        if self.subset:
            jsonl_files = [
                f
                for f in jsonl_files
                if os.path.splitext(os.path.basename(f))[0] in self.subset
            ]
        if not jsonl_files:
            available = [
                os.path.splitext(os.path.basename(f))[0]
                for f in glob.glob(os.path.join(self.data_dir, "*.jsonl"))
            ]
            raise FileNotFoundError(
                f"No matching JSONL files in {self.data_dir} "
                f"(subset={self.subset}, available={available})"
            )

        # Load all tests
        all_tests: List[BasePDFTest] = []
        for jsonl_file in jsonl_files:
            tests = self._load_tests_from_jsonl(jsonl_file)
            all_tests.extend(tests)
            print(f"  Loaded {len(tests)} tests from {os.path.basename(jsonl_file)}")

        if self._math_tests_skipped > 0:
            print(
                f"  Skipped {self._math_tests_skipped} math tests "
                f"(playwright/KaTeX not available)"
            )

        if not all_tests:
            msg = "No valid tests loaded from JSONL files."
            if self._math_tests_skipped > 0:
                msg += (
                    f" ({self._math_tests_skipped} math tests skipped -- "
                    f"install playwright: pip install playwright && "
                    f"playwright install chromium)"
                )
            raise ValueError(msg)

        # Group tests by (pdf, page)
        page_tests: Dict[Tuple[str, int], List[BasePDFTest]] = defaultdict(list)
        for test in all_tests:
            page_tests[(test.pdf, test.page)].append(test)

        # Add baseline tests for pages that don't have one
        for pdf, page in list(page_tests.keys()):
            if not any(t.type == "baseline" for t in page_tests[(pdf, page)]):
                baseline = BaselineTest(
                    id=f"{pdf}_pg{page}_baseline",
                    pdf=pdf,
                    page=page,
                    type="baseline",
                )
                page_tests[(pdf, page)].append(baseline)
                self.test_to_jsonl[baseline.id] = "baseline"


        unique_pages = sorted(page_tests.keys())
        if self.num_samples is not None:
            unique_pages = unique_pages[: self.num_samples]


        prerendered_dir = os.path.join(self.data_dir, "rendered_pngs")
        if os.path.isdir(prerendered_dir):
            self.cache_dir = prerendered_dir
            self._owns_cache = False
        else:
            self.cache_dir = os.path.join(".cache", "olmocrbench_specforge")
            os.makedirs(self.cache_dir, exist_ok=True)
            self._owns_cache = True


        questions: List[Dict[str, Any]] = []
        labels: List[Dict[str, Any]] = []
        pdf_dir = os.path.join(self.data_dir, "pdfs")
        skipped_pages = 0

        for pdf, page in unique_pages:
            pdf_stem = os.path.splitext(pdf)[0]
            png_filename = f"{pdf_stem}_pg{page}.png"
            png_path = os.path.join(self.cache_dir, png_filename)


            if not os.path.exists(png_path):
                pdf_path = os.path.join(pdf_dir, pdf)
                if not os.path.exists(pdf_path):
                    print(f"  Warning: PDF not found: {pdf}, skipping")
                    skipped_pages += 1
                    continue
                try:
                    self._render_page(pdf_path, page, png_path)
                except Exception as e:
                    print(f"  Warning: render failed for {pdf} page {page}: {e}")
                    skipped_pages += 1
                    continue


            jsonl_sources: Dict[str, List[BasePDFTest]] = defaultdict(list)
            for test in page_tests[(pdf, page)]:
                src = self.test_to_jsonl.get(test.id, "baseline")
                jsonl_sources[src].append(test)

            questions.append({"image_path": png_path, "question": _OCR_PROMPT})
            labels.append(
                {
                    "pdf": pdf,
                    "page": page,
                    "tests": page_tests[(pdf, page)],
                    "jsonl_sources": dict(jsonl_sources),
                }
            )

        total_tests = sum(len(lbl["tests"]) for lbl in labels)
        print(
            f"  Prepared {len(questions)} pages with {total_tests} tests"
            + (f" ({skipped_pages} pages skipped)" if skipped_pages else "")
        )
        return questions, labels

    def create_sgl_function(self):
        return create_image_sgl_function(
            function_name="get_olmocrbench_answer",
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

        # Run all tests, group results by JSONL source
        jsonl_results: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"passed": 0, "total": 0}
        )

        for prediction, label_info in zip(predictions, labels):
            md_content = prediction if prediction else ""
            for test in label_info["tests"]:
                jsonl_file = self.test_to_jsonl.get(test.id, "baseline")
                jsonl_results[jsonl_file]["total"] += 1
                try:
                    passed, _ = test.run(md_content)
                    if passed:
                        jsonl_results[jsonl_file]["passed"] += 1
                except Exception:
                    pass  # Count as failed

        jsonl_scores = []
        self._category_scores: Dict[str, float] = {}
        print("\n  olmOCR-bench per-category results:")
        for jsonl_file in sorted(jsonl_results.keys()):
            r = jsonl_results[jsonl_file]
            if r["total"] > 0:
                score = r["passed"] / r["total"]
                jsonl_scores.append(score)
                self._category_scores[jsonl_file] = score
                print(
                    f"    {jsonl_file:30s}: "
                    f"{score * 100:5.1f}% ({r['passed']}/{r['total']})"
                )

        if not self._include_math and self._math_tests_skipped > 0:
            print(
                f"    (excluded {self._math_tests_skipped} math tests -- "
                f"set include_math=True for full coverage)"
            )

        overall = sum(jsonl_scores) / len(jsonl_scores) if jsonl_scores else 0.0
        print(f"  Overall olmOCR-bench score: {overall * 100:.1f}%")
        return overall

    def get_max_new_tokens(self) -> int:
        return 8192

    def run(self, *args, **kwargs):
        try:
            metrics_list = super().run(*args, **kwargs)
            # Attach per-category breakdown to each metric so it appears in the JSON report
            if metrics_list and hasattr(self, "_category_scores"):
                cat_perf = {
                    cat: BenchmarkMetrics(
                        latency=0, output_throughput=0, accept_length=0,
                        accuracy=score,
                    )
                    for cat, score in self._category_scores.items()
                }
                if not self._include_math and self._math_tests_skipped > 0:
                    cat_perf["_math_tests_skipped"] = BenchmarkMetrics(
                        latency=0, output_throughput=0, accept_length=0,
                        accuracy=None,
                        num_questions=self._math_tests_skipped,
                    )
                for m in metrics_list:
                    m.categorical_performance = cat_perf
            return metrics_list
        finally:
            if self._owns_cache and self.cache_dir and os.path.exists(self.cache_dir):
                shutil.rmtree(self.cache_dir)
                print(f"  Cleaned up temporary directory: {self.cache_dir}")
