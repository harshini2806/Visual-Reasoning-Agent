"""
run_eval.py — Evaluation: Baseline vs. Visual Reasoning Pipeline

Pulls a subset of A-OKVQA from HuggingFace Datasets, runs both:
  (a) Baseline — single BLIP-2 call on the full image
  (b) Pipeline — full decompose → ground → aggregate

Metrics:
  - Exact match accuracy
  - Soft accuracy (token F1 against multiple-choice answer set)
  - Average latency per query

Results are saved to eval/results.json.

Usage (in Colab / with GPU):
    python eval/run_eval.py --n 100 --split val --output eval/results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from src.pipeline import VisualReasoningPipeline

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ---------------------------------------------------------------------------
# Dataset loading helpers
# ---------------------------------------------------------------------------

def load_aokvqa(split: str = "validation", n: int = 100):
    """
    Load A-OKVQA from HuggingFace Datasets.
    Returns a list of dicts with keys: image (PIL), question, choices, correct_choice_idx.
    """
    from datasets import load_dataset
    logger.info(f"Loading A-OKVQA ({split}, first {n} examples)...")
    ds = load_dataset("HuggingFaceM4/A-OKVQA", split=split, streaming=True)
    examples = []
    for item in ds:
        if len(examples) >= n:
            break
        try:
            examples.append({
                "image": item["image"].convert("RGB"),
                "question": item["question"],
                "choices": item["choices"],
                "correct_choice_idx": item["correct_choice_idx"],
                "direct_answers": item.get("direct_answers", []),
            })
        except Exception as e:
            logger.warning(f"Skipping item: {e}")
    logger.info(f"Loaded {len(examples)} examples.")
    return examples


def load_gqa(split: str = "validation", n: int = 100):
    """
    Fallback: Load GQA from HuggingFace Datasets.
    """
    from datasets import load_dataset
    logger.info(f"Loading GQA ({split}, first {n} examples)...")
    ds = load_dataset("lmms-lab/GQA", name="testdev_balanced_images", split=split, streaming=True)
    examples = []
    for item in ds:
        if len(examples) >= n:
            break
        try:
            examples.append({
                "image": item["image"].convert("RGB"),
                "question": item["question"],
                "choices": [],
                "correct_choice_idx": -1,
                "direct_answers": [item["answer"]],
            })
        except Exception as e:
            logger.warning(f"Skipping GQA item: {e}")
    return examples


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def exact_match(prediction: str, choices: list[str], correct_idx: int, direct_answers: list[str]) -> int:
    """Return 1 if prediction matches any correct answer exactly (case-insensitive)."""
    pred = prediction.lower().strip().rstrip(".")
    # Multiple-choice
    if choices and 0 <= correct_idx < len(choices):
        if pred == choices[correct_idx].lower().strip():
            return 1
    # Direct answers
    for ans in direct_answers:
        if pred == ans.lower().strip():
            return 1
    return 0


def soft_accuracy(prediction: str, choices: list[str], correct_idx: int, direct_answers: list[str]) -> float:
    """
    Token-level F1 soft accuracy.
    Maximum F1 over all valid answers.
    """
    def token_f1(pred: str, target: str) -> float:
        pred_tokens = set(pred.lower().split())
        target_tokens = set(target.lower().split())
        if not pred_tokens or not target_tokens:
            return 0.0
        common = pred_tokens & target_tokens
        if not common:
            return 0.0
        p = len(common) / len(pred_tokens)
        r = len(common) / len(target_tokens)
        return 2 * p * r / (p + r)

    pred = prediction.strip()
    candidates = list(direct_answers)
    if choices and 0 <= correct_idx < len(choices):
        candidates.append(choices[correct_idx])

    if not candidates:
        return 0.0
    return max(token_f1(pred, c) for c in candidates)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(
    examples: list[dict],
    pipeline: VisualReasoningPipeline,
    output_path: str = "eval/results.json",
) -> dict:
    baseline_em, pipeline_em = [], []
    baseline_soft, pipeline_soft = [], []
    baseline_latencies, pipeline_latencies = [], []
    per_example = []

    for i, ex in enumerate(examples):
        logger.info(f"\n{'='*60}")
        logger.info(f"Example {i+1}/{len(examples)}: {ex['question']}")

        image = ex["image"]
        question = ex["question"]
        choices = ex["choices"]
        correct_idx = ex["correct_choice_idx"]
        direct_answers = ex["direct_answers"]

        # ── Baseline ───────────────────────────────────────────────────
        try:
            t0 = time.perf_counter()
            baseline_result = pipeline.run_baseline(image, question)
            b_ans = baseline_result["answer"]
            b_lat = baseline_result["latency_s"]
        except Exception as e:
            logger.error(f"Baseline failed: {e}")
            b_ans = ""
            b_lat = 0.0

        b_em = exact_match(b_ans, choices, correct_idx, direct_answers)
        b_soft = soft_accuracy(b_ans, choices, correct_idx, direct_answers)
        baseline_em.append(b_em)
        baseline_soft.append(b_soft)
        baseline_latencies.append(b_lat)

        # ── Pipeline ───────────────────────────────────────────────────
        try:
            pipe_result = pipeline.run(image, question)
            p_ans = pipe_result.final_answer
            p_lat = pipe_result.total_time_s
            sub_qs = pipe_result.sub_questions
            reasoning = pipe_result.reasoning_chain
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            p_ans = ""
            p_lat = 0.0
            sub_qs = []
            reasoning = ""

        p_em = exact_match(p_ans, choices, correct_idx, direct_answers)
        p_soft = soft_accuracy(p_ans, choices, correct_idx, direct_answers)
        pipeline_em.append(p_em)
        pipeline_soft.append(p_soft)
        pipeline_latencies.append(p_lat)

        logger.info(
            f"  Baseline: '{b_ans}' | EM={b_em} Soft={b_soft:.2f} Lat={b_lat:.2f}s"
        )
        logger.info(
            f"  Pipeline: '{p_ans}' | EM={p_em} Soft={p_soft:.2f} Lat={p_lat:.2f}s"
        )

        per_example.append({
            "idx": i,
            "question": question,
            "choices": choices,
            "correct_choice_idx": correct_idx,
            "direct_answers": direct_answers,
            "baseline": {"answer": b_ans, "em": b_em, "soft": b_soft, "latency_s": b_lat},
            "pipeline": {
                "answer": p_ans,
                "em": p_em,
                "soft": p_soft,
                "latency_s": p_lat,
                "sub_questions": sub_qs,
                "reasoning_chain": reasoning,
            },
        })

    n = len(examples)
    summary = {
        "n_examples": n,
        "baseline": {
            "exact_match_acc": sum(baseline_em) / n,
            "soft_acc": sum(baseline_soft) / n,
            "avg_latency_s": sum(baseline_latencies) / n,
        },
        "pipeline": {
            "exact_match_acc": sum(pipeline_em) / n,
            "soft_acc": sum(pipeline_soft) / n,
            "avg_latency_s": sum(pipeline_latencies) / n,
        },
        "delta": {
            "exact_match": sum(pipeline_em) / n - sum(baseline_em) / n,
            "soft_acc": sum(pipeline_soft) / n - sum(baseline_soft) / n,
        },
    }

    logger.info("\n" + "="*60)
    logger.info("EVALUATION SUMMARY")
    logger.info("="*60)
    logger.info(f"{'Metric':<30} {'Baseline':>12} {'Pipeline':>12} {'Delta':>10}")
    logger.info("-"*65)
    logger.info(f"{'Exact Match Acc':<30} {summary['baseline']['exact_match_acc']:>12.3f} {summary['pipeline']['exact_match_acc']:>12.3f} {summary['delta']['exact_match']:>+10.3f}")
    logger.info(f"{'Soft Accuracy (Token F1)':<30} {summary['baseline']['soft_acc']:>12.3f} {summary['pipeline']['soft_acc']:>12.3f} {summary['delta']['soft_acc']:>+10.3f}")
    logger.info(f"{'Avg Latency (s)':<30} {summary['baseline']['avg_latency_s']:>12.2f} {summary['pipeline']['avg_latency_s']:>12.2f} {'n/a':>10}")

    results = {"summary": summary, "per_example": per_example}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {output_path}")
    return results


# ---------------------------------------------------------------------------
# Failure analysis helper
# ---------------------------------------------------------------------------

def print_failure_analysis(results: dict, n_success: int = 3, n_failure: int = 2):
    """
    Print top-N cases where pipeline helped, and top-N where it hurt.
    """
    per_ex = results["per_example"]
    # Helped: pipeline correct, baseline wrong
    helped = [e for e in per_ex if e["pipeline"]["em"] > e["baseline"]["em"]]
    # Hurt: pipeline wrong, baseline correct
    hurt = [e for e in per_ex if e["pipeline"]["em"] < e["baseline"]["em"]]

    print("\n" + "="*60)
    print("FAILURE ANALYSIS")
    print("="*60)

    print(f"\n✅ Cases where pipeline HELPED ({len(helped)} total):")
    for ex in helped[:n_success]:
        print(f"  Q: {ex['question']}")
        print(f"  Sub-questions: {ex['pipeline']['sub_questions']}")
        print(f"  Baseline: {ex['baseline']['answer']} | Pipeline: {ex['pipeline']['answer']}")
        print()

    print(f"\n❌ Cases where pipeline HURT ({len(hurt)} total):")
    for ex in hurt[:n_failure]:
        print(f"  Q: {ex['question']}")
        print(f"  Sub-questions: {ex['pipeline']['sub_questions']}")
        print(f"  Baseline: {ex['baseline']['answer']} | Pipeline: {ex['pipeline']['answer']}")
        print(f"  Reasoning: {ex['pipeline']['reasoning_chain'][:200]}...")
        print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate baseline vs. pipeline on A-OKVQA/GQA.")
    parser.add_argument("--n", type=int, default=100, help="Number of examples to evaluate.")
    parser.add_argument("--dataset", default="aokvqa", choices=["aokvqa", "gqa"])
    parser.add_argument("--split", default="validation", help="Dataset split.")
    parser.add_argument("--output", default="eval/results.json", help="Output JSON path.")
    parser.add_argument(
        "--decomposer-model", default="Qwen/Qwen2.5-3B-Instruct",
        help="HuggingFace model ID for the reasoning LLM."
    )
    parser.add_argument(
        "--vlm-model", default="Salesforce/blip2-opt-2.7b",
        help="HuggingFace model ID for the VLM."
    )
    args = parser.parse_args()

    # Load dataset
    if args.dataset == "aokvqa":
        examples = load_aokvqa(split=args.split, n=args.n)
    else:
        examples = load_gqa(split=args.split, n=args.n)

    # Load pipeline
    pipe = VisualReasoningPipeline(
        decomposer_model_id=args.decomposer_model,
        vlm_model_id=args.vlm_model,
    )

    # Run evaluation
    results = run_evaluation(examples, pipe, output_path=args.output)
    print_failure_analysis(results)
