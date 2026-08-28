import argparse
import json
import re
from pathlib import Path

import pandas as pd
from transformers import pipeline


BASE_MODEL = "google/flan-t5-small"
FINE_TUNED_MODEL = "./flan-market-research-final"

EVALUATION_FILE = "data/evaluation.jsonl"
OUTPUT_FILE = "results/model_comparison.csv"
SUMMARY_FILE = "results/model_comparison_summary.csv"

MAX_NEW_TOKENS = 160


# ============================================================
# LOAD HELD-OUT EXAMPLES
# ============================================================

def load_examples(path, limit=None):
    examples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            examples.append(json.loads(line))

            if limit is not None and len(examples) >= limit:
                break

    return examples


# ============================================================
# GENERATION
# ============================================================

def generate(model_pipe, prompt):
    result = model_pipe(
        prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
    )

    return result[0]["generated_text"].strip()


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9$%.\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_words(text):
    return set(normalize_text(text).split())


# ============================================================
# AUTOMATED EVALUATION METRICS
# ============================================================

def keyword_overlap_pct(expected, generated):
    expected_words = get_words(expected)
    generated_words = get_words(generated)

    if not expected_words:
        return 0.0

    overlap = expected_words.intersection(generated_words)

    return round(
        100 * len(overlap) / len(expected_words),
        2,
    )


def numeric_consistency_pct(expected, generated):
    expected_numbers = re.findall(
        r"-?\$?\d+(?:,\d{3})*(?:\.\d+)?%?",
        str(expected),
    )

    generated_numbers = re.findall(
        r"-?\$?\d+(?:,\d{3})*(?:\.\d+)?%?",
        str(generated),
    )

    if not expected_numbers:
        return 100.0

    expected_set = set(expected_numbers)
    generated_set = set(generated_numbers)

    matched = expected_set.intersection(generated_set)

    return round(
        100 * len(matched) / len(expected_set),
        2,
    )


def completeness_pct(expected, generated):
    expected_parts = [
        part.strip()
        for part in re.split(r"[.;\n]", str(expected))
        if part.strip()
    ]

    if not expected_parts:
        return 0.0

    generated_normalized = normalize_text(generated)

    matched = 0

    for part in expected_parts:
        part_words = get_words(part)

        if not part_words:
            continue

        generated_words = get_words(generated_normalized)

        overlap = len(part_words.intersection(generated_words))

        if overlap / len(part_words) >= 0.5:
            matched += 1

    return round(
        100 * matched / len(expected_parts),
        2,
    )


def output_length_score(generated):
    word_count = len(str(generated).split())

    if 20 <= word_count <= 180:
        return 100.0

    if 10 <= word_count < 20:
        return 70.0

    if 180 < word_count <= 250:
        return 70.0

    if word_count < 10:
        return 40.0

    return 50.0


def repetition_rate_pct(text):
    words = normalize_text(text).split()

    if not words:
        return 0.0

    unique_words = len(set(words))
    repetition_rate = 1 - (unique_words / len(words))

    return round(repetition_rate * 100, 2)


def structure_score(text):
    text = str(text)

    indicators = [
        "\n",
        ":",
        "-",
        "recommend",
        "segment",
        "response",
        "value",
        "spending",
        "channel",
    ]

    score = sum(
        1 for indicator in indicators
        if indicator.lower() in text.lower()
    )

    return round(
        min(score / 5, 1.0) * 100,
        2,
    )


def evaluate_output(expected, generated):
    relevance = keyword_overlap_pct(
        expected,
        generated,
    )

    numeric_consistency = numeric_consistency_pct(
        expected,
        generated,
    )

    completeness = completeness_pct(
        expected,
        generated,
    )

    length_score = output_length_score(
        generated,
    )

    repetition = repetition_rate_pct(
        generated,
    )

    structure = structure_score(
        generated,
    )

    repetition_quality = max(
        0.0,
        100.0 - repetition,
    )

    overall = (
        relevance * 0.30
        + numeric_consistency * 0.25
        + completeness * 0.20
        + structure * 0.10
        + length_score * 0.05
        + repetition_quality * 0.10
    )

    return {
        "relevance_pct": relevance,
        "numeric_consistency_pct": numeric_consistency,
        "completeness_pct": completeness,
        "structure_pct": structure,
        "length_quality_pct": length_score,
        "repetition_rate_pct": repetition,
        "overall_score_100": round(overall, 2),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare base FLAN-T5-small with the fine-tuned "
            "market-research model on held-out evaluation data."
        )
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Number of held-out examples to evaluate. "
            "Default evaluates the entire evaluation dataset."
        ),
    )

    args = parser.parse_args()

    Path("results").mkdir(
        parents=True,
        exist_ok=True,
    )

    if not Path(EVALUATION_FILE).exists():
        raise FileNotFoundError(
            f"Held-out evaluation file not found: {EVALUATION_FILE}"
        )

    if not Path(FINE_TUNED_MODEL).exists():
        raise FileNotFoundError(
            f"Fine-tuned model directory not found: {FINE_TUNED_MODEL}"
        )

    print("=" * 75)
    print("SBA 928 - BASE VS FINE-TUNED MODEL COMPARISON")
    print("=" * 75)

    print(f"Base model: {BASE_MODEL}")
    print(f"Fine-tuned model: {FINE_TUNED_MODEL}")
    print(f"Evaluation dataset: {EVALUATION_FILE}")
    print("Device: CPU")
    print("=" * 75)

    print("\nLoading base model...")

    base = pipeline(
        "text2text-generation",
        model=BASE_MODEL,
        device=-1,
    )

    print("Loading fine-tuned model...")

    tuned = pipeline(
        "text2text-generation",
        model=FINE_TUNED_MODEL,
        device=-1,
    )

    held_out = load_examples(
        EVALUATION_FILE,
        args.limit,
    )

    print(
        f"\nHeld-out examples selected: {len(held_out)}"
    )

    rows = []

    for i, ex in enumerate(
        held_out,
        start=1,
    ):
        prompt = (
            f"Instruction: {ex['instruction']}\n"
            f"Context: {ex['context']}"
        )

        expected = ex["target"]

        base_output = generate(
            base,
            prompt,
        )

        tuned_output = generate(
            tuned,
            prompt,
        )

        base_metrics = evaluate_output(
            expected,
            base_output,
        )

        tuned_metrics = evaluate_output(
            expected,
            tuned_output,
        )

        rows.append(
            {
                "example": i,
                "instruction": ex["instruction"],
                "context": ex["context"],
                "expected_response": expected,

                "base_model_output": base_output,
                "base_relevance_pct":
                    base_metrics["relevance_pct"],
                "base_numeric_consistency_pct":
                    base_metrics["numeric_consistency_pct"],
                "base_completeness_pct":
                    base_metrics["completeness_pct"],
                "base_structure_pct":
                    base_metrics["structure_pct"],
                "base_length_quality_pct":
                    base_metrics["length_quality_pct"],
                "base_repetition_rate_pct":
                    base_metrics["repetition_rate_pct"],
                "base_overall_score_100":
                    base_metrics["overall_score_100"],

                "fine_tuned_model_output": tuned_output,
                "fine_tuned_relevance_pct":
                    tuned_metrics["relevance_pct"],
                "fine_tuned_numeric_consistency_pct":
                    tuned_metrics["numeric_consistency_pct"],
                "fine_tuned_completeness_pct":
                    tuned_metrics["completeness_pct"],
                "fine_tuned_structure_pct":
                    tuned_metrics["structure_pct"],
                "fine_tuned_length_quality_pct":
                    tuned_metrics["length_quality_pct"],
                "fine_tuned_repetition_rate_pct":
                    tuned_metrics["repetition_rate_pct"],
                "fine_tuned_overall_score_100":
                    tuned_metrics["overall_score_100"],
            }
        )

        print(
            f"\n=== HELD-OUT EXAMPLE {i} ==="
        )

        print("\nEXPECTED:")
        print(expected)

        print("\nBASE MODEL:")
        print(base_output)

        print(
            "\nBASE SCORE:",
            f"{base_metrics['overall_score_100']:.2f}/100",
        )

        print("\nFINE-TUNED MODEL:")
        print(tuned_output)

        print(
            "\nFINE-TUNED SCORE:",
            f"{tuned_metrics['overall_score_100']:.2f}/100",
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = pd.DataFrame(
        [
            {
                "model": "Base FLAN-T5-small",
                "test_sample_size": len(df),
                "mean_relevance_pct":
                    df["base_relevance_pct"].mean(),
                "mean_numeric_consistency_pct":
                    df[
                        "base_numeric_consistency_pct"
                    ].mean(),
                "mean_completeness_pct":
                    df["base_completeness_pct"].mean(),
                "mean_structure_pct":
                    df["base_structure_pct"].mean(),
                "mean_repetition_rate_pct":
                    df["base_repetition_rate_pct"].mean(),
                "mean_overall_score_100":
                    df["base_overall_score_100"].mean(),
            },
            {
                "model": "Fine-Tuned FLAN-T5-small",
                "test_sample_size": len(df),
                "mean_relevance_pct":
                    df[
                        "fine_tuned_relevance_pct"
                    ].mean(),
                "mean_numeric_consistency_pct":
                    df[
                        "fine_tuned_numeric_consistency_pct"
                    ].mean(),
                "mean_completeness_pct":
                    df[
                        "fine_tuned_completeness_pct"
                    ].mean(),
                "mean_structure_pct":
                    df[
                        "fine_tuned_structure_pct"
                    ].mean(),
                "mean_repetition_rate_pct":
                    df[
                        "fine_tuned_repetition_rate_pct"
                    ].mean(),
                "mean_overall_score_100":
                    df[
                        "fine_tuned_overall_score_100"
                    ].mean(),
            },
        ]
    )

    numeric_columns = summary.select_dtypes(
        include="number"
    ).columns

    summary[numeric_columns] = (
        summary[numeric_columns].round(2)
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    base_mean = (
        df["base_overall_score_100"].mean()
    )

    tuned_mean = (
        df["fine_tuned_overall_score_100"].mean()
    )

    improvement = tuned_mean - base_mean

    # ========================================================
    # FINAL TERMINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("MODEL COMPARISON COMPLETE")
    print("=" * 75)

    print(
        f"Held-out test sample size: {len(df)}"
    )

    print("\nBASE MODEL:")
    print(
        f"Mean Overall Score: "
        f"{base_mean:.2f}/100"
    )

    print("\nFINE-TUNED MODEL:")
    print(
        f"Mean Overall Score: "
        f"{tuned_mean:.2f}/100"
    )

    print(
        f"\nImprovement: "
        f"{improvement:+.2f} points"
    )

    if tuned_mean > base_mean:
        print(
            "\nBest overall model: "
            "Fine-Tuned FLAN-T5-small"
        )
    elif base_mean > tuned_mean:
        print(
            "\nBest overall model: "
            "Base FLAN-T5-small"
        )
    else:
        print(
            "\nOverall result: Tie"
        )

    print("\nDetailed comparison saved to:")
    print(OUTPUT_FILE)

    print("\nSummary saved to:")
    print(SUMMARY_FILE)

    print(
        "\nNOTE: These automated metrics are "
        "heuristic quality indicators."
    )

    print(
        "They should be interpreted together with "
        "human review of relevance, factual consistency, "
        "business usefulness, formatting, and potential bias."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()

    
