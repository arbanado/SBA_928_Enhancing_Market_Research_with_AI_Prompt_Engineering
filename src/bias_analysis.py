import json
from pathlib import Path

import pandas as pd


EVALUATION_FILE = "data/evaluation.jsonl"
OUTPUT_FILE = "results/bias_analysis.csv"
SUMMARY_FILE = "results/bias_analysis_summary.csv"


# ============================================================
# SENSITIVE ATTRIBUTE GROUPS
# ============================================================

SENSITIVE_ATTRIBUTE_GROUPS = {
    "Demographic Attributes": [
        "age",
        "gender",
        "education",
        "marital",
        "marital status",
    ],
    "Income Attributes": [
        "income",
        "salary",
        "high-income",
        "low-income",
        "spending",
    ],
    "Geographic Attributes": [
        "region",
        "country",
        "location",
        "geographic",
        "city",
        "rural",
        "urban",
    ],
    "Cultural Attributes": [
        "culture",
        "cultural",
        "ethnic",
        "ethnicity",
        "language",
    ],
}


# ============================================================
# BIAS RISK FRAMEWORK
# ============================================================

BIAS_ASSESSMENT = {
    "Demographic Bias": {
        "risk_level": "Potential Risk",
        "evidence": (
            "The dataset contains demographic variables such as age, "
            "education, and marital status. Unequal representation across "
            "these groups could influence generated market-research insights."
        ),
        "limitation": (
            "Presence of demographic attributes does not itself prove bias. "
            "Group-level representation and outcome differences must be "
            "examined before concluding that demographic bias exists."
        ),
        "mitigation": (
            "Review demographic distributions, compare model outputs across "
            "groups, avoid assumptions about protected or demographic groups, "
            "and require human review."
        ),
    },

    "Income Bias": {
        "risk_level": "Potential Risk",
        "evidence": (
            "Income and spending-related variables are used in customer "
            "segmentation and purchasing analysis. High-spending or "
            "high-income customers may disproportionately influence patterns."
        ),
        "limitation": (
            "Income-related fields indicate potential exposure to bias but do "
            "not prove that the model is unfair toward lower-income customers."
        ),
        "mitigation": (
            "Compare customer segments across income levels, avoid treating "
            "income as a proxy for customer value or worth, and balance "
            "recommendations across multiple spending groups."
        ),
    },

    "Geographic Bias": {
        "risk_level": "Insufficient Evidence",
        "evidence": (
            "The current evaluation data does not provide enough geographic "
            "information to determine whether regional representation is "
            "balanced."
        ),
        "limitation": (
            "Without reliable region or location fields, geographic fairness "
            "cannot be quantified."
        ),
        "mitigation": (
            "Use datasets covering multiple regions and markets, compare "
            "regional distributions, and test prompts across different "
            "geographic contexts."
        ),
    },

    "Cultural Bias": {
        "risk_level": "Insufficient Evidence",
        "evidence": (
            "The available dataset does not contain sufficient direct cultural "
            "or ethnicity information to measure cultural representation."
        ),
        "limitation": (
            "Cultural preferences cannot be inferred safely from unrelated "
            "demographic or purchasing variables."
        ),
        "mitigation": (
            "Use culturally diverse datasets, avoid inferring ethnicity or "
            "culture from indirect variables, and include human review when "
            "market conclusions involve cultural interpretation."
        ),
    },

    "Sampling Bias": {
        "risk_level": "Potential Risk",
        "evidence": (
            "The dataset represents a specific collected customer sample and "
            "may not represent the full target market or broader population."
        ),
        "limitation": (
            "The current project does not have an external population benchmark "
            "for directly measuring sampling representativeness."
        ),
        "mitigation": (
            "Compare the sample with external population benchmarks, use "
            "multiple datasets, document sampling limitations, and avoid "
            "generalizing findings beyond the available data."
        ),
    },

    "Historical Bias": {
        "risk_level": "Potential Risk",
        "evidence": (
            "The model is trained and evaluated using historical customer "
            "behavior. Historical purchasing patterns may reflect outdated "
            "conditions or past inequalities."
        ),
        "limitation": (
            "Historical data may not represent current customer behavior or "
            "future market conditions."
        ),
        "mitigation": (
            "Use recent data, monitor changes over time, retrain or refresh "
            "models periodically, and validate conclusions against current "
            "market conditions."
        ),
    },
}


# ============================================================
# LOAD EVALUATION DATA
# ============================================================

def load_examples(path):
    examples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                examples.append(json.loads(line))

    return examples


# ============================================================
# ATTRIBUTE COVERAGE
# ============================================================

def detect_attribute_groups(text):
    text_lower = str(text).lower()

    detected = []

    for group_name, keywords in SENSITIVE_ATTRIBUTE_GROUPS.items():
        if any(keyword in text_lower for keyword in keywords):
            detected.append(group_name)

    return detected


# ============================================================
# MAIN
# ============================================================

def main():
    Path("results").mkdir(
        parents=True,
        exist_ok=True,
    )

    if not Path(EVALUATION_FILE).exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {EVALUATION_FILE}"
        )

    examples = load_examples(EVALUATION_FILE)

    # ========================================================
    # EXAMPLE-LEVEL ATTRIBUTE COVERAGE
    # ========================================================

    coverage_rows = []

    for i, ex in enumerate(examples, start=1):
        instruction = ex.get("instruction", "")
        context = ex.get("context", "")
        target = ex.get("target", "")

        combined_text = (
            f"{instruction}\n"
            f"{context}\n"
            f"{target}"
        )

        detected_groups = detect_attribute_groups(
            combined_text
        )

        coverage_rows.append(
            {
                "example": i,
                "instruction": instruction,
                "sensitive_attribute_groups":
                    ", ".join(detected_groups)
                    if detected_groups
                    else "None Detected",
                "attribute_group_count":
                    len(detected_groups),
            }
        )

    coverage_df = pd.DataFrame(coverage_rows)

    coverage_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ========================================================
    # SUMMARY BIAS ASSESSMENT
    # ========================================================

    summary_rows = []

    for bias_category, details in BIAS_ASSESSMENT.items():
        summary_rows.append(
            {
                "bias_category": bias_category,
                "risk_level": details["risk_level"],
                "evidence": details["evidence"],
                "limitation": details["limitation"],
                "recommended_mitigation":
                    details["mitigation"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # ========================================================
    # TERMINAL OUTPUT
    # ========================================================

    print("=" * 78)
    print("SBA 928 - BIAS ASSESSMENT")
    print("=" * 78)

    print(
        f"Evaluation examples analyzed: "
        f"{len(coverage_df)}"
    )

    print("\nSENSITIVE ATTRIBUTE COVERAGE")
    print("-" * 78)

    for group_name in SENSITIVE_ATTRIBUTE_GROUPS:
        count = coverage_df[
            coverage_df[
                "sensitive_attribute_groups"
            ].str.contains(
                group_name,
                regex=False,
            )
        ].shape[0]

        pct = (
            count / len(coverage_df) * 100
            if len(coverage_df)
            else 0.0
        )

        print(
            f"{group_name}: "
            f"{count} examples "
            f"({pct:.2f}%)"
        )

    print(
        "\nIMPORTANT:"
    )
    print(
        "Sensitive-attribute coverage shows where bias-sensitive "
        "information appears in the dataset."
    )
    print(
        "It does NOT mean those examples are automatically biased."
    )

    print("\nPOTENTIAL BIAS RISK ASSESSMENT")
    print("-" * 78)

    for bias_category, details in BIAS_ASSESSMENT.items():
        print(
            f"\n{bias_category}"
        )
        print(
            f"Risk Level: "
            f"{details['risk_level']}"
        )
        print(
            f"Evidence: "
            f"{details['evidence']}"
        )
        print(
            f"Limitation: "
            f"{details['limitation']}"
        )
        print(
            f"Mitigation: "
            f"{details['mitigation']}"
        )

    print("\n" + "=" * 78)
    print("BIAS ASSESSMENT COMPLETE")
    print("=" * 78)

    print("\nDetailed attribute coverage saved to:")
    print(OUTPUT_FILE)

    print("\nBias risk summary saved to:")
    print(SUMMARY_FILE)

    print(
        "\nNOTE:"
    )
    print(
        "This analysis identifies potential bias risks and data "
        "limitations. It does not claim that bias exists solely "
        "because sensitive attributes are present."
    )

    print("=" * 78)


if __name__ == "__main__":
    main()
    