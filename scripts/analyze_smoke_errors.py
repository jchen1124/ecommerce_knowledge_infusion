"""Produce a reproducible error analysis for the four validation smoke runs."""

import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate_file, is_missing, normalize_text, parse_gold  # noqa: E402


PREDICTION_PATHS = {
    condition: PROJECT_ROOT / "results" / "raw_predictions" / f"{condition}_smoke.jsonl"
    for condition in ("baseline", "whole_guide", "shallow", "semi_deep")
}
JSON_OUTPUT = PROJECT_ROOT / "results" / "smoke_error_analysis.json"
MARKDOWN_OUTPUT = PROJECT_ROOT / "results" / "smoke_error_analysis.md"
PRODUCT_FIELD_NAMES = {"product title", "product feature", "product description"}


def classify_value_error(result):
    parse_result = result.get("parse", {})
    if not parse_result.get("valid"):
        return "invalid_json"

    prediction = parse_result["prediction"]
    predicted_value = prediction.get("value")
    gold = parse_gold(result["gold_output"])
    gold_values = [item.get("value") for item in gold]
    gold_missing = all(is_missing(value) for value in gold_values)

    if is_missing(predicted_value):
        return "correct_value" if gold_missing else "false_missing"
    if gold_missing:
        return "unsupported_value_on_missing_record"

    normalized_prediction = normalize_text(predicted_value)
    normalized_gold = [normalize_text(value) for value in gold_values]
    if normalized_prediction in normalized_gold:
        return "correct_value"
    if any(value and value in normalized_prediction for value in normalized_gold):
        return "over_extracted_span"
    if any(normalized_prediction and normalized_prediction in value for value in normalized_gold):
        return "under_extracted_span"
    return "wrong_or_paraphrased_value"


def source_is_correct(result):
    parse_result = result.get("parse", {})
    if not parse_result.get("valid"):
        return False
    predicted_source = normalize_text(parse_result["prediction"].get("source"))
    return any(
        predicted_source == normalize_text(item.get("source"))
        for item in parse_gold(result["gold_output"])
    )


def evidence_is_field_name(result):
    prediction = result.get("parse", {}).get("prediction") or {}
    evidence = normalize_text(prediction.get("evidence"))
    return bool(evidence) and evidence in PRODUCT_FIELD_NAMES


def load_results(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def analyze_condition(condition, path):
    results = load_results(path)
    metrics = evaluate_file(path)["overall"]
    error_counts = Counter()
    source_error_count = 0
    evidence_field_name_count = 0
    errors = []

    for result in results:
        category = classify_value_error(result)
        error_counts[category] += 1
        source_correct = source_is_correct(result)
        source_error_count += int(not source_correct)
        evidence_field_name = evidence_is_field_name(result)
        evidence_field_name_count += int(evidence_field_name)

        if category != "correct_value" or not source_correct or evidence_field_name:
            prediction = result.get("parse", {}).get("prediction") or {}
            errors.append(
                {
                    "record_id": result["record_id"],
                    "attribute": result["target_attribute"],
                    "category": category,
                    "predicted_value": prediction.get("value"),
                    "predicted_source": prediction.get("source"),
                    "gold": parse_gold(result["gold_output"]),
                    "source_correct": source_correct,
                    "evidence_is_field_name": evidence_field_name,
                    "parse_error": result.get("parse", {}).get("error"),
                }
            )

    return {
        "condition": condition,
        "prediction_path": str(path.relative_to(PROJECT_ROOT)),
        "metrics": metrics,
        "value_outcome_counts": dict(sorted(error_counts.items())),
        "source_error_count": source_error_count,
        "evidence_field_name_count": evidence_field_name_count,
        "errors": errors,
    }


def markdown_report(report):
    lines = [
        "# Validation Smoke-Test Error Analysis",
        "",
        "This report analyzes the original four smoke runs that motivated the final prompt revision. All records come from the fixed validation smoke set; no test outputs were used.",
        "",
        "## Outcome summary",
        "",
        "| Condition | Exact value | Invalid JSON | Over-extracted | Under-extracted | False missing | Unsupported on missing | Other wrong value | Source errors | Evidence-as-field errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for item in report["conditions"]:
        counts = item["value_outcome_counts"]
        lines.append(
            f"| {item['condition']} | {counts.get('correct_value', 0)} | "
            f"{counts.get('invalid_json', 0)} | "
            f"{counts.get('over_extracted_span', 0)} | "
            f"{counts.get('under_extracted_span', 0)} | "
            f"{counts.get('false_missing', 0)} | "
            f"{counts.get('unsupported_value_on_missing_record', 0)} | "
            f"{counts.get('wrong_or_paraphrased_value', 0)} | "
            f"{item['source_error_count']} | {item['evidence_field_name_count']} |"
        )

    lines.extend(
        [
            "",
            "## Prompt corrections justified by validation errors",
            "",
            "1. Require every field to be a JSON string and explicitly prohibit bare `None`; all three baseline parse failures used Python-style bare `None`.",
            "2. Require the shortest exact contiguous answer span and prohibit adjacent brand, color, size, category, and marketing text; over-extraction was recurrent, especially in semi-deep output.",
            "3. Tell semi-deep extraction that `evidence` is a quotation from product text while `source` is the product-field name; the old prompt allowed these concepts to collapse.",
            "4. Permit only case and whitespace normalization in the semi-deep final value; this prevents the intermediate schema from encouraging paraphrases or broadened answers.",
            "",
            "These are condition-independent output-discipline corrections. They do not add product answers or test-derived knowledge.",
            "",
            "## Error examples",
            "",
        ]
    )

    for item in report["conditions"]:
        lines.extend([f"### {item['condition']}", ""])
        shown = item["errors"][:8]
        if not shown:
            lines.extend(["No errors.", ""])
            continue
        for error in shown:
            gold_values = ", ".join(
                f"`{gold.get('value')}` @ `{gold.get('source')}`"
                for gold in error["gold"]
            )
            predicted = error["predicted_value"] or "unparsed"
            lines.append(
                f"- `{error['attribute']}` — {error['category']}: predicted "
                f"`{predicted}` @ `{error['predicted_source'] or 'unparsed'}`; "
                f"accepted: {gold_values}."
            )
        lines.append("")

    return "\n".join(lines)


def main():
    missing = [str(path) for path in PREDICTION_PATHS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing smoke prediction files: {missing}")

    report = {
        "scope": "validation-only smoke predictions generated before prompt revision",
        "test_outputs_used": False,
        "conditions": [
            analyze_condition(condition, path)
            for condition, path in PREDICTION_PATHS.items()
        ],
    }
    JSON_OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    MARKDOWN_OUTPUT.write_text(markdown_report(report), encoding="utf-8")
    print(f"Saved {JSON_OUTPUT}")
    print(f"Saved {MARKDOWN_OUTPUT}")


if __name__ == "__main__":
    main()
