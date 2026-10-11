"""Evaluate saved ECInstruct AVE model predictions."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


MISSING_VALUES = {"", "none", "null"}
RATE_METRICS = (
    "valid_json_rate",
    "normalized_exact_match",
    "token_f1",
    "source_accuracy",
    "joint_value_source_accuracy",
    "missing_value_detection_accuracy",
)


def normalize_text(value):
    """Apply the documented case-and-whitespace exact-match normalization."""
    if value is None:
        return "none"
    return " ".join(str(value).strip().casefold().split())


def is_missing(value):
    return normalize_text(value) in MISSING_VALUES


def tokens(value):
    """Use a lightweight, model-independent tokenization for token F1."""
    return re.findall(r"[\w]+", normalize_text(value), flags=re.UNICODE)


def token_f1(prediction, gold):
    prediction_tokens = tokens(prediction)
    gold_tokens = tokens(gold)
    if not prediction_tokens and not gold_tokens:
        return 1.0
    if not prediction_tokens or not gold_tokens:
        return 0.0

    prediction_counts = defaultdict(int)
    gold_counts = defaultdict(int)
    for token in prediction_tokens:
        prediction_counts[token] += 1
    for token in gold_tokens:
        gold_counts[token] += 1

    # Count repeated tokens no more often than they appear in both strings.
    overlap = sum(
        min(count, gold_counts[token])
        for token, count in prediction_counts.items()
    )
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def parse_gold(value):
    """Decode ECInstruct's list of accepted value/source extractions."""
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Gold output must be a non-empty JSON list")
    items = [item for item in parsed if isinstance(item, dict)]
    if not items:
        raise ValueError("Gold output does not contain extraction objects")
    return items


def score_record(result):
    gold_items = parse_gold(result["gold_output"])
    parse_result = result.get("parse", {})
    valid = bool(parse_result.get("valid"))
    prediction = parse_result.get("prediction") if valid else None

    gold_values = [item.get("value") for item in gold_items]
    gold_sources = [item.get("source") for item in gold_items]
    gold_missing = all(is_missing(value) for value in gold_values)

    if prediction is None:
        predicted_value = ""
        predicted_source = ""
    else:
        predicted_value = prediction.get("value", "")
        predicted_source = prediction.get("source", "")

    normalized_prediction = normalize_text(predicted_value)
    # A prediction receives credit if it matches any accepted gold extraction;
    # ECInstruct often provides the same value from several product fields.
    value_exact = any(
        normalized_prediction == normalize_text(gold_value)
        for gold_value in gold_values
    )
    source_exact = any(
        normalize_text(predicted_source) == normalize_text(gold_source)
        for gold_source in gold_sources
    )
    joint_exact = any(
        normalized_prediction == normalize_text(item.get("value"))
        and normalize_text(predicted_source) == normalize_text(item.get("source"))
        for item in gold_items
    )
    best_token_f1 = max(
        token_f1(predicted_value, gold_value) for gold_value in gold_values
    )
    # Invalid JSON must not earn accidental credit on missing-value examples.
    missing_detection = valid and (is_missing(predicted_value) == gold_missing)

    return {
        "record_id": result["record_id"],
        "attribute": result["target_attribute"],
        "valid_json": valid,
        "value_exact_match": value_exact,
        "source_exact_match": source_exact,
        "joint_value_source_match": joint_exact,
        "token_f1": best_token_f1,
        "missing_value_detection": missing_detection,
    }


def aggregate(scored_records):
    """Average record-level metrics with invalid outputs counted as failures."""
    count = len(scored_records)
    if count == 0:
        return {
            "count": 0,
            "valid_json_rate": None,
            "normalized_exact_match": None,
            "token_f1": None,
            "source_accuracy": None,
            "joint_value_source_accuracy": None,
            "missing_value_detection_accuracy": None,
        }

    return {
        "count": count,
        "valid_json_rate": round(
            sum(item["valid_json"] for item in scored_records) / count, 6
        ),
        "normalized_exact_match": round(
            sum(item["value_exact_match"] for item in scored_records) / count, 6
        ),
        "token_f1": round(
            sum(item["token_f1"] for item in scored_records) / count, 6
        ),
        "source_accuracy": round(
            sum(item["source_exact_match"] for item in scored_records) / count, 6
        ),
        "joint_value_source_accuracy": round(
            sum(item["joint_value_source_match"] for item in scored_records) / count,
            6,
        ),
        "missing_value_detection_accuracy": round(
            sum(item["missing_value_detection"] for item in scored_records) / count,
            6,
        ),
    }


def macro_average(attribute_reports):
    """Give each target attribute equal weight regardless of record count."""
    if not attribute_reports:
        return {"attribute_count": 0, **{metric: None for metric in RATE_METRICS}}
    return {
        "attribute_count": len(attribute_reports),
        **{
            metric: round(
                sum(report[metric] for report in attribute_reports.values())
                / len(attribute_reports),
                6,
            )
            for metric in RATE_METRICS
        },
    }


def evaluate_file(prediction_path):
    with prediction_path.open(encoding="utf-8") as file:
        results = [json.loads(line) for line in file if line.strip()]

    scored_records = [score_record(result) for result in results]
    # Per-attribute results reveal whether an overall change is driven by only
    # one of the five guide entries.
    by_attribute_records = defaultdict(list)
    for record in scored_records:
        by_attribute_records[record["attribute"]].append(record)

    by_attribute = {
        attribute: aggregate(records)
        for attribute, records in sorted(by_attribute_records.items())
    }
    return {
        "prediction_file": str(prediction_path),
        "condition": results[0]["condition"] if results else None,
        "model": results[0]["model"] if results else None,
        "overall": aggregate(scored_records),
        "macro_over_attributes": macro_average(by_attribute),
        "by_attribute": by_attribute,
        "records": scored_records,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    report = evaluate_file(args.predictions)
    output_path = args.output or args.predictions.with_name(
        f"{args.predictions.stem}_metrics.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["overall"], indent=2))
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
