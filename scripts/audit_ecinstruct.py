"""Stream ECInstruct AVE records and write a reproducible data audit."""

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset


DATASET_NAME = "NingLab/ECInstruct"
# Pinning the Hub commit prevents a later upstream update from silently changing
# the audit or the records available for sampling.
DATASET_REVISION = "dcaccf511df38f9524cedd3567c2fe2559f794c3"
HF_SPLIT = "train"
TASK = "Attribute_Value_Extraction"
IND_SETTING = "IND_Diverse_Instruction"
OOD_SETTING = "OOD_Diverse_Instruction"
TARGET_SETTINGS = {IND_SETTING, OOD_SETTING}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JSON_OUTPUT = PROJECT_ROOT / "results" / "data_audit.json"
MARKDOWN_OUTPUT = PROJECT_ROOT / "results" / "data_audit.md"

# ECInstruct encodes missing values as the string "None". We also recognize JSON
# null and an empty string so the audit does not depend on one serialization.
GROUP_NAMES = ("train", "validation", "test_ind", "test_ood")
MISSING_STRINGS = {"", "none", "null"}


def inspection_group(row):
    """Return the project split name for a main ECInstruct AVE row."""
    setting = row.get("setting")
    split = str(row.get("split", "")).strip().lower()

    # IND supplies training, validation, and in-domain test data. OOD contributes
    # only the held-out OOD test group used by this project.
    if setting == IND_SETTING:
        if split == "train":
            return "train"
        if split in {"validation", "valid", "val"}:
            return "validation"
        if split in {"test", "test_ind", "ind"}:
            return "test_ind"

    if setting == OOD_SETTING and split in {"test", "test_ood", "ood"}:
        return "test_ood"

    return None


def parse_json_field(value, expected_type):
    """Parse a JSON-encoded field, while also accepting an already-parsed value."""
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, expected_type):
        raise TypeError(
            f"Expected {expected_type.__name__}, got {type(parsed).__name__}"
        )
    return parsed


def normalize_attributes(value):
    """Return normalized target attribute names from the input payload."""
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        return []

    # Casefolding lets differently capitalized labels count as one attribute.
    return [
        str(attribute).strip().casefold()
        for attribute in values
        if str(attribute).strip()
    ]


def is_missing_value(value):
    if value is None:
        return True
    return isinstance(value, str) and value.strip().casefold() in MISSING_STRINGS


def new_group_stats():
    return {
        "record_count": 0,
        "input_characters": 0,
        "input_whitespace_tokens": 0,
        "target_attribute_counts": Counter(),
        "records_with_missing_value": 0,
        "answer_value_count": 0,
        "missing_answer_value_count": 0,
        "input_parse_errors": 0,
        "output_parse_errors": 0,
        "missing_target_attribute_count": 0,
    }


def rounded_rate(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def summarize_group(stats):
    """Convert running counters into JSON-serializable audit metrics."""
    record_count = stats["record_count"]
    answer_count = stats["answer_value_count"]
    attribute_counts = stats["target_attribute_counts"]

    return {
        "record_count": record_count,
        "unique_target_attributes": len(attribute_counts),
        "average_input_characters": (
            round(stats["input_characters"] / record_count, 2)
            if record_count
            else None
        ),
        "average_input_whitespace_tokens": (
            round(stats["input_whitespace_tokens"] / record_count, 2)
            if record_count
            else None
        ),
        "records_with_missing_value": stats["records_with_missing_value"],
        "missing_value_record_rate": rounded_rate(
            stats["records_with_missing_value"], record_count
        ),
        "answer_value_count": answer_count,
        "missing_answer_value_count": stats["missing_answer_value_count"],
        "missing_answer_value_rate": rounded_rate(
            stats["missing_answer_value_count"], answer_count
        ),
        "input_parse_errors": stats["input_parse_errors"],
        "output_parse_errors": stats["output_parse_errors"],
        "missing_target_attribute_count": stats["missing_target_attribute_count"],
        "top_20_target_attributes": [
            {"attribute": attribute, "count": count}
            for attribute, count in attribute_counts.most_common(20)
        ],
    }


def percentage(value):
    return "N/A" if value is None else f"{value * 100:.2f}%"


def markdown_report(audit):
    overall = audit["overall"]
    lines = [
        "# ECInstruct AVE Data Audit",
        "",
        f"Generated: {audit['generated_at_utc']}",
        "",
        "## Scope",
        "",
        f"- Dataset: `{audit['dataset']}`",
        f"- Dataset revision: `{audit['dataset_revision']}`",
        f"- Task: `{audit['filters']['task']}`",
        "- Settings: `IND_Diverse_Instruction`, `OOD_Diverse_Instruction`",
        "- Hugging Face exposes the corpus under one outer `train` split; the "
        "official experimental groups are encoded by each row's `setting` and "
        "`split` fields.",
        "",
        "## Observed split mapping",
        "",
        "| Project group | Dataset setting | Dataset split |",
        "|---|---|---|",
        "| train | `IND_Diverse_Instruction` | `train` |",
        "| validation | `IND_Diverse_Instruction` | `val` |",
        "| test_ind | `IND_Diverse_Instruction` | `test` |",
        "| test_ood | `OOD_Diverse_Instruction` | `test` |",
        "",
        "## Group summary",
        "",
        "| Group | Records | Unique attributes | Missing records | Missing rate | "
        "Avg. input characters | Avg. whitespace tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for group in GROUP_NAMES:
        summary = audit["groups"][group]
        lines.append(
            f"| {group} | {summary['record_count']:,} | "
            f"{summary['unique_target_attributes']:,} | "
            f"{summary['records_with_missing_value']:,} | "
            f"{percentage(summary['missing_value_record_rate'])} | "
            f"{summary['average_input_characters']:,.2f} | "
            f"{summary['average_input_whitespace_tokens']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## Overall",
            "",
            f"- Records: {overall['record_count']:,}",
            f"- Unique target attributes: "
            f"{overall['unique_target_attributes']:,}",
            f"- Records with missing values: "
            f"{overall['records_with_missing_value']:,} "
            f"({percentage(overall['missing_value_record_rate'])})",
            f"- Missing answer values: "
            f"{overall['missing_answer_value_count']:,} of "
            f"{overall['answer_value_count']:,} "
            f"({percentage(overall['missing_answer_value_rate'])})",
            f"- Average serialized input length: "
            f"{overall['average_input_characters']:,.2f} characters",
            f"- Average approximate input length: "
            f"{overall['average_input_whitespace_tokens']:,.2f} whitespace tokens",
            "",
            "## Most frequent target attributes",
            "",
            "| Rank | Attribute | Records |",
            "|---:|---|---:|",
        ]
    )

    for rank, item in enumerate(overall["top_20_target_attributes"], start=1):
        lines.append(f"| {rank} | {item['attribute']} | {item['count']:,} |")

    lines.extend(
        [
            "",
            "## Data-quality checks",
            "",
            f"- Input JSON parse errors: {overall['input_parse_errors']:,}",
            f"- Output JSON parse errors: {overall['output_parse_errors']:,}",
            f"- Records without a usable target attribute: "
            f"{overall['missing_target_attribute_count']:,}",
            f"- Rows excluded to avoid duplicated/non-evaluation groups: "
            f"{audit['excluded_group_count']:,}",
            "",
            "A record is counted as missing when all of its output values are "
            "`null`, an empty string, or the case-insensitive string `None`. "
            "Whitespace-token length is an approximation, not a model-specific "
            "tokenizer count.",
            "",
        ]
    )

    return "\n".join(lines)


def main():
    dataset = load_dataset(
        DATASET_NAME,
        revision=DATASET_REVISION,
        split=HF_SPLIT,
        streaming=True,
    )
    group_stats = {group: new_group_stats() for group in GROUP_NAMES}
    excluded_pairs = Counter()

    # Streaming keeps disk usage small. Only counters and attribute frequencies
    # remain in memory while all matching AVE rows are inspected.
    for row in dataset:
        if row.get("task") != TASK or row.get("setting") not in TARGET_SETTINGS:
            continue

        group = inspection_group(row)
        if group is None:
            excluded_pairs[(row.get("setting"), row.get("split"))] += 1
            continue

        stats = group_stats[group]
        stats["record_count"] += 1

        # Character length and whitespace-token length are inexpensive, model-
        # independent proxies for input size. They are not Qwen token counts.
        input_text = row.get("input", "")
        input_text = input_text if isinstance(input_text, str) else json.dumps(input_text)
        stats["input_characters"] += len(input_text)
        stats["input_whitespace_tokens"] += len(re.findall(r"\S+", input_text))

        try:
            input_payload = parse_json_field(row.get("input"), dict)
            attributes = normalize_attributes(input_payload.get("target attributes"))
            if attributes:
                stats["target_attribute_counts"].update(attributes)
            else:
                stats["missing_target_attribute_count"] += 1
        except (json.JSONDecodeError, TypeError, ValueError):
            stats["input_parse_errors"] += 1

        try:
            output_payload = parse_json_field(row.get("output"), list)
            output_values = [
                item.get("value")
                for item in output_payload
                if isinstance(item, dict)
            ]
            stats["answer_value_count"] += len(output_values)
            missing_values = sum(is_missing_value(value) for value in output_values)
            stats["missing_answer_value_count"] += missing_values
            # A record is missing only when every accepted gold extraction says
            # no value. One missing alternative must not override a real value.
            if output_values and missing_values == len(output_values):
                stats["records_with_missing_value"] += 1
        except (json.JSONDecodeError, TypeError, ValueError):
            stats["output_parse_errors"] += 1

    # Combine group-level counters after the pass so the same definitions are
    # used for both per-group and overall results.
    overall_stats = new_group_stats()
    for stats in group_stats.values():
        for numeric_field in (
            "record_count",
            "input_characters",
            "input_whitespace_tokens",
            "records_with_missing_value",
            "answer_value_count",
            "missing_answer_value_count",
            "input_parse_errors",
            "output_parse_errors",
            "missing_target_attribute_count",
        ):
            overall_stats[numeric_field] += stats[numeric_field]
        overall_stats["target_attribute_counts"].update(
            stats["target_attribute_counts"]
        )

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "huggingface_split": HF_SPLIT,
        "filters": {
            "task": TASK,
            "settings": sorted(TARGET_SETTINGS),
        },
        "grouping": {
            "train": {"setting": IND_SETTING, "split": "train"},
            "validation": {"setting": IND_SETTING, "split": "val"},
            "test_ind": {"setting": IND_SETTING, "split": "test"},
            "test_ood": {"setting": OOD_SETTING, "split": "test"},
        },
        "overall": summarize_group(overall_stats),
        "groups": {
            group: summarize_group(group_stats[group]) for group in GROUP_NAMES
        },
        "excluded_group_count": sum(excluded_pairs.values()),
        "excluded_setting_split_pairs": [
            {"setting": setting, "split": split, "count": count}
            for (setting, split), count in sorted(excluded_pairs.items())
        ],
    }

    JSON_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    MARKDOWN_OUTPUT.write_text(markdown_report(audit), encoding="utf-8")

    print(f"Audited {audit['overall']['record_count']:,} AVE records")
    print(
        "Group counts:",
        {
            group: summary["record_count"]
            for group, summary in audit["groups"].items()
        },
    )
    print(f"Saved JSON audit to {JSON_OUTPUT}")
    print(f"Saved Markdown audit to {MARKDOWN_OUTPUT}")


if __name__ == "__main__":
    main()
