"""Validate the final attribute guide without consulting test-set answers."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GUIDE_PATH = PROJECT_ROOT / "knowledge" / "attribute_guide.json"
SELECTION_PATH = PROJECT_ROOT / "knowledge" / "final_attribute_selection.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "ave_train.jsonl"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "ave_validation.jsonl"
IND_PATH = PROJECT_ROOT / "data" / "processed" / "ave_test_ind.jsonl"
OOD_PATH = PROJECT_ROOT / "data" / "processed" / "ave_test_ood.jsonl"
JSON_REPORT_PATH = PROJECT_ROOT / "results" / "attribute_guide_validation.json"
MARKDOWN_REPORT_PATH = PROJECT_ROOT / "results" / "attribute_guide_validation.md"

REQUIRED_FIELDS = (
    "canonical_name",
    "definition",
    "aliases",
    "value_type",
    "common_units",
    "applicable_categories",
    "evidence_sources",
    "normalization_rules",
    "commonly_confused_with",
)
MISSING_VALUES = {"", "none", "null"}


def normalize(value):
    return " ".join(str(value).strip().casefold().split())


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_attribute(record):
    payload = json.loads(record["input"])
    return normalize(payload["target attributes"])


def validate_schema(guide):
    """Check entry shape and build an unambiguous canonical/alias index."""
    errors = []
    name_to_key = {}

    for key, entry in guide.items():
        missing = [field for field in REQUIRED_FIELDS if field not in entry]
        if missing:
            errors.append(f"{key}: missing fields {missing}")
            continue

        if normalize(key).replace(" ", "_") != key:
            errors.append(f"{key}: guide key must be normalized snake_case")
        if normalize(entry["canonical_name"]).replace(" ", "_") != key:
            errors.append(f"{key}: canonical_name does not match guide key")

        scalar_fields = ("canonical_name", "definition", "value_type")
        for field in scalar_fields:
            if not isinstance(entry[field], str) or not entry[field].strip():
                errors.append(f"{key}: {field} must be a non-empty string")

        list_fields = (
            "aliases",
            "common_units",
            "applicable_categories",
            "evidence_sources",
            "normalization_rules",
            "commonly_confused_with",
        )
        for field in list_fields:
            if not isinstance(entry[field], list) or not all(
                isinstance(item, str) and item.strip() for item in entry[field]
            ):
                errors.append(f"{key}: {field} must be a list of non-empty strings")

        if len(entry["normalization_rules"]) < 3:
            errors.append(f"{key}: at least three normalization rules are required")
        if "product title" not in entry["evidence_sources"]:
            errors.append(f"{key}: product title is missing from evidence_sources")

        names = [key, entry["canonical_name"], *entry["aliases"]]
        for name in names:
            normalized_name = normalize(name).replace("_", " ")
            previous = name_to_key.get(normalized_name)
            if previous is not None and previous != key:
                errors.append(
                    f"Alias collision: {normalized_name!r} maps to {previous} and {key}"
                )
            name_to_key[normalized_name] = key

    return errors, name_to_key


def calibration_stats(paths, selected_attributes):
    """Inspect labels only in the training and validation subsets."""
    stats = {
        attribute: {
            "records": 0,
            "missing_records": 0,
            "values": Counter(),
            "sources": Counter(),
        }
        for attribute in selected_attributes
    }

    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                attribute = target_attribute(record)
                if attribute not in stats:
                    continue

                output = json.loads(record["output"])
                values = [item.get("value") for item in output if isinstance(item, dict)]
                sources = [item.get("source") for item in output if isinstance(item, dict)]
                item = stats[attribute]
                item["records"] += 1
                if values and all(normalize(value) in MISSING_VALUES for value in values):
                    item["missing_records"] += 1
                item["values"].update(
                    str(value) for value in values if normalize(value) not in MISSING_VALUES
                )
                item["sources"].update(
                    str(source)
                    for source in sources
                    if normalize(source) not in MISSING_VALUES
                )

    return stats


def test_target_counts(path):
    """Count only target names from a test file; never access its output field."""
    counts = Counter()
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            counts[target_attribute(record)] += 1
    return counts


def percentage(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def markdown_report(report):
    lines = [
        "# Attribute Guide Validation",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        "## Leakage boundary",
        "",
        "- Guide semantics were checked against labels from the fixed training and validation subsets only.",
        "- Test files were used only to count target attribute names and guide coverage.",
        "- No IND or OOD test output was accessed by this validator.",
        "- OOD-only entries therefore receive schema/retrieval validation but no empirical label calibration before evaluation.",
        "",
        "## Summary",
        "",
        f"- Guide entries: {report['guide_entry_count']}",
        f"- Schema errors: {len(report['schema_errors'])}",
        f"- Selected IND attributes: {len(report['selection']['ind_attributes'])}",
        f"- Selected OOD attributes: {len(report['selection']['ood_attributes'])}",
        f"- Fixed IND records covered: {report['test_coverage']['ind']['covered_records']} of {report['test_coverage']['ind']['total_records']} ({report['test_coverage']['ind']['coverage_rate'] * 100:.2f}%)",
        f"- Fixed OOD records covered: {report['test_coverage']['ood']['covered_records']} of {report['test_coverage']['ood']['total_records']} ({report['test_coverage']['ood']['coverage_rate'] * 100:.2f}%)",
        "",
        "## Selected entries",
        "",
        "| Attribute | Role | Train/validation records | Non-missing example values | Observed sources | Validation status |",
        "|---|---|---:|---|---|---|",
    ]

    for item in report["entries"]:
        values = ", ".join(f"`{value}`" for value in item["top_non_missing_values"])
        sources = ", ".join(f"`{source}`" for source in item["observed_sources"])
        lines.append(
            f"| {item['attribute']} | {item['role']} | {item['calibration_records']} | "
            f"{values or 'None observed'} | {sources or 'None observed'} | "
            f"{item['validation_status']} |"
        )

    lines.extend(
        [
            "",
            "The absence of train/validation examples for an OOD entry is expected and is not filled using test labels. Those entries remain a true zero-shot knowledge-infusion test.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    guide = json.loads(GUIDE_PATH.read_text(encoding="utf-8"))
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    schema_errors, name_to_key = validate_schema(guide)
    if schema_errors:
        raise RuntimeError("Guide validation failed:\n- " + "\n- ".join(schema_errors))

    ind_attributes = [normalize(value) for value in selection["ind_attributes"]]
    ood_attributes = [normalize(value) for value in selection["ood_attributes"]]
    selected_attributes = ind_attributes + ood_attributes

    unresolved = [value for value in selected_attributes if value not in name_to_key]
    if unresolved:
        raise RuntimeError(f"Selected attributes missing from guide: {unresolved}")

    calibration = calibration_stats(
        (TRAIN_PATH, VALIDATION_PATH),
        selected_attributes,
    )
    ind_counts = test_target_counts(IND_PATH)
    ood_counts = test_target_counts(OOD_PATH)

    entries = []
    for attribute in selected_attributes:
        stats = calibration[attribute]
        role = "IND" if attribute in ind_attributes else "OOD"
        guide_key = name_to_key[attribute]
        unexpected_sources = sorted(
            source
            for source in stats["sources"]
            if source not in guide[guide_key]["evidence_sources"]
        )
        if unexpected_sources:
            raise RuntimeError(
                f"{attribute}: observed sources absent from guide: {unexpected_sources}"
            )

        entries.append(
            {
                "attribute": attribute,
                "guide_key": guide_key,
                "role": role,
                "calibration_records": stats["records"],
                "calibration_missing_records": stats["missing_records"],
                "top_non_missing_values": [
                    value for value, _ in stats["values"].most_common(5)
                ],
                "observed_sources": sorted(stats["sources"]),
                "validation_status": (
                    "schema + train/validation labels"
                    if stats["records"]
                    else "schema/retrieval only (OOD-only)"
                ),
            }
        )

    ind_covered = sum(ind_counts[attribute] for attribute in ind_attributes)
    ood_covered = sum(ood_counts[attribute] for attribute in ood_attributes)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "guide_path": str(GUIDE_PATH.relative_to(PROJECT_ROOT)),
        "guide_sha256": file_sha256(GUIDE_PATH),
        "selection_path": str(SELECTION_PATH.relative_to(PROJECT_ROOT)),
        "selection_sha256": file_sha256(SELECTION_PATH),
        "guide_entry_count": len(guide),
        "schema_errors": schema_errors,
        "selection": selection,
        "calibration_sources": [
            str(TRAIN_PATH.relative_to(PROJECT_ROOT)),
            str(VALIDATION_PATH.relative_to(PROJECT_ROOT)),
        ],
        "test_answer_accessed": False,
        "test_coverage": {
            "ind": {
                "total_records": sum(ind_counts.values()),
                "covered_records": ind_covered,
                "coverage_rate": percentage(ind_covered, sum(ind_counts.values())),
            },
            "ood": {
                "total_records": sum(ood_counts.values()),
                "covered_records": ood_covered,
                "coverage_rate": percentage(ood_covered, sum(ood_counts.values())),
            },
        },
        "entries": entries,
    }

    JSON_REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    MARKDOWN_REPORT_PATH.write_text(markdown_report(report), encoding="utf-8")
    print(f"Validated {len(guide)} guide entries with no schema errors")
    print(f"IND coverage: {ind_covered}/{sum(ind_counts.values())}")
    print(f"OOD coverage: {ood_covered}/{sum(ood_counts.values())}")
    print(f"Saved {JSON_REPORT_PATH}")
    print(f"Saved {MARKDOWN_REPORT_PATH}")


if __name__ == "__main__":
    main()
