"""Create deterministic ECInstruct AVE experiment subsets."""

import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from datasets import load_dataset

from audit_ecinstruct import (
    DATASET_NAME,
    DATASET_REVISION,
    HF_SPLIT,
    IND_SETTING,
    OOD_SETTING,
    TARGET_SETTINGS,
    TASK,
    inspection_group,
    is_missing_value,
    normalize_attributes,
    parse_json_field,
)


RANDOM_SEED = 42
# These sizes come from the project plan and deliberately leave the remainder of
# each official split unused for the first experiment.
TARGET_SIZES = {
    "train": 1_000,
    "validation": 200,
    "test_ind": 500,
    "test_ood": 500,
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = OUTPUT_DIRECTORY / "subset_manifest.json"
SUMMARY_PATH = PROJECT_ROOT / "results" / "subset_summary.md"

OUTPUT_PATHS = {
    group: OUTPUT_DIRECTORY / f"ave_{group}.jsonl" for group in TARGET_SIZES
}


def canonical_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def stable_record_id(source_row_index, row):
    """Create an ID tied to both the pinned source row and its contents."""
    identifying_fields = {
        key: row.get(key)
        for key in (
            "task",
            "setting",
            "split",
            "instruction",
            "input",
            "output",
        )
    }
    # Including the source index makes identical-looking rows distinguishable;
    # including their contents makes accidental source changes detectable.
    payload = (
        f"{DATASET_REVISION}:{source_row_index}:"
        f"{canonical_json(identifying_fields)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def input_fingerprint(row):
    """Hash the model input so cross-split duplicates can be detected."""
    input_value = row.get("input")
    try:
        input_value = json.loads(input_value) if isinstance(input_value, str) else input_value
    except json.JSONDecodeError:
        pass
    return hashlib.sha256(canonical_json(input_value).encode("utf-8")).hexdigest()


def selection_rank(group, record_id):
    """Return a deterministic pseudo-random rank controlled by RANDOM_SEED."""
    # Hash ranking is independent of Python's process-specific hash behavior and
    # therefore produces the same subset on every machine.
    payload = f"{RANDOM_SEED}:{group}:{record_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_records(records):
    attributes = set()
    missing_records = 0

    for record in records:
        input_payload = parse_json_field(record["input"], dict)
        attributes.update(
            normalize_attributes(input_payload.get("target attributes"))
        )

        output_payload = parse_json_field(record["output"], list)
        output_values = [
            item.get("value")
            for item in output_payload
            if isinstance(item, dict)
        ]
        if output_values and all(is_missing_value(value) for value in output_values):
            missing_records += 1

    return {
        "unique_target_attributes": len(attributes),
        "records_with_missing_value": missing_records,
        "missing_value_record_rate": round(missing_records / len(records), 6),
    }


def write_jsonl(path, records):
    """Write atomically so an interrupted run cannot leave a partial dataset."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def verify_written_subset(path, group, expected_count):
    count = 0
    seen_ids = set()

    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            count += 1
            record_id = record["record_id"]
            if record_id in seen_ids:
                raise RuntimeError(f"Duplicate record ID in {path}: {record_id}")
            seen_ids.add(record_id)

            if record.get("task") != TASK or inspection_group(record) != group:
                raise RuntimeError(f"Incorrectly grouped record in {path}: {record_id}")

    if count != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} records in {path}, found {count}"
        )


def markdown_summary(manifest):
    lines = [
        "# Reproducible ECInstruct AVE Subsets",
        "",
        f"Generated: {manifest['generated_at_utc']}",
        "",
        f"- Dataset: `{manifest['dataset']}`",
        f"- Dataset revision: `{manifest['dataset_revision']}`",
        f"- Selection seed: `{manifest['random_seed']}`",
        f"- Selection method: {manifest['selection_method']}",
        "",
        "## Files",
        "",
        "| Group | Available | Selected | Unique attributes | Missing rate | File |",
        "|---|---:|---:|---:|---:|---|",
    ]

    for group, details in manifest["subsets"].items():
        lines.append(
            f"| {group} | {details['available_count']:,} | "
            f"{details['selected_count']:,} | "
            f"{details['unique_target_attributes']:,} | "
            f"{details['missing_value_record_rate'] * 100:.2f}% | "
            f"`{details['path']}` |"
        )

    lines.extend(
        [
            "",
            "## Leakage checks",
            "",
            f"- Duplicate selected record IDs: "
            f"{manifest['checks']['duplicate_record_id_count']}",
            f"- Cross-group identical inputs: "
            f"{manifest['checks']['cross_group_input_overlap_count']}",
            "- Training must use only `ave_train.jsonl` (and validation for "
            "model selection). The IND and OOD test files are evaluation-only.",
            "",
            "All selected record IDs and file SHA-256 checksums are stored in "
            "`data/processed/subset_manifest.json`.",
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

    candidates = {group: [] for group in TARGET_SIZES}

    # Retain only the four official AVE groups. Other tasks and analysis settings
    # are never eligible for the experiment subsets.
    for source_row_index, row in enumerate(dataset):
        if row.get("task") != TASK or row.get("setting") not in TARGET_SETTINGS:
            continue

        group = inspection_group(row)
        if group is None:
            continue

        record_id = stable_record_id(source_row_index, row)
        candidates[group].append(
            {
                "record_id": record_id,
                "source_row_index": source_row_index,
                "input_fingerprint": input_fingerprint(row),
                "row": row,
            }
        )

    selected = {}
    for group, target_size in TARGET_SIZES.items():
        if len(candidates[group]) < target_size:
            raise RuntimeError(
                f"Requested {target_size} {group} records, but only "
                f"{len(candidates[group])} are available"
            )

        # Selecting the smallest seeded hashes is equivalent to a reproducible
        # random sample without relying on input iteration order.
        ranked = sorted(
            candidates[group],
            key=lambda item: selection_rank(group, item["record_id"]),
        )
        selected[group] = sorted(
            ranked[:target_size],
            key=lambda item: item["record_id"],
        )

    all_record_ids = [
        item["record_id"]
        for group_items in selected.values()
        for item in group_items
    ]
    duplicate_record_id_count = len(all_record_ids) - len(set(all_record_ids))
    if duplicate_record_id_count:
        raise RuntimeError("Selected subsets contain duplicate record IDs")

    # Record IDs include split metadata, so use input-only fingerprints for the
    # stronger leakage check across train, validation, IND test, and OOD test.
    input_fingerprints = {
        group: {item["input_fingerprint"] for item in group_items}
        for group, group_items in selected.items()
    }
    overlaps = {}
    for first_group, second_group in combinations(TARGET_SIZES, 2):
        overlap_count = len(
            input_fingerprints[first_group] & input_fingerprints[second_group]
        )
        overlaps[f"{first_group}__{second_group}"] = overlap_count

    cross_group_input_overlap_count = sum(overlaps.values())
    if cross_group_input_overlap_count:
        raise RuntimeError(
            "Identical model inputs were found across selected split groups: "
            f"{overlaps}"
        )

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    subset_manifest = {}
    # Add provenance fields to each saved row while preserving the source fields.
    for group, selected_items in selected.items():
        output_records = [
            {
                "record_id": item["record_id"],
                "source_row_index": item["source_row_index"],
                **item["row"],
            }
            for item in selected_items
        ]
        output_path = OUTPUT_PATHS[group]
        write_jsonl(output_path, output_records)
        verify_written_subset(output_path, group, TARGET_SIZES[group])

        statistics = summarize_records(output_records)
        subset_manifest[group] = {
            "path": str(output_path.relative_to(PROJECT_ROOT)),
            "available_count": len(candidates[group]),
            "selected_count": len(output_records),
            **statistics,
            "sha256": file_sha256(output_path),
            "record_ids": [record["record_id"] for record in output_records],
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "huggingface_split": HF_SPLIT,
        "filters": {
            "task": TASK,
            "settings": sorted(TARGET_SETTINGS),
        },
        "random_seed": RANDOM_SEED,
        "selection_method": (
            "Select the lowest SHA-256 ranks of "
            "seed + project group + stable record ID"
        ),
        "grouping": {
            "train": {"setting": IND_SETTING, "split": "train"},
            "validation": {"setting": IND_SETTING, "split": "val"},
            "test_ind": {"setting": IND_SETTING, "split": "test"},
            "test_ood": {"setting": OOD_SETTING, "split": "test"},
        },
        "subsets": subset_manifest,
        "checks": {
            "duplicate_record_id_count": duplicate_record_id_count,
            "cross_group_input_overlap_count": cross_group_input_overlap_count,
            "cross_group_input_overlaps": overlaps,
        },
    }

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    SUMMARY_PATH.write_text(markdown_summary(manifest), encoding="utf-8")

    print(
        "Saved subsets:",
        {
            group: details["selected_count"]
            for group, details in subset_manifest.items()
        },
    )
    print(f"Saved manifest to {MANIFEST_PATH}")
    print(f"Saved summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
