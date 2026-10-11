"""Create fixed guide-covered IND and OOD files without inspecting test labels."""

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.prompts import load_guide, retrieve_guide_entry  # noqa: E402


GUIDE_PATH = PROJECT_ROOT / "knowledge" / "attribute_guide.json"
SELECTION_PATH = PROJECT_ROOT / "knowledge" / "final_attribute_selection.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "final_evaluation_manifest.json"
SUMMARY_PATH = PROJECT_ROOT / "results" / "final_evaluation_summary.md"

SPLITS = {
    "ind": {
        "source": PROJECT_ROOT / "data" / "processed" / "ave_test_ind.jsonl",
        "output": PROJECT_ROOT / "data" / "processed" / "ave_final_ind.jsonl",
        "selection_key": "ind_attributes",
    },
    "ood": {
        "source": PROJECT_ROOT / "data" / "processed" / "ave_test_ood.jsonl",
        "output": PROJECT_ROOT / "data" / "processed" / "ave_final_ood.jsonl",
        "selection_key": "ood_attributes",
    },
}


def normalize(value):
    return " ".join(str(value).strip().casefold().split())


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_attribute(record):
    """Read only the target from the model input; never parse record output."""
    payload = json.loads(record["input"])
    return normalize(payload["target attributes"])


def select_records(source_path, selected_attributes):
    selected = []
    source_counts = Counter()
    selected_counts = Counter()

    with source_path.open(encoding="utf-8") as file:
        for line in file:
            # The full row is decoded to preserve it, but the gold `output`
            # member is deliberately never read or used for selection.
            record = json.loads(line)
            attribute = target_attribute(record)
            source_counts[attribute] += 1
            if attribute in selected_attributes:
                selected.append(record)
                selected_counts[attribute] += 1

    return selected, source_counts, selected_counts


def write_jsonl_atomically(path, records):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def verify_output(path, expected_ids, selected_attributes):
    observed_ids = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            attribute = target_attribute(record)
            if attribute not in selected_attributes:
                raise RuntimeError(f"Unselected target {attribute!r} found in {path}")
            observed_ids.append(record["record_id"])

    if observed_ids != expected_ids:
        raise RuntimeError(f"Record IDs changed while writing {path}")
    if len(observed_ids) != len(set(observed_ids)):
        raise RuntimeError(f"Duplicate record IDs found in {path}")


def markdown_summary(manifest):
    lines = [
        "# Frozen Final Evaluation Sets",
        "",
        f"Generated: {manifest['generated_at_utc']}",
        "",
        "These files contain only test records whose target attribute resolves to a frozen guide entry. Selection used target names only; no IND or OOD gold output was inspected.",
        "",
        "| Split | Source records | Selected records | Selected attributes | Coverage | Output |",
        "|---|---:|---:|---:|---:|---|",
    ]

    for split, details in manifest["splits"].items():
        lines.append(
            f"| {split.upper()} | {details['source_record_count']} | "
            f"{details['selected_record_count']} | "
            f"{details['selected_attribute_count']} | "
            f"{details['coverage_rate'] * 100:.2f}% | `{details['output_path']}` |"
        )

    lines.extend(
        [
            "",
            "## Selection policy",
            "",
            f"- IND: {manifest['selection_policy']['ind']}",
            f"- OOD: {manifest['selection_policy']['ood']}",
            f"- Guide scope: {manifest['selection_policy']['guide_scope']}",
            "- Every condition must run on the same file within a split.",
            "- Overall micro metrics and macro-over-attribute metrics should both be reported because OOD attribute counts are imbalanced.",
            "",
            "Checksums and the complete ordered record-ID lists are stored in `data/processed/final_evaluation_manifest.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    guide = load_guide(GUIDE_PATH)
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    manifest_splits = {}

    for split, config in SPLITS.items():
        selected_attributes = {
            normalize(value) for value in selection[config["selection_key"]]
        }

        # Fail before writing if any target cannot be retrieved exactly.
        unresolved = [
            attribute
            for attribute in sorted(selected_attributes)
            if retrieve_guide_entry(attribute, guide) is None
        ]
        if unresolved:
            raise RuntimeError(f"{split}: guide entries missing for {unresolved}")

        records, source_counts, selected_counts = select_records(
            config["source"], selected_attributes
        )
        if set(selected_counts) != selected_attributes:
            absent = sorted(selected_attributes - set(selected_counts))
            raise RuntimeError(f"{split}: selected targets absent from source: {absent}")

        write_jsonl_atomically(config["output"], records)
        record_ids = [record["record_id"] for record in records]
        verify_output(config["output"], record_ids, selected_attributes)

        source_count = sum(source_counts.values())
        manifest_splits[split] = {
            "source_path": str(config["source"].relative_to(PROJECT_ROOT)),
            "source_sha256": file_sha256(config["source"]),
            "source_record_count": source_count,
            "output_path": str(config["output"].relative_to(PROJECT_ROOT)),
            "output_sha256": file_sha256(config["output"]),
            "selected_record_count": len(records),
            "selected_attribute_count": len(selected_attributes),
            "coverage_rate": round(len(records) / source_count, 6),
            "attribute_counts": dict(sorted(selected_counts.items())),
            "record_ids": record_ids,
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_method": (
            "Retain records from each fixed test subset exactly when the normalized "
            "target attribute appears in the corresponding frozen selection list."
        ),
        "test_answers_inspected_for_selection": False,
        "guide_path": str(GUIDE_PATH.relative_to(PROJECT_ROOT)),
        "guide_sha256": file_sha256(GUIDE_PATH),
        "selection_path": str(SELECTION_PATH.relative_to(PROJECT_ROOT)),
        "selection_sha256": file_sha256(SELECTION_PATH),
        "selection_policy": selection["selection_policy"],
        "splits": manifest_splits,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    SUMMARY_PATH.write_text(markdown_summary(manifest), encoding="utf-8")

    for split, details in manifest_splits.items():
        print(
            f"{split.upper()}: {details['selected_record_count']}/"
            f"{details['source_record_count']} records -> {details['output_path']}"
        )
    print(f"Saved {MANIFEST_PATH}")
    print(f"Saved {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
