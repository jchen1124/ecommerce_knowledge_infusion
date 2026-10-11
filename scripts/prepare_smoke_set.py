"""Create a balanced, deterministic validation set for the preliminary study."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


SELECTION_SEED = 42
SAMPLES_PER_ATTRIBUTE = 5
# Restrict the preliminary comparison to attributes covered by the initial guide.
TARGET_ATTRIBUTES = ("type", "style", "silhouette", "material", "pattern")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "processed" / "ave_validation.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ave_smoke_validation.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "smoke_manifest.json"
SUMMARY_PATH = PROJECT_ROOT / "results" / "smoke_set_summary.md"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_attribute(record):
    """Read and normalize the target stored inside ECInstruct's JSON string."""
    payload = json.loads(record["input"])
    value = payload["target attributes"]
    if not isinstance(value, str):
        raise TypeError("Expected 'target attributes' to be a string")
    return value.strip().casefold()


def selection_rank(attribute, record_id):
    """Assign a stable pseudo-random rank within one attribute group."""
    value = f"{SELECTION_SEED}:{attribute}:{record_id}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def main():
    candidates = {attribute: [] for attribute in TARGET_ATTRIBUTES}

    # Source only from validation. Prompt and guide development must not inspect
    # either final test subset.
    with SOURCE_PATH.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            attribute = target_attribute(record)
            if attribute in candidates:
                candidates[attribute].append(record)

    # Sample each attribute separately so the 25-record pilot is balanced even
    # though "type" is much more frequent than the other guide attributes.
    selected_by_attribute = {}
    for attribute in TARGET_ATTRIBUTES:
        available = candidates[attribute]
        if len(available) < SAMPLES_PER_ATTRIBUTE:
            raise RuntimeError(
                f"Need {SAMPLES_PER_ATTRIBUTE} '{attribute}' records, "
                f"but only found {len(available)}"
            )
        selected_by_attribute[attribute] = sorted(
            available,
            key=lambda record: selection_rank(attribute, record["record_id"]),
        )[:SAMPLES_PER_ATTRIBUTE]

    selected_records = [
        record
        for attribute in TARGET_ATTRIBUTES
        for record in sorted(
            selected_by_attribute[attribute], key=lambda item: item["record_id"]
        )
    ]

    selected_ids = [record["record_id"] for record in selected_records]
    if len(selected_ids) != len(set(selected_ids)):
        raise RuntimeError("The smoke set contains duplicate record IDs")

    # Replace the old file only after the complete new JSONL has been written.
    temporary_path = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for record in selected_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(OUTPUT_PATH)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(SOURCE_PATH.relative_to(PROJECT_ROOT)),
        "source_sha256": file_sha256(SOURCE_PATH),
        "output_path": str(OUTPUT_PATH.relative_to(PROJECT_ROOT)),
        "output_sha256": file_sha256(OUTPUT_PATH),
        "selection_seed": SELECTION_SEED,
        "selection_method": (
            "For each target attribute, select the five lowest SHA-256 ranks "
            "of seed + attribute + stable record ID"
        ),
        "samples_per_attribute": SAMPLES_PER_ATTRIBUTE,
        "total_records": len(selected_records),
        "attributes": {
            attribute: {
                "available_validation_records": len(candidates[attribute]),
                "selected_record_ids": [
                    record["record_id"]
                    for record in selected_by_attribute[attribute]
                ],
            }
            for attribute in TARGET_ATTRIBUTES
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary_lines = [
        "# Preliminary Validation Smoke Set",
        "",
        "This fixed validation-only set is shared by all four preliminary "
        "experimental conditions.",
        "",
        f"- Selection seed: `{SELECTION_SEED}`",
        f"- Records per attribute: `{SAMPLES_PER_ATTRIBUTE}`",
        f"- Total records: `{len(selected_records)}`",
        "- No IND or OOD test records are included.",
        "",
        "| Attribute | Available validation records | Selected |",
        "|---|---:|---:|",
    ]
    for attribute in TARGET_ATTRIBUTES:
        summary_lines.append(
            f"| {attribute} | {len(candidates[attribute])} | "
            f"{SAMPLES_PER_ATTRIBUTE} |"
        )
    summary_lines.extend(
        [
            "",
            f"Dataset: `{OUTPUT_PATH.relative_to(PROJECT_ROOT)}`",
            "",
            f"Manifest: `{MANIFEST_PATH.relative_to(PROJECT_ROOT)}`",
            "",
        ]
    )
    SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"Saved {len(selected_records)} records to {OUTPUT_PATH}")
    print(
        "Attribute counts:",
        {
            attribute: len(records)
            for attribute, records in selected_by_attribute.items()
        },
    )
    print(f"Saved manifest to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
