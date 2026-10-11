import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset


SAMPLES_PER_GROUP = 5
TARGET_SETTINGS = {
    "IND_Diverse_Instruction",
    "OOD_Diverse_Instruction",
}


def get_inspection_group(row):
    """Map an ECInstruct row to one of the four AVE inspection groups."""
    if row["task"] != "Attribute_Value_Extraction":
        return None

    setting = row["setting"]
    if setting not in TARGET_SETTINGS:
        return None

    split = str(row["split"]).strip().lower()

    if setting == "IND_Diverse_Instruction":
        if split == "train":
            return "train"
        if split in {"validation", "valid", "val"}:
            return "validation"
        if split in {"test", "test_ind", "ind"}:
            return "test_ind"

    if setting == "OOD_Diverse_Instruction" and split in {
        "test",
        "test_ood",
        "ood",
    }:
        return "test_ood"

    return None

dataset = load_dataset("NingLab/ECInstruct", split="train", streaming=True)

records_by_group = {
    "train": [],
    "validation": [],
    "test_ind": [],
    "test_ood": [],
}

for record in dataset:
    group = get_inspection_group(record)
    if group is None or len(records_by_group[group]) >= SAMPLES_PER_GROUP:
        continue

    records_by_group[group].append(record)

    if all(
        len(group_records) == SAMPLES_PER_GROUP
        for group_records in records_by_group.values()
    ):
        break

missing_groups = {
    group: len(group_records)
    for group, group_records in records_by_group.items()
    if len(group_records) < SAMPLES_PER_GROUP
}
if missing_groups:
    raise RuntimeError(
        "Could not find five examples for every inspection group. "
        f"Counts found: {missing_groups}"
    )

records = [
    record
    for group_records in records_by_group.values()
    for record in group_records
]

output_path = Path("data/processed/ave_inspection_sample.jsonl")
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record) + "\n")

print(f"Saved {len(records)} records to {output_path}")
print(
    "Inspection groups:",
    dict(
        Counter(
            get_inspection_group(record)
            for record in records
        )
    ),
)
