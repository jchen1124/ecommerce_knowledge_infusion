"""Record immutable hashes and settings for the final experiment protocol."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_runner import (  # noqa: E402
    CUDA_MODEL_DTYPE,
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
)
from src.prompts import CONDITIONS  # noqa: E402


OUTPUT_PATH = PROJECT_ROOT / "results" / "frozen_experiment_manifest.json"
FINAL_DATA_MANIFEST = (
    PROJECT_ROOT / "data" / "processed" / "final_evaluation_manifest.json"
)
GUIDE_VALIDATION = PROJECT_ROOT / "results" / "attribute_guide_validation.json"
PROMPT_LENGTH_CHECK = PROJECT_ROOT / "results" / "prompt_length_check.json"

CORE_FILES = (
    "knowledge/attribute_guide.json",
    "knowledge/final_attribute_selection.json",
    "src/prompts.py",
    "src/output_parser.py",
    "src/model_runner.py",
    "src/evaluate.py",
    "data/processed/ave_final_ind.jsonl",
    "data/processed/ave_final_ood.jsonl",
    "data/processed/final_evaluation_manifest.json",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    missing = [relative for relative in CORE_FILES if not (PROJECT_ROOT / relative).exists()]
    if missing:
        raise FileNotFoundError(f"Cannot freeze; missing core files: {missing}")
    for required_report in (FINAL_DATA_MANIFEST, GUIDE_VALIDATION, PROMPT_LENGTH_CHECK):
        if not required_report.exists():
            raise FileNotFoundError(f"Cannot freeze; missing validation report: {required_report}")

    data_manifest = json.loads(FINAL_DATA_MANIFEST.read_text(encoding="utf-8"))
    guide_validation = json.loads(GUIDE_VALIDATION.read_text(encoding="utf-8"))
    prompt_lengths = json.loads(PROMPT_LENGTH_CHECK.read_text(encoding="utf-8"))

    if data_manifest["test_answers_inspected_for_selection"]:
        raise RuntimeError("Final data manifest reports test-answer access")
    if guide_validation["test_answer_accessed"]:
        raise RuntimeError("Guide validation reports test-answer access")
    if guide_validation["schema_errors"]:
        raise RuntimeError("Guide has unresolved schema errors")
    if prompt_lengths["model_weights_loaded"] or prompt_lengths["responses_generated"]:
        raise RuntimeError("Prompt-length check unexpectedly performed inference")

    manifest = {
        "status": "frozen",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": DEFAULT_MODEL,
            "revision": DEFAULT_MODEL_REVISION,
            "cuda_dtype": CUDA_MODEL_DTYPE,
        },
        "conditions": list(CONDITIONS),
        "generation": {
            "do_sample": False,
            "max_new_tokens": 160,
        },
        "evaluation": {
            "primary_value_metric": "normalized_exact_match",
            "supporting_metrics": [
                "token_f1",
                "source_accuracy",
                "joint_value_source_accuracy",
                "missing_value_detection_accuracy",
                "valid_json_rate",
            ],
            "aggregation": ["overall_micro", "macro_over_attributes", "per_attribute"],
        },
        "data": {
            split: {
                "path": details["output_path"],
                "sha256": details["output_sha256"],
                "record_count": details["selected_record_count"],
                "attribute_count": details["selected_attribute_count"],
            }
            for split, details in data_manifest["splits"].items()
        },
        "leakage_controls": {
            "test_answers_used_for_guide": False,
            "test_answers_used_for_selection": False,
            "prompt_development_source": "fixed validation smoke set",
        },
        "validation": {
            "guide_entry_count": guide_validation["guide_entry_count"],
            "guide_schema_errors": len(guide_validation["schema_errors"]),
            "prompt_length_report": str(PROMPT_LENGTH_CHECK.relative_to(PROJECT_ROOT)),
            "maximum_checked_prompt_tokens": max(
                count
                for record in prompt_lengths["records"].values()
                for count in record["input_tokens"].values()
            ),
            "context_window_tokens": prompt_lengths["max_position_embeddings"],
        },
        "core_file_sha256": {
            relative: file_sha256(PROJECT_ROOT / relative) for relative in CORE_FILES
        },
        "freeze_rule": (
            "Changing any hashed core file invalidates this freeze and requires "
            "regenerating the affected validation reports before test evaluation."
        ),
    }
    OUTPUT_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Frozen {len(CORE_FILES)} core files")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
