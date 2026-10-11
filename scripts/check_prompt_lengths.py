"""Measure final prompt lengths with the cached tokenizer; never load the model."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_runner import DEFAULT_MODEL, DEFAULT_MODEL_REVISION  # noqa: E402
from src.prompts import CONDITIONS, build_messages, load_guide  # noqa: E402


GUIDE_PATH = PROJECT_ROOT / "knowledge" / "attribute_guide.json"
INPUT_PATHS = {
    "validation_smoke_first": (
        PROJECT_ROOT / "data" / "processed" / "ave_smoke_validation.jsonl",
        "first",
    ),
    "final_ind_longest_input": (
        PROJECT_ROOT / "data" / "processed" / "ave_final_ind.jsonl",
        "longest",
    ),
    "final_ood_longest_input": (
        PROJECT_ROOT / "data" / "processed" / "ave_final_ood.jsonl",
        "longest",
    ),
}
JSON_OUTPUT = PROJECT_ROOT / "results" / "prompt_length_check.json"
MARKDOWN_OUTPUT = PROJECT_ROOT / "results" / "prompt_length_check.md"


def representative_record(path, method):
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not records:
        raise RuntimeError(f"No records in {path}")
    if method == "first":
        return records[0]
    return max(records, key=lambda record: len(record["input"]))


def markdown_report(report):
    lines = [
        "# Final Prompt-Length Check",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        "The cached tokenizer was used without loading model weights or generating responses.",
        "",
        f"- Model: `{report['model']}`",
        f"- Revision: `{report['model_revision']}`",
        f"- Configured context window: {report['max_position_embeddings']:,} tokens",
        "",
        "| Representative record | Baseline | Whole guide | Shallow | Semi-deep | Largest / context |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for name, details in report["records"].items():
        counts = details["input_tokens"]
        largest = max(counts.values())
        ratio = largest / report["max_position_embeddings"]
        lines.append(
            f"| {name} | {counts['baseline']:,} | {counts['whole_guide']:,} | "
            f"{counts['shallow']:,} | {counts['semi_deep']:,} | {ratio * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "Compact serialization removes JSON indentation only; all twenty guide entries and their contents remain in the whole-guide prompt.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    try:
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Install project model dependencies first") from error

    tokenizer = AutoTokenizer.from_pretrained(
        DEFAULT_MODEL,
        revision=DEFAULT_MODEL_REVISION,
        local_files_only=True,
    )
    config = AutoConfig.from_pretrained(
        DEFAULT_MODEL,
        revision=DEFAULT_MODEL_REVISION,
        local_files_only=True,
    )
    guide = load_guide(GUIDE_PATH)

    records = {}
    for name, (path, method) in INPUT_PATHS.items():
        record = representative_record(path, method)
        token_counts = {}
        character_counts = {}
        for condition in CONDITIONS:
            condition_guide = None if condition == "baseline" else guide
            messages = build_messages(condition, record, condition_guide)
            rendered = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
            token_counts[condition] = len(tokenizer.encode(rendered))
            character_counts[condition] = len(rendered)

        records[name] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "record_id": record["record_id"],
            "selection_method": method,
            "input_tokens": token_counts,
            "prompt_characters": character_counts,
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": DEFAULT_MODEL,
        "model_revision": DEFAULT_MODEL_REVISION,
        "max_position_embeddings": config.max_position_embeddings,
        "model_weights_loaded": False,
        "responses_generated": False,
        "records": records,
    }
    JSON_OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    MARKDOWN_OUTPUT.write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps({name: item["input_tokens"] for name, item in records.items()}, indent=2))
    print(f"Saved {JSON_OUTPUT}")
    print(f"Saved {MARKDOWN_OUTPUT}")


if __name__ == "__main__":
    main()
