"""Run one zero-shot experimental condition with a Hugging Face chat model."""

import argparse
import json
import time
from pathlib import Path

from src.output_parser import safe_parse_prediction
from src.prompts import (
    CONDITIONS,
    build_messages,
    load_guide,
    split_product_and_target,
)


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# Immutable Hugging Face commit resolved before the preliminary experiment.
DEFAULT_MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
CUDA_MODEL_DTYPE = "float16"
DEFAULT_INPUT = Path("data/processed/ave_smoke_validation.jsonl")
DEFAULT_GUIDE = Path("knowledge/attribute_guide.json")


def load_model_and_tokenizer(model_name, revision=None):
    """Import model dependencies only when inference is actually requested."""
    # Lazy imports let prompt, parser, and evaluation tests run before the larger
    # model dependencies are installed.
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Model inference requires transformers>=4.37.0, torch, and accelerate"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    # Use the same GPU precision for every condition and GPU allocation. The
    # RTX 2080 Ti lacks native BF16 support, while FP16 works on it and L40S.
    model_dtype = getattr(torch, CUDA_MODEL_DTYPE) if torch.cuda.is_available() else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        dtype=model_dtype,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, messages, max_new_tokens):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Model inference requires PyTorch") from error

    # Qwen is instruction-tuned with a chat template; using it avoids hand-built
    # control tokens that could differ from the model's training format.
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    input_token_count = model_inputs["input_ids"].shape[-1]
    started_at = time.perf_counter()
    # Greedy decoding removes sampling variance across the four conditions.
    with torch.inference_mode():
        generated = model.generate(
            **model_inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed_seconds = time.perf_counter() - started_at

    # Decoder-only models return the prompt followed by new tokens. Slice off the
    # prompt before decoding so only the assistant response reaches the parser.
    generated_tokens = generated[0][input_token_count:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    return response, input_token_count, len(generated_tokens), elapsed_seconds


def run(args):
    # The baseline intentionally never reads the guide, which makes accidental
    # knowledge leakage through this path impossible.
    guide = None
    if args.condition != "baseline":
        guide = load_guide(args.guide)

    model, tokenizer = load_model_and_tokenizer(
        args.model,
        revision=args.model_revision,
    )

    output_path = args.output or Path(
        f"results/raw_predictions/{args.condition}_smoke.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Write atomically so an interrupted model run does not look complete.
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")

    processed = 0
    valid_outputs = 0
    with args.input.open(encoding="utf-8") as input_file, temporary_path.open(
        "w", encoding="utf-8"
    ) as output_file:
        for line in input_file:
            if args.limit is not None and processed >= args.limit:
                break

            record = json.loads(line)
            _, target_attribute = split_product_and_target(record)
            messages = build_messages(
                args.condition,
                record,
                guide=guide,
            )
            response, input_tokens, output_tokens, elapsed_seconds = (
                generate_response(
                    model,
                    tokenizer,
                    messages,
                    max_new_tokens=args.max_new_tokens,
                )
            )
            parse_result = safe_parse_prediction(
                response,
                condition=args.condition,
            )
            valid_outputs += int(parse_result.valid)

            # Save raw text, parsed output, prompt, gold label, and generation
            # metadata separately so parsing and metrics can be reproduced later.
            result = {
                "record_id": record["record_id"],
                "condition": args.condition,
                "model": args.model,
                "model_revision": args.model_revision,
                "model_dtype": str(model.dtype),
                "model_device": str(model.device),
                "target_attribute": target_attribute,
                "prompt_messages": messages,
                "raw_response": response,
                "parse": parse_result.to_dict(),
                "gold_output": record["output"],
                "generation": {
                    "do_sample": False,
                    "max_new_tokens": args.max_new_tokens,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "elapsed_seconds": round(elapsed_seconds, 6),
                },
            }
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            processed += 1
            print(
                f"[{processed}] {record['record_id'][:12]} "
                f"attribute={target_attribute} valid_json={parse_result.valid}",
                flush=True,
            )

    temporary_path.replace(output_path)
    valid_percentage = (100 * valid_outputs / processed) if processed else 0.0
    print(f"Saved {processed} predictions to {output_path}")
    print(f"Valid parsed outputs: {valid_outputs}/{processed} ({valid_percentage:.2f}%)")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--guide", type=Path, default=DEFAULT_GUIDE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
