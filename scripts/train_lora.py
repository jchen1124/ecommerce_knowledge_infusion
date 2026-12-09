"""Train a Qwen LoRA adapter on the project's labeled AVE examples."""

import argparse
import json
from itertools import islice
from pathlib import Path

from src.evaluate import is_missing, parse_gold
from src.model_runner import DEFAULT_MODEL, DEFAULT_MODEL_REVISION
from src.prompts import build_baseline_messages, split_product_and_target


TRAIN_PATH = Path("data/processed/ave_train.jsonl")
VALIDATION_PATH = Path("data/processed/ave_validation.jsonl")
SEED = 42
IGNORE_LABEL = -100


def encode_examples(path, split, tokenizer, limit=None):
    examples = []
    with path.open(encoding="utf-8") as file:
        for line in islice((line for line in file if line.strip()), limit):
            record = json.loads(line)
            if record["split"] != split or record["setting"] != "IND_Diverse_Instruction":
                raise ValueError(f"Unexpected dataset split in {path}: {record['record_id']}")

            _, target = split_product_and_target(record)
            # ECInstruct may accept several pairs, but the prompt requests one
            # object. Use its first non-missing annotated pair, in dataset order.
            gold = parse_gold(record["output"])
            pair = next((item for item in gold if not is_missing(item["value"])), None)
            answer = {
                "attribute": target,
                "value": "None" if pair is None else str(pair["value"]),
                "source": "None" if pair is None else str(pair["source"]),
            }
            messages = build_baseline_messages(record)
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True
            )["input_ids"]
            completion = tokenizer.encode(
                json.dumps(answer, ensure_ascii=False), add_special_tokens=False
            ) + [tokenizer.eos_token_id]

            # Mask the listing and instructions so loss applies only to the answer.
            examples.append({
                "input_ids": prompt + completion,
                "labels": [IGNORE_LABEL] * len(prompt) + completion,
            })
    if not examples:
        raise ValueError(f"No examples found in {path}")
    return examples


def run(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_MODEL_REVISION)
    train = encode_examples(TRAIN_PATH, "train", tokenizer, 32 if args.pilot else None)
    validation = encode_examples(
        VALIDATION_PATH, "val", tokenizer, 16 if args.pilot else None
    )
    for name, examples in (("train", train), ("validation", validation)):
        longest = max(len(example["input_ids"]) for example in examples)
        print(f"{name}: {len(examples)} examples, longest sequence {longest} tokens", flush=True)
    if args.check_data:
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise SystemExit("Run training on a CUDA GPU through Slurm.")
    if args.output_dir is None:
        raise SystemExit("--output-dir is required for training.")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    set_seed(SEED)
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)} | training dtype: {dtype}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL, revision=DEFAULT_MODEL_REVISION, dtype=dtype
    )
    adapter_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
    )
    model = get_peft_model(model, adapter_config, revision=DEFAULT_MODEL_REVISION)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1e-4,
        optim="adamw_torch",
        bf16=bf16,
        fp16=not bf16,
        eval_strategy="epoch",
        prediction_loss_only=True,
        logging_first_step=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=SEED,
    )
    # This collator pads input IDs and also pads labels with the loss mask.
    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE_LABEL)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(validation),
        data_collator=collator,
        processing_class=tokenizer,
    )
    metrics = trainer.train().metrics
    validation_metrics = next(
        entry for entry in reversed(trainer.state.log_history) if "eval_loss" in entry
    )
    trainer.save_model(str(args.output_dir))
    manifest = {
        "base_model": DEFAULT_MODEL,
        "base_revision": DEFAULT_MODEL_REVISION,
        "pilot": args.pilot,
        "training_split": str(TRAIN_PATH),
        "validation_split": str(VALIDATION_PATH),
        "training_records": len(train),
        "validation_records": len(validation),
        "training_dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
        "epochs": training_args.num_train_epochs,
        "learning_rate": training_args.learning_rate,
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "seed": SEED,
        "training_metrics": metrics,
        "validation_metrics": validation_metrics,
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved LoRA adapter and training summary to {args.output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Use 32 train and 16 validation examples")
    parser.add_argument("--check-data", action="store_true", help="Tokenize data without loading Qwen weights")
    parser.add_argument("--output-dir", type=Path, help="New directory for the adapter")
    run(parser.parse_args())
