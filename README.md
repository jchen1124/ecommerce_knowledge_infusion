# ECInstruct Knowledge Infusion

This project studies whether structured product-attribute knowledge improves Attribute Value Extraction on the ECInstruct benchmark.

The planned comparison uses one fixed model across four conditions:

1. Baseline with no knowledge guide
2. Whole-guide knowledge-access control
3. Shallow retrieval of the relevant attribute entry
4. Semi-deep schema-guided extraction and normalization

See `PROJECT_CONTEXT.md` for the current research scope, dataset plan, evaluation metrics, and midterm goals.

## First milestone

Load ECInstruct, filter to `Attribute_Value_Extraction`, inspect the available splits, and generate a reproducible data audit before starting model training.

## Current preliminary pipeline

The repository now contains:

- A full AVE data audit in `results/data_audit.md`
- Fixed train, validation, IND test, and OOD test subsets in `data/processed/`
- Five initial entries in `knowledge/attribute_guide.json`
- A balanced 25-record validation smoke set with five examples each for `type`, `style`, `silhouette`, `material`, and `pattern`
- Prompt builders for baseline, whole-guide, shallow, and semi-deep conditions
- A strict JSON output parser, deterministic model runner, and evaluation code

Regenerate the validation smoke set:

```bash
python scripts/prepare_smoke_set.py
```

After installing the model dependencies, run the zero-shot baseline with Qwen:

```bash
python -m src.model_runner --condition baseline
```

The runner pins `Qwen/Qwen2.5-1.5B-Instruct` to immutable Hugging Face revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` so all four conditions use the
same checkpoint.

Evaluate the saved predictions:

```bash
python -m src.evaluate \
  --predictions results/raw_predictions/baseline_smoke.jsonl
```

The IND and OOD test subsets are evaluation-only and should remain untouched until the guide, prompts, parser, and retrieval rules are frozen.
