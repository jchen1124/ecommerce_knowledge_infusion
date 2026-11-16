# ECInstruct Knowledge Infusion

This project studies whether structured product-attribute knowledge improves Attribute Value Extraction on the ECInstruct benchmark.

The planned comparison uses one fixed model across four conditions:

1. Baseline with no knowledge guide
2. Whole-guide knowledge-access control
3. Shallow retrieval of the relevant attribute entry
4. Semi-deep schema-guided extraction and normalization

See `PROJECT_CONTEXT.md` for the current research scope, dataset plan, evaluation metrics, and midterm goals.

## Experiment pipeline

```mermaid
flowchart TD
    A["Pinned ECInstruct AVE data"] --> B["Fixed evaluation sets<br/>276 IND records · 500 OOD records"]
    B --> C{"Run each record in four conditions"}
    C --> D["Baseline<br/>Product fields only"]
    C --> E["Whole guide<br/>All 20 entries"]
    C --> F["Shallow<br/>Matching entry"]
    C --> G["Semi-deep<br/>Matching entry + structured extraction"]
    K["Attribute guide"] --> E
    K --> F
    K --> G
    D --> M["Same pinned Qwen model<br/>Greedy decoding"]
    E --> M
    F --> M
    G --> M
    M --> P["Save raw response and parsed JSON"]
    P --> S["Score predictions against accepted answers"]
    B -. "Gold answers used only for scoring" .-> S
    S --> R["Compare IND and OOD results<br/>Overall, per attribute, and macro averages"]
```

Each condition runs on the same records within a split, producing eight final runs: four for IND and four for OOD. Only the prompt and the knowledge it includes change between conditions.

## First milestone

Load ECInstruct, filter to `Attribute_Value_Extraction`, inspect the available splits, and generate a reproducible data audit before starting model training.

## Current preliminary pipeline

The repository now contains:

- A full AVE data audit in `results/data_audit.md`
- Fixed train, validation, IND test, and OOD test subsets in `data/processed/`
- Twenty entries in `knowledge/attribute_guide.json`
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
On CUDA GPUs, the runner loads this checkpoint in FP16 so the RTX 2080 Ti and
L40S allocations use the same numeric precision. Each saved prediction records
the actual model dtype and device.

Evaluate the saved predictions:

```bash
python -m src.evaluate \
  --predictions results/raw_predictions/baseline_smoke.jsonl
```

The IND and OOD test subsets are evaluation-only and should remain untouched until the guide, prompts, parser, and retrieval rules are frozen.

## Final experiment preparation

The final attribute selection contains thirteen IND attributes and all seven OOD attributes. Regenerate and verify the fixed guide-covered evaluation files without inspecting test answers:

```bash
python scripts/prepare_final_evaluation.py
python scripts/validate_attribute_guide.py
```

This creates:

- `data/processed/ave_final_ind.jsonl` with 276 guide-covered IND records
- `data/processed/ave_final_ood.jsonl` with all 500 OOD records
- `data/processed/final_evaluation_manifest.json` with ordered record IDs and checksums

The whole-guide condition receives all twenty entries. The JSON is serialized compactly to reduce prompt tokens, but no guide content is removed. Prompt lengths can be checked without loading model weights:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python scripts/check_prompt_lengths.py
```

For the actual experiment, use a GPU environment and provide explicit input and output paths. For example:

```bash
python -m src.model_runner \
  --condition baseline \
  --input data/processed/ave_final_ind.jsonl \
  --output results/raw_predictions/final_ind_baseline.jsonl

python -m src.evaluate \
  --predictions results/raw_predictions/final_ind_baseline.jsonl
```

Repeat that command for `whole_guide`, `shallow`, and `semi_deep`, and then repeat all four conditions with `ave_final_ood.jsonl`. Every condition within a split must use the same frozen file. Report both overall metrics and `macro_over_attributes`, because the OOD attribute frequencies are imbalanced.

On UMBC chip, submit one persistent GPU job per split and condition from the
project root (after creating `logs/`):

```bash
mkdir -p logs
sbatch scripts/run_chip_final.sbatch ind baseline
```

The script checks the frozen file hashes and FP16 setting, writes predictions
and metrics under `results/raw_predictions/`, and saves a Slurm log under
`logs/`. Repeat with the other three conditions and with `ood` after the first
job is verified. Submitted jobs continue after the SSH session disconnects.
