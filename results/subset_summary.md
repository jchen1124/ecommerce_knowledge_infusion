# Reproducible ECInstruct AVE Subsets

Generated: 2026-10-11T15:03:17.627301+00:00

- Dataset: `NingLab/ECInstruct`
- Dataset revision: `dcaccf511df38f9524cedd3567c2fe2559f794c3`
- Selection seed: `42`
- Selection method: Select the lowest SHA-256 ranks of seed + project group + stable record ID

## Files

| Group | Available | Selected | Unique attributes | Missing rate | File |
|---|---:|---:|---:|---:|---|
| train | 10,000 | 1,000 | 216 | 37.60% | `data/processed/ave_train.jsonl` |
| validation | 1,000 | 200 | 75 | 34.50% | `data/processed/ave_validation.jsonl` |
| test_ind | 1,000 | 500 | 144 | 36.60% | `data/processed/ave_test_ind.jsonl` |
| test_ood | 1,000 | 500 | 7 | 28.40% | `data/processed/ave_test_ood.jsonl` |

## Leakage checks

- Duplicate selected record IDs: 0
- Cross-group identical inputs: 0
- Training must use only `ave_train.jsonl` (and validation for model selection). The IND and OOD test files are evaluation-only.

All selected record IDs and file SHA-256 checksums are stored in `data/processed/subset_manifest.json`.
