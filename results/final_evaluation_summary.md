# Frozen Final Evaluation Sets

Generated: 2026-10-11T22:30:49.563316+00:00

These files contain only test records whose target attribute resolves to a frozen guide entry. Selection used target names only; no IND or OOD gold output was inspected.

| Split | Source records | Selected records | Selected attributes | Coverage | Output |
|---|---:|---:|---:|---:|---|
| IND | 500 | 276 | 13 | 55.20% | `data/processed/ave_final_ind.jsonl` |
| OOD | 500 | 500 | 7 | 100.00% | `data/processed/ave_final_ood.jsonl` |

## Selection policy

- IND: The five pilot attributes plus the eight most frequent uncovered attributes in the fixed 500-record IND subset.
- OOD: All seven target attributes present in the fixed 500-record OOD subset. Only target names and counts were used; OOD gold answers were not inspected.
- Guide scope: Twenty total entries, within the project's planned 20-to-40-entry final guide range.
- Every condition must run on the same file within a split.
- Overall micro metrics and macro-over-attribute metrics should both be reported because OOD attribute counts are imbalanced.

Checksums and the complete ordered record-ID lists are stored in `data/processed/final_evaluation_manifest.json`.
