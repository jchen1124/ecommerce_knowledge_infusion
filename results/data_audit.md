# ECInstruct AVE Data Audit

Generated: 2026-10-11T14:51:20.476144+00:00

## Scope

- Dataset: `NingLab/ECInstruct`
- Dataset revision: `dcaccf511df38f9524cedd3567c2fe2559f794c3`
- Task: `Attribute_Value_Extraction`
- Settings: `IND_Diverse_Instruction`, `OOD_Diverse_Instruction`
- Hugging Face exposes the corpus under one outer `train` split; the official experimental groups are encoded by each row's `setting` and `split` fields.

## Observed split mapping

| Project group | Dataset setting | Dataset split |
|---|---|---|
| train | `IND_Diverse_Instruction` | `train` |
| validation | `IND_Diverse_Instruction` | `val` |
| test_ind | `IND_Diverse_Instruction` | `test` |
| test_ood | `OOD_Diverse_Instruction` | `test` |

## Group summary

| Group | Records | Unique attributes | Missing records | Missing rate | Avg. input characters | Avg. whitespace tokens |
|---|---:|---:|---:|---:|---:|---:|
| train | 10,000 | 470 | 3,744 | 37.44% | 1,098.70 | 165.82 |
| validation | 1,000 | 208 | 386 | 38.60% | 1,104.47 | 166.50 |
| test_ind | 1,000 | 208 | 380 | 38.00% | 1,101.25 | 166.28 |
| test_ood | 1,000 | 7 | 272 | 27.20% | 1,135.03 | 167.65 |

## Overall

- Records: 13,000
- Unique target attributes: 492
- Records with missing values: 4,782 (36.78%)
- Missing answer values: 4,782 of 23,546 (20.31%)
- Average serialized input length: 1,102.13 characters
- Average approximate input length: 166.05 whitespace tokens

## Most frequent target attributes

| Rank | Attribute | Records |
|---:|---|---:|
| 1 | type | 2,928 |
| 2 | mount type | 746 |
| 3 | style | 597 |
| 4 | silhouette | 433 |
| 5 | material | 414 |
| 6 | pattern | 405 |
| 7 | sleeve style | 401 |
| 8 | special occasion | 346 |
| 9 | neckline | 196 |
| 10 | season | 183 |
| 11 | length | 157 |
| 12 | athletic shoe style | 156 |
| 13 | sugar content | 137 |
| 14 | watch movement | 124 |
| 15 | heel height | 124 |
| 16 | fiction form | 119 |
| 17 | weight | 118 |
| 18 | form | 117 |
| 19 | shape | 112 |
| 20 | size | 107 |

## Data-quality checks

- Input JSON parse errors: 0
- Output JSON parse errors: 0
- Records without a usable target attribute: 0
- Rows excluded to avoid duplicated/non-evaluation groups: 0

A record is counted as missing when all of its output values are `null`, an empty string, or the case-insensitive string `None`. Whitespace-token length is an approximation, not a model-specific tokenizer count.
