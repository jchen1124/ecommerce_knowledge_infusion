# Attribute Guide Validation

Generated: 2026-10-11T22:30:49.606358+00:00

## Leakage boundary

- Guide semantics were checked against labels from the fixed training and validation subsets only.
- Test files were used only to count target attribute names and guide coverage.
- No IND or OOD test output was accessed by this validator.
- OOD-only entries therefore receive schema/retrieval validation but no empirical label calibration before evaluation.

## Summary

- Guide entries: 20
- Schema errors: 0
- Selected IND attributes: 13
- Selected OOD attributes: 7
- Fixed IND records covered: 276 of 500 (55.20%)
- Fixed OOD records covered: 500 of 500 (100.00%)

## Selected entries

| Attribute | Role | Train/validation records | Non-missing example values | Observed sources | Validation status |
|---|---|---:|---|---|---|
| type | IND | 287 | `boot`, `shoes`, `shoe`, `sandal`, `flag` | `product brand`, `product description`, `product feature`, `product title` | schema + train/validation labels |
| material | IND | 40 | `ceramic`, `nickel`, `wood`, `plastic`, `glass` | `product brand`, `product description`, `product feature`, `product title` | schema + train/validation labels |
| style | IND | 61 | `casual`, `panel`, `crew`, `converse`, `truck tent` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| sleeve style | IND | 39 | `short sleeve`, `sleeveless`, `short-sleeve`, `long sleeve`, `tank top` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| special occasion | IND | 29 | `thanksgiving`, `birthday`, `santa`, `wedding`, `baby shower` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| pattern | IND | 56 | `floral`, `stripe`, `argyle`, `camo cargo shorts`, `plaid` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| silhouette | IND | 37 | `band`, `stud`, `pumps`, `pump`, `dangle` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| heel height | IND | 8 | `flats`, `flat`, `high heel`, `flat heel`, `flat sandal` | `product description`, `product title` | schema + train/validation labels |
| quantity | IND | 7 | `8`, `set of 3`, `pack of 6 printed star`, `pack of 6` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| form | IND | 15 | `packets`, `pad`, `pads`, `bear`, `cup` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| athletic shoe style | IND | 15 | `running shoes`, `walking`, `running shoe`, `running`, `tennis` | `product brand`, `product description`, `product feature`, `product title` | schema + train/validation labels |
| weight | IND | 16 | `1 lb` | `product title` | schema + train/validation labels |
| neckline | IND | 24 | `polo`, `crew neck`, `v-neck`, `scoop neck`, `polo collar` | `product description`, `product feature`, `product title` | schema + train/validation labels |
| mount type | OOD | 0 | None observed | None observed | schema/retrieval only (OOD-only) |
| maximum ram | OOD | 0 | None observed | None observed | schema/retrieval only (OOD-only) |
| fan compatibility | OOD | 0 | None observed | None observed | schema/retrieval only (OOD-only) |
| power | OOD | 0 | None observed | None observed | schema/retrieval only (OOD-only) |
| bit type | OOD | 0 | None observed | None observed | schema/retrieval only (OOD-only) |
| riding mower type | OOD | 0 | None observed | None observed | schema/retrieval only (OOD-only) |
| key action | OOD | 0 | None observed | None observed | schema/retrieval only (OOD-only) |

The absence of train/validation examples for an OOD entry is expected and is not filled using test labels. Those entries remain a true zero-shot knowledge-infusion test.
