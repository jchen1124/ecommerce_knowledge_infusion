# Initial Attribute Knowledge Guide

The initial guide contains five general attribute entries selected from the most frequent attributes in the full ECInstruct AVE training split.

| Rank | Attribute | Training records |
|---:|---|---:|
| 1 | type | 2,452 |
| 2 | style | 490 |
| 3 | silhouette | 372 |
| 4 | material | 342 |
| 5 | pattern | 338 |

The guide definitions and rules describe attribute-level knowledge only. They do not contain individual product records or answers from validation, IND test, or OOD test data.

Each entry provides:

- A canonical name and definition
- Retrieval aliases
- Expected value type
- Applicable product categories
- Permitted evidence sources
- Normalization and missing-value rules
- Attributes that are commonly confused with the target

Guide file: `knowledge/attribute_guide.json`
