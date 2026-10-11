# Validation Smoke-Test Error Analysis

This report analyzes the original four smoke runs that motivated the final prompt revision. All records come from the fixed validation smoke set; no test outputs were used.

## Outcome summary

| Condition | Exact value | Invalid JSON | Over-extracted | Under-extracted | False missing | Unsupported on missing | Other wrong value | Source errors | Evidence-as-field errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 6 | 3 | 6 | 0 | 0 | 4 | 6 | 16 | 0 |
| whole_guide | 7 | 0 | 8 | 0 | 1 | 5 | 4 | 10 | 0 |
| shallow | 6 | 0 | 7 | 0 | 0 | 6 | 6 | 9 | 0 |
| semi_deep | 3 | 0 | 13 | 0 | 1 | 4 | 4 | 8 | 18 |

## Prompt corrections justified by validation errors

1. Require every field to be a JSON string and explicitly prohibit bare `None`; all three baseline parse failures used Python-style bare `None`.
2. Require the shortest exact contiguous answer span and prohibit adjacent brand, color, size, category, and marketing text; over-extraction was recurrent, especially in semi-deep output.
3. Tell semi-deep extraction that `evidence` is a quotation from product text while `source` is the product-field name; the old prompt allowed these concepts to collapse.
4. Permit only case and whitespace normalization in the semi-deep final value; this prevents the intermediate schema from encouraging paraphrases or broadened answers.

These are condition-independent output-discipline corrections. They do not add product answers or test-derived knowledge.

## Error examples

### baseline

- `type` — over_extracted_span: predicted `Bedding Duvet Cover Set` @ `product description`; accepted: `piece` @ `product description`, `set` @ `product description`, `set` @ `product feature`, `duvet cover set` @ `product title`.
- `type` — over_extracted_span: predicted `Running Shoe` @ `product description`; accepted: `shoes` @ `product description`, `shoe` @ `product description`, `shoe` @ `product title`.
- `type` — wrong_or_paraphrased_value: predicted `enamel thinner` @ `product description`; accepted: `paint thinner` @ `product description`, `thin enamel paints` @ `product feature`, `thinning enamel paints` @ `product description`, `thins enamel paints` @ `product feature`.
- `type` — wrong_or_paraphrased_value: predicted `Lenses` @ `product description`; accepted: `300mm` @ `product description`, `150mm` @ `product title`, `150mm` @ `product description`, `zoom lens` @ `product description`, `zoom range` @ `product description`, `zoom power yet is as compact as a standard zoom lens` @ `product description`, `50mm` @ `product description`.
- `type` — over_extracted_span: predicted `LED Light Bulb` @ `product description`; accepted: `led` @ `product description`, `led` @ `product feature`, `led` @ `product title`.
- `style` — wrong_or_paraphrased_value: predicted `insulated` @ `product_feature`; accepted: `hoody` @ `product title`.
- `style` — unsupported_value_on_missing_record: predicted `LeBron X 10 Low King James` @ `product feature`; accepted: `None` @ `None`.
- `style` — unsupported_value_on_missing_record: predicted `Advent calendar` @ `product description`; accepted: `None` @ `None`.

### whole_guide

- `type` — over_extracted_span: predicted `Bedding Set` @ `product title`; accepted: `piece` @ `product description`, `set` @ `product description`, `set` @ `product feature`, `duvet cover set` @ `product title`.
- `type` — over_extracted_span: predicted `Running Shoe` @ `product title`; accepted: `shoes` @ `product description`, `shoe` @ `product description`, `shoe` @ `product title`.
- `type` — wrong_or_paraphrased_value: predicted `enamel thinner` @ `product title`; accepted: `paint thinner` @ `product description`, `thin enamel paints` @ `product feature`, `thinning enamel paints` @ `product description`, `thins enamel paints` @ `product feature`.
- `type` — wrong_or_paraphrased_value: predicted `Four Thirds Lens` @ `product title`; accepted: `300mm` @ `product description`, `150mm` @ `product title`, `150mm` @ `product description`, `zoom lens` @ `product description`, `zoom range` @ `product description`, `zoom power yet is as compact as a standard zoom lens` @ `product description`, `50mm` @ `product description`.
- `type` — over_extracted_span: predicted `LED Light Bulb` @ `product title`; accepted: `led` @ `product description`, `led` @ `product feature`, `led` @ `product title`.
- `style` — wrong_or_paraphrased_value: predicted `insulated` @ `product description`; accepted: `hoody` @ `product title`.
- `style` — unsupported_value_on_missing_record: predicted `basketball shoes` @ `product title`; accepted: `None` @ `None`.
- `style` — unsupported_value_on_missing_record: predicted `Advent calendar` @ `product title`; accepted: `None` @ `None`.

### shallow

- `type` — over_extracted_span: predicted `Moroccan Medallion Navy Blue White Cotton Bedding Duvet Cover Set Full/Queen` @ `product title`; accepted: `piece` @ `product description`, `set` @ `product description`, `set` @ `product feature`, `duvet cover set` @ `product title`.
- `type` — over_extracted_span: predicted `Running Shoe` @ `product title`; accepted: `shoes` @ `product description`, `shoe` @ `product description`, `shoe` @ `product title`.
- `type` — wrong_or_paraphrased_value: predicted `enamel thinner` @ `product description`; accepted: `paint thinner` @ `product description`, `thin enamel paints` @ `product feature`, `thinning enamel paints` @ `product description`, `thins enamel paints` @ `product feature`.
- `type` — wrong_or_paraphrased_value: predicted `Four Thirds Lens` @ `product title`; accepted: `300mm` @ `product description`, `150mm` @ `product title`, `150mm` @ `product description`, `zoom lens` @ `product description`, `zoom range` @ `product description`, `zoom power yet is as compact as a standard zoom lens` @ `product description`, `50mm` @ `product description`.
- `type` — over_extracted_span: predicted `LED Light Bulb` @ `product title`; accepted: `led` @ `product description`, `led` @ `product feature`, `led` @ `product title`.
- `style` — wrong_or_paraphrased_value: predicted `faux fur overcoat` @ `product description`; accepted: `hoody` @ `product title`.
- `style` — unsupported_value_on_missing_record: predicted `Air Max Lebron X 10 Low` @ `product title`; accepted: `None` @ `None`.
- `style` — unsupported_value_on_missing_record: predicted `Advent calendar` @ `product title`; accepted: `None` @ `None`.

### semi_deep

- `type` — over_extracted_span: predicted `Bedding Duvet Cover Set Full/Queen` @ `product title`; accepted: `piece` @ `product description`, `set` @ `product description`, `set` @ `product feature`, `duvet cover set` @ `product title`.
- `type` — over_extracted_span: predicted `Running Shoe` @ `product title`; accepted: `shoes` @ `product description`, `shoe` @ `product description`, `shoe` @ `product title`.
- `type` — wrong_or_paraphrased_value: predicted `Enamel Thinner` @ `product title`; accepted: `paint thinner` @ `product description`, `thin enamel paints` @ `product feature`, `thinning enamel paints` @ `product description`, `thins enamel paints` @ `product feature`.
- `type` — wrong_or_paraphrased_value: predicted `Four Thirds Lens` @ `product title`; accepted: `300mm` @ `product description`, `150mm` @ `product title`, `150mm` @ `product description`, `zoom lens` @ `product description`, `zoom range` @ `product description`, `zoom power yet is as compact as a standard zoom lens` @ `product description`, `50mm` @ `product description`.
- `type` — over_extracted_span: predicted `LED Light Bulb` @ `product title`; accepted: `led` @ `product description`, `led` @ `product feature`, `led` @ `product title`.
- `style` — over_extracted_span: predicted `Timeless Down Hoody Faux Fur Overcoat` @ `product title`; accepted: `hoody` @ `product title`.
- `style` — correct_value: predicted `None` @ `product title`; accepted: `None` @ `None`.
- `style` — unsupported_value_on_missing_record: predicted `Advent Calendar` @ `product title`; accepted: `None` @ `None`.
