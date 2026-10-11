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

