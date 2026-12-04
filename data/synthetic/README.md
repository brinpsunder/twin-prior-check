# Synthetic population (demo only)

`population.csv` holds 20,000 fictional people. They are drawn with a fixed seed from aggregate parameters (`params.json`: weighted shares and logistic coefficients) fitted on NHANES 2021–2023, as defined in [docs/method.md §6](../../docs/method.md). No NHANES record or identifier is in these files.

The population is for the demo only and is never used for results. `check.csv` compares it with NHANES (estimate, 95% CI, synthetic value).

To rebuild all three files: `make synth` (downloads NHANES if missing).
