# twin-prior-check

A health twin can tell a patient how much a data recipient could at most learn about them, for example whether they have diabetes. That number assumes the recipient knows only age and sex. This project measures how far the number is off when the recipient knows more, such as income and whether the patient takes blood-pressure pills, and gives the patient a tool to recompute and correct it.

Status: work in progress.

## Data

- **Demo:** a synthetic population generated from NHANES patterns. No real person appears in any per-person example.
- **Main estimates:** NHANES 2021–2023, a public US health survey by the National Center for Health Statistics. The raw files are downloaded from the CDC by a script and are not stored in this repository. We use them for statistical analysis only, following the NCHS data use terms.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
