# twin-prior-check

[![tests](https://github.com/brinpsunder/twin-prior-check/actions/workflows/test.yml/badge.svg)](https://github.com/brinpsunder/twin-prior-check/actions/workflows/test.yml) [![code licence: Apache-2.0](https://img.shields.io/badge/code%20licence-Apache--2.0-blue)](#licence) ![python: 3.12 or newer](https://img.shields.io/badge/python-3.12%20or%20newer-blue)

A health twin shares a patient's health indicators, for example with an insurer, and tells the patient how much that recipient could learn about whether they have diabetes. That number assumes the recipient knows only age and sex. **This project measures how far the number is off when the recipient also knows the patient's income and whether they take blood-pressure pills, and gives the patient a tool to check and correct it.**

![Overview: the twin shares indicators within a bound that assumes the recipient knows only age and sex; a recipient who also knows income and blood-pressure pills may, for some patients, infer more than the twin reports; the patient checks the log with verify and corrects the number with correct](docs/img/overview.svg)

> [!NOTE]
> Research prototype, not a clinical tool. Method: [docs/method.md](docs/method.md). Full results: [results/results.md](results/results.md).

## How it works

1. **Share within a limit.** The twin goes through three yes/no indicators (BMI over 30, high blood pressure, high cholesterol) and shares each one only if the recipient's odds of diabetes could still move by at most a factor of 2 (the limit, 1 bit; bits are log2 of the odds factor, not Shannon information). Every decision goes into a hash-chained log.
2. **Verify.** `verify` recomputes every decision from the log and detects edits; with the head hash the patient kept, also removed records.
3. **Correct.** `correct` recomputes the number for a recipient who also knows income and pills.

**Why BMI is often withheld.** Obesity is strongly linked to diabetes. For 69% of adults, depending on their age and sex, sharing BMI over 30 alone could move a recipient's odds by more than a factor of 2, so the twin keeps it back. The check takes the worst case over both answers, yes and no, so it depends only on age and sex: a refusal says nothing about the patient's actual BMI.

## Quick start

Python 3.12 or newer. On macOS and Linux:

```
make test
make demo
make results
```

`make demo` runs on synthetic people in a few seconds. `make results` downloads NHANES (about 6 MB) and computes the results.

On Windows, in PowerShell:

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m unittest discover -s tests -t .
.venv\Scripts\python -m twinprior demo
.venv\Scripts\python -m twinprior results
```

![Abridged output of make demo](docs/img/demo.svg)

Exact package versions are in `requirements.lock`. If `python3` is older than 3.12, use `make test PYTHON=python3.12` (on Windows `py -3.12 -m venv .venv`). The demo's last step prints the commands to run `verify` and `correct` yourself. `make clean` removes `.venv`, `out/` and `data/raw/`.

## Results

NHANES 2021–2023, 4,607 US adults with complete data, limit 1 bit. All numbers are model-based.

- **Pre-set test:** the 95th percentile of the gap between what a recipient who also knows income and pills can infer and what the twin reports is 0.84 bits (95% CI 0.51 to 1.18), a factor of 1.79. Against the 1-bit threshold this is **inconclusive**.
- **Income and pills alone** raise a recipient's odds of diabetes by at least a factor of 2, the twin's whole limit, for **12.9%** of adults (95% CI 6.9% to 22.8%).
- For the typical adult the twin's number is not too low (median gap −0.92 bits). Where the gap is large, it comes from what the recipient already knows, not from the shared indicators (post-hoc point estimates).
- The result depends on the model: with age interactions the 95th percentile is 1.01 bits (point estimate, not part of the pre-set test). Sensitivity runs and all intervals are in [results/results.md](results/results.md).

## Limits

- Not differential privacy: the number is a model-based worst case, given what the recipient is assumed to know.
- `verify` catches an edited log, not a wrong formula. `correct` checks the twin's models against a model bank the patient supplies. Neither sees sharing that was never logged.
- The recipient's extra knowledge is limited to income and pills. One NHANES cycle, complete cases only. The decision rule was fixed on 4 December 2026, after an exploratory run and before the main run, but not preregistered publicly.
- Further details: [docs/method.md](docs/method.md) §2 and §5.

## Data

The demo uses synthetic people generated from NHANES patterns and is never used for results. The results use NHANES 2021–2023 from the US National Center for Health Statistics. The script downloads it from the CDC; it is not stored here. It is used for statistical analysis only, with no attempt to identify or link anyone, and only aggregate numbers are published. Users must follow the [NCHS data use terms](https://www.cdc.gov/nchs/policy/data-user-agreement.html).

## Licence

Code: Apache 2.0 ([LICENSE](LICENSE)). Documentation and results: CC BY 4.0. Synthetic data: CC0 1.0. [REUSE.toml](REUSE.toml) gives the licence of each file.
