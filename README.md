# twin-prior-check

[![tests](https://github.com/brinpsunder/twin-prior-check/actions/workflows/test.yml/badge.svg)](https://github.com/brinpsunder/twin-prior-check/actions/workflows/test.yml) [![code licence: Apache-2.0](https://img.shields.io/badge/code%20licence-Apache--2.0-blue)](#licence) ![python: 3.12 or newer](https://img.shields.io/badge/python-3.12%20or%20newer-blue) ![data: NHANES 2021–2023](https://img.shields.io/badge/data-NHANES%202021%E2%80%932023-lightgrey)

A health twin can tell a patient how far a data recipient's odds that the patient has a condition, such as diabetes, could at most move. The number is in bits: log2 of an odds ratio, where 1 bit doubles the odds (not Shannon information). It assumes the recipient knows only age and sex. This project measures how far the number is off when the recipient knows more, such as income and whether the patient takes blood-pressure pills, and gives the patient a tool to recompute and correct it.

![Overview: the twin shares indicators within a bound that assumes the recipient knows only age and sex; a recipient who also knows income and blood-pressure pills may, for some patients, infer more than the twin reports; the patient checks the log with verify and corrects the number with correct](docs/img/overview.svg)

> [!NOTE]
> Research prototype, not a clinical tool. The method is fixed in [docs/method.md](docs/method.md); the main results were computed on 8 December 2026 ([results/results.md](results/results.md)).

`verify` checks the log against the package's own code: from the log alone it recomputes every decision, bound, cost and amount spent with the same bound and budget code the twin uses, and it checks the hash chain, which with a head hash the patient kept also catches removed or rewritten records. So it catches an edited or inconsistent log, not an error in the bound formula itself. It does not check whether the twin models written in the log are honest: `correct` compares them with a model bank the patient supplies, so the trust moves to whoever supplies that bank. Neither can see a release that was never logged. `correct` then recomputes the number when the patient adds what a recipient already knows.

## Quick start

Needs Python 3.12 or newer (tested with 3.12.9 and 3.14.4). On macOS and Linux use `make` as below; on Windows see [Without make (Windows)](#without-make-windows). If `python3` is older, run for example `make test PYTHON=python3.12`. The first `make` command creates a virtual environment in `.venv` and installs the exact package versions in `requirements.lock` (`requirements.txt` lists the direct dependencies).

- `make test` runs the tests (no download).
- `make demo` runs a short walkthrough on the synthetic population in `data/synthetic/` (no download, a few seconds). It writes to `out/demo/`. On one machine the output is the same on every run; fitted numbers, and so the hashes, may differ slightly across platforms. You will see:
  - one fictional patient, and the model bank saved to `out/demo/models.json`;
  - the twin sharing the patient's indicators with an insurer, a health app and a family member, with the bound it reports for each and a head hash to keep;
  - `verify` passing on the log and failing on two edited copies;
  - `correct` showing how far the twin's number is off for an insurer that also knows the patient's income group and blood-pressure pills.

  ![Abridged output of make demo](docs/img/demo.svg)

- `make synth` rebuilds the synthetic population from NHANES (downloads the NHANES files first). It overwrites `data/synthetic/`, so the demo would then show other people and numbers.
- `make results` computes the main estimates on NHANES (see [Results](#results)). It overwrites `results/`; check what changed with `git diff results/`.
- `make clean` removes `.venv`, the demo output in `out/`, the downloaded NHANES files in `data/raw/` and Python caches.

### Without make (Windows)

In PowerShell, in the project folder (if the default Python is older than 3.12, use for example `py -3.12 -m venv .venv`):

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m unittest discover -s tests -t .
.venv\Scripts\python -m twinprior demo
```

`results` and `synth` run the same way, for example `.venv\Scripts\python -m twinprior results`. Instead of `make clean`, delete `.venv`, `out` and `data\raw`.

### Check a log yourself

Check and correct a log from the project folder. The demo prints these commands with the real file name and head hash, on Windows in their PowerShell form:

```
source .venv/bin/activate
HEAD=<head hash printed by the demo>
python -m twinprior verify out/demo/PERSON.jsonl --head $HEAD --limit 1
python -m twinprior correct out/demo/PERSON.jsonl --head $HEAD --limit 1 \
    --income low --pills 1 --recipient insurer --models out/demo/models.json
```

## Results

`make results` (or `python -m twinprior results`) downloads the seven NHANES 2021–2023 files (about 6 MB) from the CDC into `data/raw/` if they are not there yet, fits the models, computes every estimate with its 95% confidence interval and writes `results/results.json` and `results/results.md`. It takes about 10 seconds after the download. The results, the decision of `docs/method.md` §5 and how to read them are in [results/results.md](results/results.md).

Main result at the default limit (1 bit, odds may at most double), US adults 2021–2023, complete cases: 4,607 of the 5,792 adults with a blood sample, so the estimates leave out, among others, the 740 (12.8%) who have no income-to-poverty ratio:

> [!IMPORTANT]
> - After the twin's releases, the 95th percentile of the gap between what a recipient who also knows income and blood-pressure pills can infer and what the twin reported is 0.84 bits (95% CI 0.51 to 1.18), a factor of 1.79. The decision rule fixed in `docs/method.md` §5 gives **inconclusive**: the data neither show nor rule out that for at least 5% of adults the odds a recipient who also knows income and pills would compute under the model are at least twice the largest odds the twin's bound allows. These are model-based odds, not a person's true risk.
> - Under the model, income and pills alone raise a recipient's odds of diabetes by at least 1 bit (at least double them), at least the twin's whole limit, for 12.9% of adults (95% CI 6.9% to 22.8%).

More detail at the default limit:

- **Also reported (pre-set):** the median gap is −0.92 bits (a factor of 0.53), so for the typical adult the twin's bound is larger than the shift the better-informed recipient would compute; the claim is about the top 5%. The 95th percentile of what income and pills alone reveal (KNOW) is 1.45 bits, against 0.34 bits for part (b), what the releases add beyond the twin's own value. These are two separate percentiles and do not add up to the gap.
- **Where the gap comes from (post-hoc point estimates, not part of the pre-set test):** every adult in the sample with a gap of at least 1 bit has KNOW ≥ 1 bit and REL below REP (REL: what the releases add for a recipient who also knows income and pills; REP: the twin's reported bound), so for them the gap is smaller than KNOW. For about 98% of adults REL is no more than REP, and Q95(REL − REP) is −0.15 bits. So in this sample, at point estimates, the top of the gap is a mismatch with the twin's assumption about what the recipient knows, not leakage from the releases.
- **Sensitivity runs (point estimates):** with the exam weight WTMEC2YR, Q95(Δ) is 0.87 bits. Two runs are not part of the pre-set test: with post-stratified weights Q95(Δ) is 0.85 bits, and with age interactions in the rich model it is 1.01 bits and the share with Δ ≥ 1 is 5.3% (see `results/results.md`), so the result depends on the model specification. One NHANES cycle gives only 16 replicates and 15 degrees of freedom; pooling more cycles may narrow the interval enough to settle the inconclusive result.

If a downloaded NHANES file differs from the one recorded in `results/results.json`, `make results` prints a warning. The `software` block in `results/results.json` records the Python and library versions and will differ on other versions.

## Limits

- This is not differential privacy: no noise is added. The bound is a model-based worst case on how far a recipient's odds of diabetes can move, given what the recipient is assumed to know.
- The twin fits a separate model for each subset of indicators, so a recipient who uses the model for only some of the released indicators could in principle see the odds move more than the reported bound. In the NHANES and synthetic fits used here this does not happen: in every age and sex cell at B = 0.5, 1 and 2 bits, the amount spent equals the reported bound and no subset of the released indicators has a larger bound ([docs/method.md](docs/method.md) §2).
- `verify` does not check that the logged twin models are honest, and neither `verify` nor `correct` can see sharing that was never logged.
- There is one budget per recipient, for one pass of the filter over the three indicators; nothing carries over between sessions.
- A recipient's extra knowledge is limited to income group and blood-pressure pills.
- The estimates use complete cases from one NHANES cycle (2021–2023).
- CIs are conditional on the deployed twin's fit.
- The decision rule was fixed on 4 December 2026, after an exploratory run and before the main run, but it was not preregistered publicly.

## Data

- **Demo:** a synthetic population generated from NHANES patterns. No real person appears in any per-person example. It is never used for results, because the gap measured on it would only show what the generator built in.
- **Main estimates:** NHANES 2021–2023, a public US health survey by the National Center for Health Statistics. The raw files are downloaded from the CDC by a script and are not stored in this repository. They are used for statistical analysis only: no attempt is made to identify or link any individual. The project studies what a recipient who already knows who the patient is can infer about that patient's diabetes from population-level models; it does not study, test or attempt re-identification of NHANES respondents, does not assess NCHS's disclosure protections, and publishes only aggregate estimates. Anyone who runs this code must follow the [NCHS data use terms](https://www.cdc.gov/nchs/policy/data-user-agreement.html).

## Licence

Code: Apache License 2.0 ([LICENSE](LICENSE)). Synthetic data in `data/synthetic/`: CC0 1.0, except `data/synthetic/README.md`, which is CC BY 4.0. Results in `results/` and the documentation (this README and `docs/`): CC BY 4.0. The licence texts are in [LICENSES/](LICENSES), and [REUSE.toml](REUSE.toml) says which one applies to each file.
