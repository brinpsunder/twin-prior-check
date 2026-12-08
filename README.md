# twin-prior-check

A health twin can tell a patient how much a data recipient could at most learn about them, for example whether they have diabetes. That number assumes the recipient knows only age and sex. This project measures how far the number is off when the recipient knows more, such as income and whether the patient takes blood-pressure pills, and gives the patient a tool to recompute and correct it.

Status: work in progress.

## Quick start

Needs Python 3 (tested with 3.14) and `make`. The first `make` command creates a virtual environment in `.venv` and installs `requirements.txt`.

- `make test` runs the tests (no download).
- `make demo` runs a short walkthrough on the synthetic population in `data/synthetic/` (no download, a few seconds). It writes to `out/demo/`. On one machine the output is the same on every run; fitted numbers, and so the hashes, may differ slightly across platforms. You will see:
  - one fictional patient, and the model bank saved to `out/demo/models.json`;
  - the twin sharing the patient's indicators with an insurer, a health app and a family member, with the bound it reports for each and a head hash to keep;
  - `verify` passing on the log and failing on two edited copies;
  - `correct` showing how far the twin's number is off for an insurer that also knows the patient's income group and blood-pressure pills.
- `make synth` rebuilds the synthetic population from NHANES (downloads the NHANES files first). It overwrites `data/synthetic/`, so the demo would then show other people and numbers.
- `make results` computes the main estimates on NHANES (see [Results](#results)).

Check and correct a log yourself, from the project folder (`make demo` prints these with the real file name and head hash):

```
source .venv/bin/activate
HEAD=<head hash printed by make demo>
python -m twinprior verify out/demo/PERSON.jsonl --head $HEAD --limit 1
python -m twinprior correct out/demo/PERSON.jsonl --head $HEAD --limit 1 \
    --income low --pills 1 --recipient insurer --models out/demo/models.json
```

## Results

`make results` (or `python -m twinprior results`) downloads the seven NHANES 2021–2023 files (about 6 MB) from the CDC into `data/raw/` if they are not there yet, fits the models, computes every estimate with its 95% confidence interval and writes `results/results.json` and `results/results.md`. It takes about 10 seconds after the download. The results, the decision of `docs/method.md` §5 and how to read them are in [results/results.md](results/results.md).

If a downloaded NHANES file differs from the one recorded in `results/results.json`, `make results` prints a warning. The `software` block in `results/results.json` records the Python and library versions and will differ on other versions.

## Data

- **Demo:** a synthetic population generated from NHANES patterns. No real person appears in any per-person example.
- **Main estimates:** NHANES 2021–2023, a public US health survey by the National Center for Health Statistics. The raw files are downloaded from the CDC by a script and are not stored in this repository. We use them for statistical analysis only, following the NCHS data use terms.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
