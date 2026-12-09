"""A short terminal walkthrough on the synthetic population: python -m twinprior demo.

Definition: docs/method.md §2, §3, §6

It uses only the fictional people of data/synthetic/ and is for
demonstration, never for results. Steps: fit the model bank, pick one
patient by a fixed rule, share through the filter into a log, verify the
log, verify two edited copies, and correct the twin's number for one
recipient. The output is the same on every run: the log uses
ledger.fixed_clock and the patient rule never looks at diabetes.
"""
import dataclasses
import json
import os
import re
import shlex
from pathlib import Path

from twinprior import config, correct, leakage, ledger, models, synth, text, twin, verify

# Step 8 in the user's shell: how to activate the venv, set HEAD and continue a
# line. Windows gets PowerShell, which runs the activate script only once
# scripts are allowed for this session.
POSIX = (("source .venv/bin/activate",), "HEAD={head}", "\\")
POWERSHELL = (("Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass",
               r".venv\Scripts\Activate.ps1"), '$HEAD = "{head}"', "`")

# The patient rule (see pick_patient) and what the corrected recipient knows.
AGE_LOW, AGE_HIGH = 50, 59
INCOME = "low"
PILLS = 1
RECIPIENT = "insurer"

INDENT = "   "
INNER = text.WIDTH - len(INDENT)  # the width left for indented lines
HASH = re.compile(r"\b([0-9a-f]{12})[0-9a-f]{52}\b")


def pick_patient(population):
    """The first person by person_id aged 50-59 with low income who takes blood-pressure pills.

    The rule reads only age, income and pills, never diabetes. It picks the
    kind of patient for whom a recipient's extra knowledge matters
    (docs/method.md §3). Raises ValueError if nobody matches.
    """
    rows = population[population["age"].between(AGE_LOW, AGE_HIGH)
                      & (population["income_group"] == INCOME)
                      & (population["bp_pills"] == PILLS)]
    if rows.empty:
        raise ValueError(f"nobody aged {AGE_LOW}-{AGE_HIGH} with {INCOME} income and "
                         "blood-pressure pills")
    row = rows.sort_values("person_id").iloc[0]
    patient = {"age": int(row["age"]), "sex": int(row["sex"])}
    patient.update({name: int(row[name]) for name in config.INDICATORS})
    return row["person_id"], patient


def _write(path, records):
    """Write records as a log file (canonical JSON lines, as ledger.read expects)."""
    body = "".join(ledger.canonical(record) + "\n" for record in records)
    Path(path).write_bytes(body.encode("utf-8"))


def _rehash(records):
    """Recompute every prev and hash, as a careful forger would."""
    prev = ledger.GENESIS
    for record in records:
        record["prev"] = prev
        record["hash"] = prev = ledger.record_hash(record)
    return records


def _say(*lines):
    """Print prepared lines (each may hold several, split at newlines) with the indent."""
    for line in lines:
        for part in str(line).split("\n"):
            print(f"{INDENT}{part}" if part else "")


def _tell(prose):
    """Print a sentence or two, wrapped to fit the indent."""
    _say(*text.wrap(prose, INNER, hang=""))


def _step(number, title):
    print()
    print(f"{number}. {title}")


def _check(path, head, limit, short_hashes=False):
    """Print verify's report on path, shortened for the video.

    An OK report shows only its first line and the head (the verify command
    prints the full report). short_hashes shows hashes in problems as 12 hex
    characters and '…', for the eye only; the verify command prints them whole.
    """
    result = verify.verify(path, head, limit)
    if short_hashes:
        result = dataclasses.replace(
            result, problems=[HASH.sub("\\1…", problem) for problem in result.problems])
    lines = verify.report(result, INNER)
    _say(*([lines[0], lines[-1]] if result.ok else lines))


def main(out_dir=config.OUT_DIR / "demo", population=None):
    """Run the walkthrough, writing models.json and the logs into out_dir; returns 0.

    population: a frame like synth.load_population() (default: that file).
    Every line printed fits in text.WIDTH characters, except a long out_dir path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if population is None:
        population = synth.load_population()
    limit = config.DEFAULT_LIMIT_BITS

    print("twin-prior-check demo")
    _step(1, "Fictional people, for demonstration only")
    _tell(f"{len(population):,} people (docs/method.md §6); estimates on NHANES are in "
          "results/results.md.")

    _step(2, "Fit the models")
    bank = models.fit_bank(population, config.KNOWLEDGE_SETS, config.INDICATORS)
    models_path = out_dir / "models.json"
    models_path.write_bytes((json.dumps(bank.to_dict(), indent=1) + "\n").encode("utf-8"))
    people = bank.model(leakage.TWIN, ()).n
    _tell(f"{len(bank.models)} models ({people:,} people): for each of the "
          f"{len(bank.models) // 2} sets of shared indicators, a twin model (knows age and sex) "
          "and a rich model (also income and blood-pressure pills).")

    _step(3, "Pick one patient")
    person_id, patient = pick_patient(population)
    sex = "woman" if patient["sex"] == 1 else "man"
    band = twin.age_band(patient["age"])
    values = ", ".join(f"{name} = {patient[name]}" for name in config.INDICATORS)
    _tell(f"Rule: the first aged {AGE_LOW}-{AGE_HIGH} with {INCOME} income and blood-pressure "
          "pills; not typical.")
    _tell(f"{person_id}: {sex}, aged {band[0]}-{band[1]}; {values} (fictional)")
    _tell(f"high_bp: measured at or above {config.SYSTOLIC_CUTOFF:g}/"
          f"{config.DIASTOLIC_CUTOFF:g} mmHg at the exam; pills can keep it at 0.")

    _step(4, f"The twin shares with {len(config.RECIPIENTS)} recipients "
             f"(limit {text.bits(limit)}: odds may at most double)")
    log = out_dir / f"{person_id}.jsonl"
    log.unlink(missing_ok=True)  # share refuses a log that already has records
    shared = twin.share(bank, patient, log, clock=ledger.fixed_clock())
    head = shared["head"]
    records = ledger.read(log)
    _tell("Bound: the twin's worst case, for a recipient who knows only age and sex, of how "
          "much the shared indicators can change the odds of diabetes (chance / (1 − chance)), "
          "up or down, in bits; 1 bit is a factor of 2. Indicators are shared only within the "
          "limit.")
    _say(twin.format_summary(shared["recipients"], INNER))
    for record in records:
        data = record["data"]
        if record["kind"] == "denied" and data["recipient"] == RECIPIENT:
            _say(f"{data['indicator']} withheld: bound if shared "
                 f"{data['bound_if_released']:.2f} bits > limit {text.bits(limit)}")
    _tell("Head hash, a fingerprint of the whole log that the patient keeps to detect later "
          f"edits: {head}")

    _step(5, "The patient verifies the log")
    _tell("verify rebuilds the twin models from the log and replays every decision.")
    _check(log, head, limit)

    _step(6, "Someone edits the log")
    line = max(i for i, r in enumerate(records)  # the release that sets the recipient's REP
               if r["kind"] == "release" and r["data"]["recipient"] == RECIPIENT)
    data = records[line]["data"]
    indicator, value, bound = data["indicator"], data["value"], data["bound"]

    edited = out_dir / f"{person_id}-edited.jsonl"
    data["value"] = 1 - value
    _write(edited, records)
    _tell(f"a) Line {line + 1}: {RECIPIENT}'s {indicator} changed from {value} to "
          f"{1 - value}; hashes left as they were.")
    _check(edited, head, limit, short_hashes=True)

    rehashed = out_dir / f"{person_id}-rehashed.jsonl"
    records = ledger.read(log)
    lowered = round(bound / 2, 2)
    records[line]["data"]["bound"] = lowered
    _write(rehashed, _rehash(records))
    _tell(f"b) Line {line + 1}: logged bound lowered from {bound:.2f} to {lowered:.2f} bits, "
          "and every hash recomputed.")
    _check(rehashed, head, limit, short_hashes=True)

    _step(7, f"The patient corrects the number for the {RECIPIENT}")
    rows = correct.correct(log, bank, INCOME, PILLS, [RECIPIENT], head, limit)
    row = rows[0]
    released = ", ".join(f"{k}={v}" for k, v in row["values"].items()) or "nothing"
    _tell(f"Suppose the {RECIPIENT} also knows income and pills; it got {released}.")
    _say(*text.wrap(correct.explain(row), INNER))

    _step(8, "Try it yourself, in a shell in the project folder")
    run = "python -m twinprior"
    check = f"--head $HEAD --limit {limit:g}"
    activate, set_head, more = POWERSHELL if os.name == "nt" else POSIX
    _say(*activate,
         set_head.format(head=head),
         f"{run} verify {shlex.quote(text.shown(log))} {check}",
         f"{run} verify {shlex.quote(text.shown(rehashed))} {check}",
         f"{run} correct {shlex.quote(text.shown(log))} {check} {more}",
         f"    --income {INCOME} --pills {PILLS} --recipient {RECIPIENT} "
         f"--models {shlex.quote(text.shown(models_path))}")
    print()
    for line in text.wrap(
            "In short (a fictional patient picked so that income and pills matter): the twin "
            f"told the patient the {RECIPIENT}'s estimate could rise to at most "
            f"{row['p_twin_max']:.1%}; if the {RECIPIENT} also knows income and pills, it "
            f"could estimate {row['p_informed']:.1%} under the model.", hang=""):
        print(line)
    return 0
