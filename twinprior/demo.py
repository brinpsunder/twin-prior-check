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
import re
import shlex
from pathlib import Path

from twinprior import config, correct, leakage, ledger, models, synth, text, twin, verify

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
        raise ValueError(f"nobody aged {AGE_LOW}-{AGE_HIGH} with {INCOME} income and pills")
    row = rows.sort_values("person_id").iloc[0]
    patient = {"age": int(row["age"]), "sex": int(row["sex"])}
    patient.update({name: int(row[name]) for name in config.INDICATORS})
    return row["person_id"], patient


def _shown(path):
    """path relative to the working directory if it lies below it, else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _write(path, records):
    """Write records as a log file (canonical JSON lines, as ledger.read expects)."""
    text = "".join(ledger.canonical(record) + "\n" for record in records)
    Path(path).write_bytes(text.encode("utf-8"))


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
    """Print verify's report on path; short_hashes shows hashes in problems as 12 hex + '…'."""
    result = verify.verify(path, head, limit)
    if short_hashes:  # for the eye only; the CLI prints full hashes
        result = dataclasses.replace(
            result, problems=[HASH.sub("\\1…", problem) for problem in result.problems])
    _say(*verify.report(result, INNER))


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
    _tell(f"These {len(population):,} people in data/synthetic/population.csv are fictional, "
          "drawn from aggregate NHANES patterns (docs/method.md §6). This is a demonstration "
          "only, not a result. Results will come from `make results` on NHANES 2021-2023 "
          "(not yet available).")

    _step(2, "Fit the models")
    bank = models.fit_bank(population, synth.KNOWLEDGE_SETS, config.INDICATORS)
    models_path = out_dir / "models.json"
    models_path.write_bytes((json.dumps(bank.to_dict(), indent=1) + "\n").encode("utf-8"))
    people = bank.model(leakage.TWIN, ()).n
    _tell("Twin models know only age and sex; rich models also know income group and "
          "blood-pressure pills (docs/method.md §2, §3).")
    _tell(f"{len(bank.models)} models fitted on {people:,} people; saved to "
          f"{_shown(models_path)}")

    _step(3, "Pick one patient")
    person_id, patient = pick_patient(population)
    sex = "woman" if patient["sex"] == 1 else "man"
    band = twin.age_band(patient["age"])
    values = ", ".join(f"{name} = {patient[name]}" for name in config.INDICATORS)
    _tell(f"Rule: the first person by person_id aged {AGE_LOW}-{AGE_HIGH} with {INCOME} "
          "income who takes blood-pressure pills.")
    _tell(f"{person_id}: {sex}, aged {band[0]}-{band[1]}; {values} (fictional)")

    _step(4, f"The twin shares with {len(config.RECIPIENTS)} recipients "
             f"(limit {text.bits(limit)}: odds may at most double)")
    log = out_dir / f"{person_id}.jsonl"
    log.unlink(missing_ok=True)  # share refuses a log that already has records
    shared = twin.share(bank, patient, log, clock=ledger.fixed_clock())
    head = shared["head"]
    _tell("Each indicator is shared only if the bound stays within the limit; every "
          f"decision goes into a hash-chained log: {_shown(log)}")
    _say(twin.format_summary(shared["recipients"], INNER),
         "The patient keeps the head hash (the hash of the last record):",
         f"  {head}")

    _step(5, "The patient verifies the log")
    _tell("verify rebuilds the twin models from the log alone and recomputes every bound.")
    _check(log, head, limit)

    _step(6, "Someone edits the log")
    _tell("The patient checks edited copies against the head hash they kept.")
    records = ledger.read(log)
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
    _tell(f"The twin assumed the {RECIPIENT} knows only age and sex. Suppose it also knows "
          f"the patient's {INCOME} income and blood-pressure pills.")
    _say(correct.format_table(rows, INNER))
    _tell("These are model estimates on fictional people, not facts about anyone.")

    _step(8, "Try it yourself")
    _tell("In a shell, with the project's Python (.venv/bin/python after make):")
    run = "python -m twinprior"
    check = f"--head $HEAD --limit {limit:g}"
    _say(f"HEAD={head}",
         f"{run} verify {shlex.quote(_shown(log))} {check}",
         f"{run} verify {shlex.quote(_shown(rehashed))} {check}",
         f"{run} correct {shlex.quote(_shown(log))} {check} \\",
         f"    --income {INCOME} --pills {PILLS} --recipient {RECIPIENT} \\",
         f"    --models {shlex.quote(_shown(models_path))}")
    return 0
