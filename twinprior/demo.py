"""A short terminal walkthrough on the synthetic population: python -m twinprior demo.

Definition: docs/method.md §2, §3, §6

It uses only the fictional people of data/synthetic/ and is for
demonstration, never for results. Steps: fit the model bank, pick one
patient by a fixed rule, share through the filter into a log, verify the
log, verify two edited copies, and correct the twin's number for one
recipient. The output is the same on every run: the log uses
ledger.fixed_clock and the patient rule never looks at diabetes.
"""
import json
import shlex
from pathlib import Path

from twinprior import config, correct, leakage, ledger, models, synth, twin, verify

# The patient rule (see pick_patient) and what the corrected recipient knows.
AGE_LOW, AGE_HIGH = 50, 59
INCOME = "low"
PILLS = 1
RECIPIENT = "insurer"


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
    for line in lines:
        for part in str(line).split("\n"):
            print(f"   {part}" if part else "")


def _step(number, title):
    print()
    print(f"{number}. {title}")


def main(out_dir=config.OUT_DIR / "demo", population=None):
    """Run the walkthrough, writing models.json and the logs into out_dir; returns 0.

    population: a frame like synth.load_population() (default: that file).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if population is None:
        population = synth.load_population()
    limit = config.DEFAULT_LIMIT_BITS

    print("twin-prior-check demo")
    _step(1, "Fictional people, for demonstration only")
    _say(f"These {len(population):,} people in data/synthetic/population.csv are fictional, drawn",
         "from aggregate NHANES patterns (docs/method.md §6). This is a demonstration only,",
         "not a result. Results will come from `make results` on NHANES 2021-2023 (not yet",
         "available).")

    _step(2, "Fit the models")
    bank = models.fit_bank(population, synth.KNOWLEDGE_SETS, config.INDICATORS)
    models_path = out_dir / "models.json"
    models_path.write_bytes((json.dumps(bank.to_dict(), indent=1) + "\n").encode("utf-8"))
    people = bank.model(leakage.TWIN, ()).n
    _say("Twin models know only age and sex; rich models also know income group and",
         "blood-pressure pills (docs/method.md §2, §3).",
         f"{len(bank.models)} models fitted on {people:,} people; saved to {_shown(models_path)}")

    _step(3, "Pick one patient")
    person_id, patient = pick_patient(population)
    sex = "woman" if patient["sex"] == 1 else "man"
    band = twin.age_band(patient["age"])
    values = ", ".join(f"{name} = {patient[name]}" for name in config.INDICATORS)
    _say(f"Rule: the first person by person_id aged {AGE_LOW}-{AGE_HIGH} with {INCOME} income "
         "who takes blood-pressure pills.",
         f"{person_id}: {sex}, aged {band[0]}-{band[1]}; {values} (fictional)")

    _step(4, f"The twin shares with {len(config.RECIPIENTS)} recipients "
             f"(limit {limit:g} bit: odds may at most double)")
    log = out_dir / f"{person_id}.jsonl"
    log.unlink(missing_ok=True)  # share refuses a log that already has records
    shared = twin.share(bank, patient, log, clock=ledger.fixed_clock())
    head = shared["head"]
    withheld = "; ".join(
        f"{s['recipient']}: " + (", ".join(n for n in config.INDICATORS
                                           if n not in s["released"]) or "nothing")
        for s in shared["recipients"])
    _say("Each indicator is shared only if the bound stays within the limit; every decision",
         f"goes into a hash-chained log: {_shown(log)}",
         twin.format_summary(shared["recipients"]),
         f"Withheld (sharing would go over the limit): {withheld}",
         f"Head hash, which the patient keeps: {head}")

    _step(5, "The patient verifies the log")
    _say("verify rebuilds the twin models from the log alone and recomputes every bound.",
         *verify.report(verify.verify(log, head, limit)))

    _step(6, "Someone edits the log")
    _say("The patient checks edited copies against the head hash they kept.")
    records = ledger.read(log)
    line = max(i for i, r in enumerate(records)  # the release that sets the recipient's REP
               if r["kind"] == "release" and r["data"]["recipient"] == RECIPIENT)
    data = records[line]["data"]
    indicator, value, bound = data["indicator"], data["value"], data["bound"]

    edited = out_dir / f"{person_id}-edited.jsonl"
    data["value"] = 1 - value
    _write(edited, records)
    _say(f"a) Line {line + 1}: {RECIPIENT}'s {indicator} changed from {value} to {1 - value}; "
         "hashes left as they were.",
         *verify.report(verify.verify(edited, head, limit)))

    rehashed = out_dir / f"{person_id}-rehashed.jsonl"
    records = ledger.read(log)
    lowered = round(bound / 2, 2)
    records[line]["data"]["bound"] = lowered
    _write(rehashed, _rehash(records))
    _say(f"b) Line {line + 1}: logged bound lowered from {bound:.2f} to {lowered:.2f} bits, "
         "and every hash recomputed.",
         *verify.report(verify.verify(rehashed, head, limit)))

    _step(7, f"The patient corrects the number for the {RECIPIENT}")
    rows = correct.correct(log, bank, INCOME, PILLS, [RECIPIENT], head, limit)
    _say(f"The twin assumed the {RECIPIENT} knows only age and sex. Suppose it also knows",
         f"the patient's {INCOME} income and blood-pressure pills.",
         correct.format_table(rows),
         "These are model estimates on fictional people, not facts about anyone.")

    _step(8, "Try it yourself")
    common = f"--head {head} --limit {limit:g}"
    _say("With the project's Python (.venv/bin/python after make):",
         f"python -m twinprior verify {shlex.quote(_shown(log))} {common}",
         f"python -m twinprior verify {shlex.quote(_shown(rehashed))} {common}",
         f"python -m twinprior correct {shlex.quote(_shown(log))} {common} --income {INCOME} "
         f"--pills {PILLS} --models {shlex.quote(_shown(models_path))} --recipient {RECIPIENT}")
    return 0
