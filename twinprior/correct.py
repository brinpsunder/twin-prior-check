"""The patient's correction: what a recipient that knows more can infer under the model.

Definition: docs/method.md §3

The patient says what a recipient already knows (income group and
blood-pressure pills) and passes a model bank with twin and rich models
(the log holds only the twin models). The log is verified first; nothing
is computed from a log that does not check out.
"""
import json

from twinprior import config, leakage, ledger, models, text, verify


def load_bank(path):
    """A ModelBank from a JSON file written with ModelBank.to_dict."""
    with open(path, encoding="utf-8") as handle:
        return models.ModelBank.from_dict(json.load(handle))


def _same_twin(bank, twin_bank):
    """Raise ValueError unless bank holds exactly the twin models of the log."""
    for key, logged in twin_bank.models.items():
        model = bank.models.get(key)
        if (model is None or model.columns != logged.columns
                or list(model.params) != list(logged.params)):
            raise ValueError(f"the model bank's twin model for {list(key[1])} differs from "
                             "the one in the log; use the bank the twin was built from")


def correct(path, bank, income, pills, recipients=None, head=None, agreed_limit=None):
    """Corrected numbers for each recipient (all in the log if recipients is None).

    income: "low", "middle" or "high"; pills: 0 or 1. head and agreed_limit
    are passed to verify (a kept head hash, the limit in bits the patient
    agreed to). Returns a list of
    dicts with the leakage.decompose parts (REP, know, rel, tot, delta,
    factor, rep, part_b, slack, bound_rich) plus the recipient, released
    values, p_twin_max = the largest probability the twin's REP allows from
    its own P(D | a), and p_informed = P(D | a, z, r_S) under the rich model: a
    model estimate of what a recipient who knows this could infer, not the
    patient's own chance of having diabetes.
    Raises ValueError for bad input or a log that does not verify.
    """
    if income not in config.INCOME_GROUPS:
        raise ValueError(f"income must be one of {config.INCOME_GROUPS}, got {income!r}")
    if isinstance(pills, bool) or pills not in (0, 1):
        raise ValueError(f"pills must be 0 or 1, got {pills!r}")
    records = ledger.read(path)
    checked = verify.verify_records(records, head, agreed_limit)
    if not checked.ok:
        raise ValueError("the log does not verify:\n" + "\n".join(checked.problems))
    facts, twin_bank, _limit, _order, logged = verify.setup_bank(records[0]["data"])
    _same_twin(bank, twin_bank)
    shared = verify.released_values(records)
    if recipients is None:
        recipients = logged
    unknown = [r for r in recipients if r not in logged]
    if unknown:
        raise ValueError(f"not in the log: {', '.join(unknown)}")

    rows = []
    for recipient in recipients:
        values = shared.get(recipient, {})
        person = {**facts, "income_group": income, "bp_pills": int(pills), **values}
        try:
            parts = leakage.decompose(bank, person, tuple(values))
            p_informed = bank.prob(leakage.RICH, values, person)
        except KeyError as error:
            raise ValueError(f"the model bank lacks a rich model ({error})")
        p_cell = bank.prob(leakage.TWIN, {}, facts)
        rows.append({
            "recipient": recipient, "values": dict(values), "income": income,
            "pills": int(pills), **parts,
            "p_cell": p_cell, "p_twin_max": leakage.max_probability(p_cell, parts["REP"]),
            "p_informed": p_informed,
        })
    return rows


def explain(row):
    """One plain-language line for a row of correct()."""
    pills = "takes" if row["pills"] else "does not take"
    known = f"the patient has {row['income']} income and {pills} blood-pressure pills"
    numbers = (f"model estimate of what it could infer: {row['p_informed']:.1%} chance of "
               f"diabetes; the twin's bound allows at most {row['p_twin_max']:.1%}")
    if row["factor"] <= 1:
        return (f"{row['recipient']}: under the model, a recipient who knows {known} stays "
                f"within the twin's bound (one-sided; odds {row['factor']:.2f}x the largest "
                f"odds the twin's bound allows; {numbers}).")
    return (f"{row['recipient']}: under the model, a recipient who knows {known} has odds "
            f"{row['factor']:.2f}x the largest odds the twin's bound allows ({numbers}).")


def format_table(rows, width=text.WIDTH):
    """Correction table (bits unless marked, 80 characters wide), then the released values,
    a legend and one explanation per recipient, wrapped at width."""
    lines = [f"{'recipient':<14}{'REP':>7}{'KNOW':>7}{'REL':>7}{'TOT':>7}{'gap':>7}{'F':>7}"
             f"{'eps_AZ':>8}{'P twin':>8}{'P model':>8}"]
    for row in rows:
        lines.append(
            f"{row['recipient']:<14}{row['REP']:>7.2f}{row['know']:>7.2f}{row['rel']:>7.2f}"
            f"{row['tot']:>7.2f}{row['delta']:>7.2f}{row['factor']:>7.2f}"
            f"{row['bound_rich']:>8.2f}{row['p_twin_max']:>8.1%}{row['p_informed']:>8.1%}")
    for row in rows:
        released = ", ".join(f"{k}={v}" for k, v in row["values"].items()) or "nothing"
        lines += text.wrap(f"released to {row['recipient']}: {released}", width)
    lines.append("")
    lines += text.wrap(
        "REP: bound the twin reported; KNOW: what income and blood-pressure pills alone "
        "reveal; REL: what the releases add on top; TOT = KNOW + REL; gap = TOT - REP; "
        "F = 2^gap; eps_AZ: the twin's bound recomputed with income and pills known; "
        "P twin: largest chance of diabetes the twin's bound allows; P model: model "
        "estimate of what a recipient who knows this could infer (not this patient's actual risk).", width)
    for row in rows:
        lines += text.wrap(explain(row), width)
    return "\n".join(lines)
