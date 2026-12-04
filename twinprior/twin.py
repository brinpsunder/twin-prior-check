"""A simulated health twin that shares one patient's indicators with recipients.

Definition: docs/method.md §2

Each recipient (config.RECIPIENTS) gets its own lifetime budget and its own
run of the release filter (budget.run_filter). Every decision is written to
one hash-chained log per patient (ledger.Ledger):

  setup    (first record) what verify needs to recompute every bound without
           the twin's code or data: the patient's age and sex (the only facts
           the twin assumes a recipient knows), the limit, the filter order,
           the recipients and the twin models' parameters.
  release  {recipient, indicator, value, bound, cost, spent}
           value is the patient's own 0 / 1 value that was shared; bound is
           eps_A of the recipient's released set after this release.
  denied   {recipient, indicator, bound_if_released, spent}
"""
import math

from twinprior import budget, config, features, leakage, ledger, models

SCHEMA = "twinprior-log"
VERSION = 1


def _check_patient(patient, order):
    """Age, sex and the patient's 0 / 1 values; raises ValueError if any is missing.

    Fail closed: nothing is written for a patient with a missing input.
    """
    age, sex = patient.get("age"), patient.get("sex")
    if features._cell(age, sex) is None:
        raise ValueError("the patient's age and sex are needed")
    values = {}
    for name in order:
        value = patient.get(name)
        if features._missing(value) or float(value) not in (0.0, 1.0):
            raise ValueError(f"{name} must be 0 or 1, got {value!r}")
        values[name] = int(value)
    return {"age": float(age), "sex": int(sex)}, values


def twin_models(bank, order):
    """The twin models (age and sex only) for every subset of order, as ModelBank.to_dict."""
    wanted = {models.ModelBank.key(leakage.TWIN, released) for released in models.subsets(order)}
    data = bank.to_dict()
    data["models"] = [item for item in data["models"]
                      if models.ModelBank.key(item["knowledge"], item["released"]) in wanted]
    if len(data["models"]) != len(wanted):
        raise ValueError("the bank lacks a twin model for some subset of the filter order")
    return data


def summary(bank, facts, recipient, values, limit):
    """What the patient sees for one recipient.

    REP = eps_A(S; a) (docs/method.md §2) and the largest probability of
    diabetes it allows from the twin's own P(D | a).
    """
    released = tuple(values)
    rep = leakage.bound(bank, facts, released)
    p_cell = bank.prob(leakage.TWIN, {}, facts)
    return {
        "recipient": recipient, "released": list(released), "values": dict(values),
        "REP": rep, "limit": limit, "p_cell": p_cell,
        "p_max": leakage.max_probability(p_cell, rep),
    }


def share(bank, patient, path, recipients=config.RECIPIENTS,
          limit_bits=config.DEFAULT_LIMIT_BITS, order=config.INDICATORS, clock=ledger.utc_now):
    """Run the filter for each recipient and log every decision to a new log at path.

    patient: dict with age, sex and a 0 / 1 value for every indicator in order.
    Returns {"head": hash of the last record, "recipients": [summary, ...]}.
    Keep the head: verify(path, head) then also notices records removed from
    the end or a rewritten log. Raises ValueError for a missing input or a
    log that already has records.
    """
    order, recipients = tuple(order), tuple(recipients)
    limit_bits = float(limit_bits)
    if not math.isfinite(limit_bits) or limit_bits < 0:
        raise ValueError(f"limit must be a finite number >= 0, got {limit_bits!r}")
    if len(set(order)) != len(order) or not set(order) <= set(config.INDICATORS):
        raise ValueError(f"bad filter order {order!r}")
    if not all(isinstance(r, str) for r in recipients) or len(set(recipients)) != len(recipients):
        raise ValueError("recipients must be unique names")
    facts, values = _check_patient(patient, order)
    setup = {
        "schema": SCHEMA, "version": VERSION,
        "patient": facts, "limit_bits": limit_bits,
        "order": list(order), "recipients": list(recipients),
        "twin_models": twin_models(bank, order),
    }

    log = ledger.Ledger(path, clock=clock)
    if log.head() != ledger.GENESIS:
        raise ValueError(f"{path} already has records; a new patient needs a new log")
    log.append("setup", setup)
    summaries = []
    for recipient in recipients:
        released = {}
        for decision in budget.run_filter(bank, facts, order, limit_bits):
            name = decision.indicator
            bound = leakage.bound(bank, facts, list(released) + [name])
            if decision.released:
                released[name] = values[name]
                log.append("release", {
                    "recipient": recipient, "indicator": name, "value": values[name],
                    "bound": bound, "cost": decision.cost, "spent": decision.spent_after})
            else:
                log.append("denied", {
                    "recipient": recipient, "indicator": name,
                    "bound_if_released": bound, "spent": decision.spent_after})
        summaries.append(summary(bank, facts, recipient, released, limit_bits))
    return {"head": log.head(), "recipients": summaries}


def format_summary(summaries):
    """Plain-language lines for the patient, one per recipient."""
    lines = []
    for s in summaries:
        shared = ", ".join(s["released"]) or "nothing"
        lines.append(
            f"{s['recipient']}: shared {shared}; reported bound {s['REP']:.2f} bits "
            f"(limit {s['limit']:g}). From a {s['p_cell']:.1%} chance of diabetes for your "
            f"age and sex, this recipient's estimate can rise to at most {s['p_max']:.1%}.")
    return "\n".join(lines)
