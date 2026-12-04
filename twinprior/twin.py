"""A simulated health twin that shares one patient's indicators with recipients.

Definition: docs/method.md §2

Each recipient (config.RECIPIENTS) gets its own lifetime budget and its own
run of the release filter (budget.run_filter). Every decision is written to
one hash-chained log per patient (ledger.Ledger):

  setup    (first record) what verify needs to recompute every bound without
           the twin's code or data: the patient's age-sex cell (the only fact
           the twin assumes a recipient knows; the exact age is not stored),
           the limit, the filter order, the recipients and the twin models'
           parameters.
  release  {recipient, indicator, value, bound, cost, spent}
           value is the patient's own 0 / 1 value that was shared; bound is
           eps_A of the recipient's released set after this release.
  denied   {recipient, indicator, bound_if_released, spent}
"""
import math
import numbers

from twinprior import budget, config, leakage, ledger, models, text
from twinprior.verify import SCHEMA, VERSION


def _real(value):
    """True for a finite real number that is not a bool."""
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def age_band(age):
    """The (low, high) band of config.AGE_BANDS that holds age; ValueError outside all bands."""
    if not _real(age) or not config.AGE_BANDS[0][0] <= age <= config.AGE_BANDS[-1][1]:
        raise ValueError(f"age must be a number from {config.AGE_BANDS[0][0]} "
                         f"to {config.AGE_BANDS[-1][1]}, got {age!r}")
    return next(band for band in reversed(config.AGE_BANDS) if age >= band[0])


def _check_patient(patient, order):
    """The patient's cell and 0 / 1 values; raises ValueError for a missing or bad input.

    Fail closed: nothing is written for a patient with a missing input.
    Returns (cell, values) with cell = {"age_band": [low, high], "sex": 0 or 1}.
    """
    band = age_band(patient.get("age"))
    sex = patient.get("sex")
    if not _real(sex) or sex not in (0, 1):
        raise ValueError(f"sex must be 0 (male) or 1 (female), got {sex!r}")
    values = {}
    for name in order:
        value = patient.get(name)
        if not _real(value) or value not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1, got {value!r}")
        values[name] = int(value)
    return {"age_band": list(band), "sex": int(sex)}, values


def cell_facts(cell):
    """Age and sex facts for the models: the lowest age of the band stands for the cell.

    The bound reads only the cell and old = age >= 60, a band boundary, so
    any age in the band gives the same numbers.
    """
    return {"age": cell["age_band"][0], "sex": cell["sex"]}


def twin_models(bank, order):
    """The twin models (age and sex only) for every subset of order, as ModelBank.to_dict."""
    wanted = {models.ModelBank.key(leakage.TWIN, released) for released in models.subsets(order)}
    data = bank.to_dict()
    data["models"] = [item for item in data["models"]
                      if models.ModelBank.key(item["knowledge"], item["released"]) in wanted]
    if len(data["models"]) != len(wanted):
        raise ValueError("the bank lacks a twin model for some subset of the filter order")
    return data


def summary(bank, facts, recipient, values, limit, order=config.INDICATORS):
    """What the patient sees for one recipient.

    REP = eps_A(S; a) (docs/method.md §2) and the largest probability of
    diabetes it allows from the twin's own P(D | a). withheld: the
    indicators of order that were not released.
    """
    released = tuple(values)
    rep = leakage.bound(bank, facts, released)
    p_cell = bank.prob(leakage.TWIN, {}, facts)
    return {
        "recipient": recipient, "released": list(released),
        "withheld": [name for name in order if name not in values], "values": dict(values),
        "REP": rep, "limit": limit, "p_cell": p_cell,
        "p_max": leakage.max_probability(p_cell, rep),
    }


def share(bank, patient, path, recipients=config.RECIPIENTS,
          limit_bits=config.DEFAULT_LIMIT_BITS, order=config.INDICATORS, clock=ledger.utc_now):
    """Run the filter for each recipient and log every decision to a new log at path.

    patient: dict with age, sex and a 0 / 1 value for every indicator in order.
    order must hold every indicator once. Returns {"head": hash of the last
    record, "recipients": [summary, ...]}. Keep the head: verify(path, head)
    then also notices records removed from the end or a rewritten log.
    Raises ValueError for a missing input or a log that already has records.
    All decisions are computed before anything is written, so a failure
    leaves no partial log.
    """
    order, recipients = tuple(order), tuple(recipients)
    if not _real(limit_bits) or limit_bits < 0:
        raise ValueError(f"limit must be a finite number >= 0, got {limit_bits!r}")
    limit_bits = float(limit_bits)
    if sorted(order) != sorted(config.INDICATORS):
        raise ValueError(f"the filter order must hold each of {config.INDICATORS} once, "
                         f"got {order!r}")
    if (not recipients or not all(isinstance(r, str) for r in recipients)
            or len(set(recipients)) != len(recipients)):
        raise ValueError("recipients must be one or more unique names")
    cell, values = _check_patient(patient, order)
    facts = cell_facts(cell)
    records = [("setup", {
        "schema": SCHEMA, "version": VERSION,
        "patient": cell, "limit_bits": limit_bits,
        "order": list(order), "recipients": list(recipients),
        "twin_models": twin_models(bank, order),
    })]
    summaries = []
    for recipient in recipients:
        released = {}
        for decision in budget.run_filter(bank, facts, order, limit_bits):
            name = decision.indicator
            bound = leakage.bound(bank, facts, list(released) + [name])
            if decision.released:
                released[name] = values[name]
                records.append(("release", {
                    "recipient": recipient, "indicator": name, "value": values[name],
                    "bound": bound, "cost": decision.cost, "spent": decision.spent_after}))
            else:
                records.append(("denied", {
                    "recipient": recipient, "indicator": name,
                    "bound_if_released": bound, "spent": decision.spent_after}))
        summaries.append(summary(bank, facts, recipient, released, limit_bits, order))

    log = ledger.Ledger(path, clock=clock)
    if log.head() != ledger.GENESIS:
        raise ValueError(f"{path} already has records; a new patient needs a new log")
    for kind, data in records:
        log.append(kind, data)
    return {"head": log.head(), "recipients": summaries}


def format_summary(summaries, width=text.WIDTH):
    """Plain-language lines for the patient, wrapped at width.

    Recipients with the same decisions and numbers share one entry that names
    them all. When that is every recipient, a last sentence says why.
    """
    groups = {}
    for s in summaries:
        key = (tuple(s["released"]), tuple(s["withheld"]), s["REP"], s["limit"],
               s["p_cell"], s["p_max"])
        groups.setdefault(key, []).append(s)
    lines = []
    for group in groups.values():
        s = group[0]
        whose = "this recipient's" if len(group) == 1 else "each recipient's"
        lines += text.wrap(
            f"{', '.join(g['recipient'] for g in group)}: "
            f"shared {', '.join(s['released']) or 'nothing'}; "
            f"withheld {', '.join(s['withheld']) or 'nothing'}; "
            f"reported bound {s['REP']:.2f} bits (limit {text.bits(s['limit'])}). "
            f"From a {s['p_cell']:.1%} chance of diabetes for this age and sex, the twin "
            f"reports that {whose} estimate can rise to at most {s['p_max']:.1%}.", width)
    if len(groups) == 1 and len(summaries) > 1:
        lines += text.wrap("The filter uses only age, sex and the limit, so every recipient "
                           "gets the same decisions.", width, hang="")
    return "\n".join(lines)
