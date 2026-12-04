"""Check a twin's log: the hash chain and every logged number.

Definition: docs/method.md §2

verify rebuilds the twin models from the setup record alone and recomputes
each bound, cost and running amount spent per recipient with leakage.bound
and budget.Budget. It does not use the twin's code or data. Fail closed: a
record that cannot be checked is a problem, and an empty log is never OK.
"""
import math
from dataclasses import dataclass, field

from twinprior import budget, config, features, leakage, ledger, models

SCHEMA = "twinprior-log"  # written in the setup record by twin.share
VERSION = 1
TOLERANCE = 1e-9  # bits; logged and recomputed numbers may differ by at most this

RELEASE_FIELDS = ("recipient", "indicator", "value", "bound", "cost", "spent")
DENIED_FIELDS = ("recipient", "indicator", "bound_if_released", "spent")


@dataclass
class Result:
    """Outcome of verify: no problems means the log checks out."""
    records: int
    problems: list = field(default_factory=list)
    head: str = ledger.GENESIS

    @property
    def ok(self):
        return not self.problems


def _number(value):
    """True for a finite JSON number (not a bool)."""
    return type(value) in (int, float) and math.isfinite(value)


def setup_bank(setup):
    """Cell, the twin ModelBank, limit, order and recipients from a setup record.

    Raises ValueError with a readable message if the setup cannot be used.
    """
    if not isinstance(setup, dict):
        raise ValueError("setup data is not an object")
    if setup.get("schema") != SCHEMA or setup.get("version") != VERSION:
        raise ValueError(f"unknown schema {setup.get('schema')!r} version {setup.get('version')!r}")
    patient = setup.get("patient")
    if not isinstance(patient, dict) or set(patient) != {"age_band", "sex"}:
        raise ValueError("setup must give the patient's age band and sex, and nothing else")
    if (patient["age_band"] not in [list(band) for band in config.AGE_BANDS]
            or type(patient["sex"]) is not int or patient["sex"] not in (0, 1)):
        raise ValueError(f"bad age band or sex {patient!r}")
    facts = {"age": patient["age_band"][0], "sex": patient["sex"]}  # stands for the cell
    limit = setup.get("limit_bits")
    if not _number(limit) or limit < 0:
        raise ValueError(f"bad limit {limit!r}")
    order = setup.get("order")
    if (not isinstance(order, list) or not all(isinstance(n, str) for n in order)
            or len(set(order)) != len(order) or not set(order) <= set(config.INDICATORS)):
        raise ValueError(f"bad filter order {order!r}")
    recipients = setup.get("recipients")
    if (not isinstance(recipients, list) or not all(isinstance(r, str) for r in recipients)
            or len(set(recipients)) != len(recipients)):
        raise ValueError(f"bad recipients {recipients!r}")

    try:
        bank = models.ModelBank.from_dict(setup["twin_models"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"cannot read the twin models ({error!r})")
    for key, model in bank.models.items():
        knowledge, released = key
        if knowledge != leakage.TWIN:
            raise ValueError(f"setup holds a model with knowledge {list(knowledge)}; "
                             "the twin assumes only age and sex")
        if model.columns != features.columns(knowledge, released):
            raise ValueError(f"twin model {list(released)} has unexpected columns")
        if not all(math.isfinite(b) for b in model.params):
            raise ValueError(f"twin model {list(released)} has a non-finite parameter")
    for released in models.subsets(order):
        if models.ModelBank.key(leakage.TWIN, released) not in bank.models:
            raise ValueError(f"setup lacks the twin model for {list(released)}")
    return facts, bank, float(limit), tuple(order), tuple(recipients)


def _fmt(value):
    return f"{value:.4g}" if _number(value) else repr(value)


def _check_decision(record, where, facts, bank, limit, order, states, shared):
    """Recompute one release or denied record; return a list of problems.

    shared: {indicator: (value, recipient)} of earlier releases, so
    every recipient must get the same value of an indicator.
    """
    data = record.get("data")
    kind = record.get("kind")
    expected = RELEASE_FIELDS if kind == "release" else DENIED_FIELDS
    if not isinstance(data, dict):
        return [f"{where}: data is not an object"]
    if set(data) != set(expected):
        return [f"{where}: {kind} record has fields {sorted(data)}, expected {sorted(expected)}"]
    recipient, name = data["recipient"], data["indicator"]
    if not isinstance(recipient, str) or recipient not in states:
        return [f"{where}: unknown recipient {recipient!r}"]
    if not isinstance(name, str) or name not in order:
        return [f"{where}: {recipient}: indicator {name!r} is not in the filter order"]
    where = f"{where}: {recipient} {name}"
    state = states[recipient]
    problems = []

    # Definition: docs/method.md §2. The filter decides every indicator
    # once, in order, without skipping any.
    position, expected_position = order.index(name), state["position"] + 1
    if name in state["released"]:
        return [f"{where}: already released to this recipient"]
    if expected_position == len(order):
        return [f"{where}: decided after the filter order ended ({', '.join(order)})"]
    if position < expected_position:
        return [f"{where}: decided after the filter had moved past it ({', '.join(order)})"]
    if position > expected_position:
        return [f"{where}: skips {', '.join(order[expected_position:position])}; the filter "
                f"decides every indicator in order ({', '.join(order)})"]
    state["position"] = position

    for key in expected[2:]:
        if key != "value" and not _number(data[key]):
            problems.append(f"{where}: {key} is {data[key]!r}, not a finite number")
    if problems:
        return problems

    account = state["budget"]
    total = leakage.bound(bank, facts, list(state["released"]) + [name])
    if kind == "release":
        if type(data["value"]) is not int or data["value"] not in (0, 1):
            problems.append(f"{where}: value is {data['value']!r}, not 0 or 1")
        elif name in shared and shared[name][0] != data["value"]:
            value, other = shared[name]
            problems.append(f"{where}: value {data['value']} differs from value {value} "
                            f"released to {other}")
        else:
            shared.setdefault(name, (data["value"], recipient))
        if abs(data["bound"] - total) > TOLERANCE:
            problems.append(f"{where}: logged bound {_fmt(data['bound'])} bits, "
                            f"recomputed {_fmt(total)}")
        if account.allows(total):
            cost = account.charge_to(total)
        else:
            problems.append(f"{where}: release goes over the limit: bound {_fmt(total)} bits, "
                            f"spent before {_fmt(account.spent)}, limit {_fmt(limit)}")
            cost = max(0.0, total - account.spent)
            account.spent = max(account.spent, total)
        if abs(data["cost"] - cost) > TOLERANCE:
            problems.append(f"{where}: logged cost {_fmt(data['cost'])} bits, "
                            f"recomputed {_fmt(cost)}")
        if data["spent"] > limit:
            problems.append(f"{where}: logged spent {_fmt(data['spent'])} bits "
                            f"is over the limit {_fmt(limit)}")
        state["released"].append(name)
    else:
        if abs(data["bound_if_released"] - total) > TOLERANCE:
            problems.append(f"{where}: logged bound if released {_fmt(data['bound_if_released'])}"
                            f" bits, recomputed {_fmt(total)}")
        if account.allows(total):
            problems.append(f"{where}: denied, but bound {_fmt(total)} bits fits the limit "
                            f"{_fmt(limit)} (spent {_fmt(account.spent)})")
    if abs(data["spent"] - account.spent) > TOLERANCE:
        problems.append(f"{where}: logged spent {_fmt(data['spent'])} bits, "
                        f"recomputed {_fmt(account.spent)}")
    return problems


def verify_records(records, head=None):
    """Check records already read from a log; returns a Result."""
    result = Result(len(records))
    if records:
        result.head = records[-1].get("hash") if isinstance(records[-1], dict) else None
    result.problems += ledger.check_chain(records)
    if head is not None:
        result.problems += ledger.check_head(records, head)
    if not records:
        result.problems.append("the log has no records")
        return result
    first = records[0] if isinstance(records[0], dict) else {}
    if first.get("kind") != "setup":
        result.problems.append("line 1: no setup record, so no bound can be recomputed")
        return result
    try:
        facts, bank, limit, order, recipients = setup_bank(first.get("data"))
    except (KeyError, TypeError, ValueError) as error:
        result.problems.append(f"line 1: {error}")
        return result

    states = {r: {"budget": budget.Budget(limit), "released": [], "position": -1}
              for r in recipients}
    shared = {}
    for index, record in enumerate(records[1:], start=2):
        where = f"line {index}"
        if not isinstance(record, dict) or record.get("kind") not in ("release", "denied"):
            result.problems.append(f"{where}: not a release or denied record")
            continue
        try:
            result.problems += _check_decision(record, where, facts, bank, limit, order,
                                               states, shared)
        except (KeyError, TypeError, ValueError) as error:
            result.problems.append(f"{where}: cannot recompute ({error!r})")
    for recipient, state in states.items():
        missing = order[state["position"] + 1:]
        if missing:
            result.problems.append(f"{recipient}: no decision for {', '.join(missing)}; the "
                                   f"filter decides every indicator in order, so the log is "
                                   f"incomplete")
    return result


def verify(path, head=None):
    """Read and check the log at path. head: a head hash the patient kept, if any.

    Returns a Result; result.ok is True only if the chain is intact, every
    bound, cost and amount spent matches its recomputed value, no release
    goes over the limit, every denial really would have, each recipient has
    exactly one decision per indicator in filter order, and every recipient
    got the same value of an indicator.
    """
    try:
        records = ledger.read(path)
    except ledger.LedgerError as error:
        return Result(0, [str(error)], None)
    return verify_records(records, head)


def released_values(records):
    """{recipient: {indicator: value}} of the release records, in log order."""
    shared = {}
    for record in records[1:]:
        if record["kind"] == "release":
            data = record["data"]
            shared.setdefault(data["recipient"], {})[data["indicator"]] = data["value"]
    return shared
