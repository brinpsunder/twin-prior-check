"""Check a twin's log: the hash chain and every logged number.

Definition: docs/method.md §2

verify reads only the log and never calls twin.py. It rebuilds the twin
models from the parameters in the setup record and recomputes each bound,
cost and running amount spent per recipient with the same functions the twin
uses (leakage.bound, budget). So it catches an edited or inconsistent log,
but not an error in the bound formula itself. Fail closed: a record that
cannot be checked is a problem, and an empty log is never OK.
"""
import math
from dataclasses import dataclass, field

from twinprior import budget, config, features, leakage, ledger, models, text

SCHEMA = "twinprior-log"  # written in the setup record by twin.share
VERSION = 1
TOLERANCE = 1e-9  # bits; logged and recomputed numbers may differ by at most this

RELEASE_FIELDS = ("recipient", "indicator", "value", "bound", "cost", "spent")
DENIED_FIELDS = ("recipient", "indicator", "bound_if_released", "spent")


@dataclass
class Result:
    """Outcome of verify: no problems means the log checks out.

    Once the setup record could be read, the result also says what was
    checked: the patient's cell, the limit, the filter order and, per
    recipient, the released indicators and the recomputed REP = eps_A(S; a).
    """
    records: int
    problems: list = field(default_factory=list)
    head: str = ledger.GENESIS
    cell: dict = None
    limit: float = None
    order: tuple = None
    recipients: dict = field(default_factory=dict)  # {name: {"released": [...], "REP": bits}}

    @property
    def ok(self):
        return not self.problems


def _number(value):
    """True for a finite JSON number (not a bool); False for an int too big for a float."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


SETUP_FIELDS = {"schema", "version", "patient", "limit_bits", "order", "recipients",
                "twin_models"}
MODEL_FIELDS = {"knowledge", "released", "columns", "params", "n"}


def _twin_bank(data, order):
    """The 8 twin models of a setup record as a ModelBank; ValueError if anything is off."""
    if not isinstance(data, dict) or set(data) != {"outcome", "models"}:
        raise ValueError("twin_models must hold exactly outcome and models")
    if data["outcome"] != "diabetes":
        raise ValueError(f"twin models are for {data['outcome']!r}, not 'diabetes'")
    items = data["models"]
    wanted = {models.ModelBank.key(leakage.TWIN, released) for released in models.subsets(order)}
    if not isinstance(items, list):
        raise ValueError("twin models are not a list")
    found = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != MODEL_FIELDS:
            raise ValueError(f"a twin model must have exactly the fields {sorted(MODEL_FIELDS)}")
        released = item["released"]
        if (item["knowledge"] != list(leakage.TWIN) or not isinstance(released, list)
                or not all(isinstance(name, str) for name in released)
                or released != list(features.released_key(set(released)))
                or not set(released) <= set(order)):
            raise ValueError(f"unexpected twin model for knowledge {item['knowledge']!r}, "
                             f"released {released!r}; the twin assumes only age and sex")
        key = models.ModelBank.key(leakage.TWIN, released)
        if key in found:
            raise ValueError(f"twin model for {released} appears twice")
        if item["columns"] != features.columns(leakage.TWIN, released):
            raise ValueError(f"twin model {released} has unexpected columns")
        params = item["params"]
        if (not isinstance(params, list) or len(params) != len(item["columns"])
                or not all(_number(b) for b in params)):
            raise ValueError(f"twin model {released} needs one finite number per column")
        if item["n"] is not None and (type(item["n"]) is not int or not _number(item["n"])
                                      or item["n"] < 0):
            raise ValueError(f"twin model {released} has a bad n {item['n']!r}")
        found[key] = models.LogitModel(item["columns"], params, item["n"])
    if set(found) != wanted:
        missing = [list(key[1]) for key in sorted(wanted - set(found))]
        raise ValueError(f"setup lacks the twin models for {missing}")
    return models.ModelBank(found, data["outcome"])


def setup_bank(setup):
    """Cell facts, the twin ModelBank, limit, order and recipients from a setup record.

    The setup must hold exactly the expected fields. Raises ValueError with a
    readable message if it cannot be used.
    """
    if not isinstance(setup, dict):
        raise ValueError("setup data is not an object")
    if setup.get("schema") != SCHEMA or setup.get("version") != VERSION:
        raise ValueError(f"unknown schema {setup.get('schema')!r} version {setup.get('version')!r}")
    if set(setup) != SETUP_FIELDS:
        raise ValueError(f"setup has fields {sorted(setup)}, expected {sorted(SETUP_FIELDS)}")
    patient = setup["patient"]
    if not isinstance(patient, dict) or set(patient) != {"age_band", "sex"}:
        raise ValueError("setup must give the patient's age band and sex, and nothing else")
    band, sex = patient["age_band"], patient["sex"]
    if (not isinstance(band, list) or not all(type(age) is int for age in band)
            or tuple(band) not in config.AGE_BANDS
            or type(sex) is not int or sex not in (0, 1)):
        raise ValueError(f"bad age band or sex {patient!r}")
    facts = {"age": band[0], "sex": sex}  # the lowest age of the band stands for the cell
    limit = setup["limit_bits"]
    if not _number(limit) or limit < 0:
        raise ValueError(f"bad limit {limit!r}")
    order = setup["order"]
    if (not isinstance(order, list) or not all(isinstance(n, str) for n in order)
            or sorted(order) != sorted(config.INDICATORS)):
        raise ValueError(f"bad filter order {order!r}: it must hold each of "
                         f"{', '.join(config.INDICATORS)} once")
    recipients = setup["recipients"]
    if (not isinstance(recipients, list) or not recipients
            or not all(isinstance(r, str) for r in recipients)
            or len(set(recipients)) != len(recipients)):
        raise ValueError(f"bad recipients {recipients!r}")
    bank = _twin_bank(setup["twin_models"], order)
    return facts, bank, float(limit), tuple(order), tuple(recipients)


def _fmt(value):
    return f"{value:.4g}" if _number(value) else repr(value)


def _check_decision(record, where, facts, bank, limit, order, states, shared):
    """Recompute one release or denied record; return a list of problems.

    shared: {indicator: (value, line, recipient)} of the first release of
    each indicator, so every recipient must get the same value of it.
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
    line, where = where, f"{where}: {recipient} {name}"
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
            value, first, other = shared[name]
            problems.append(f"{line}: {name} is {data['value']} here but {value} on {first} "
                            f"({other})")
        else:
            shared.setdefault(name, (data["value"], line, recipient))
        if abs(data["bound"] - total) > TOLERANCE:
            problems.append(f"{where}: logged bound {_fmt(data['bound'])} bits, "
                            f"recomputed {_fmt(total)} bits")
        if account.allows(total):
            cost = account.charge_to(total)
        else:
            problems.append(f"{where}: release goes over the limit: bound {_fmt(total)} bits, "
                            f"spent before {_fmt(account.spent)}, limit {_fmt(limit)}")
            cost = max(0.0, total - account.spent)
            account.spent = max(account.spent, total)
        if abs(data["cost"] - cost) > TOLERANCE:
            problems.append(f"{where}: logged cost {_fmt(data['cost'])} bits, "
                            f"recomputed {_fmt(cost)} bits")
        if data["spent"] > limit:
            problems.append(f"{where}: logged spent {_fmt(data['spent'])} bits "
                            f"is over the limit {_fmt(limit)}")
        state["released"].append(name)
    else:
        if abs(data["bound_if_released"] - total) > TOLERANCE:
            problems.append(f"{where}: logged bound if released {_fmt(data['bound_if_released'])}"
                            f" bits, recomputed {_fmt(total)} bits")
        if account.allows(total):
            problems.append(f"{where}: denied, but bound {_fmt(total)} bits fits the limit "
                            f"{_fmt(limit)} (spent {_fmt(account.spent)})")
    if abs(data["spent"] - account.spent) > TOLERANCE:
        problems.append(f"{where}: logged spent {_fmt(data['spent'])} bits, "
                        f"recomputed {_fmt(account.spent)} bits")
    return problems


def verify_records(records, head=None, agreed_limit=None):
    """Check records already read from a log; returns a Result.

    agreed_limit: the limit in bits the patient agreed to, if any; a log
    with another limit is a problem.
    """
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
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        result.problems.append(f"line 1: {error}")
        return result
    result.cell, result.limit, result.order = first["data"]["patient"], limit, order
    if agreed_limit is not None and limit != agreed_limit:
        result.problems.append(f"line 1: the log's limit is {text.bits(limit)}, but the agreed "
                               f"limit is {text.bits(agreed_limit)}")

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
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            result.problems.append(f"{where}: cannot recompute ({error!r})")
    for recipient, state in states.items():
        missing = order[state["position"] + 1:]
        if missing:
            result.problems.append(f"{recipient}: no decision for {', '.join(missing)}; the "
                                   f"filter decides every indicator in order, so the log is "
                                   f"incomplete")
        try:
            rep = leakage.bound(bank, facts, state["released"])
        except (KeyError, ValueError) as error:
            result.problems.append(f"{recipient}: cannot recompute REP ({error!r})")
            rep = None
        result.recipients[recipient] = {"released": list(state["released"]), "REP": rep}
    return result


def verify(path, head=None, agreed_limit=None):
    """Read and check the log at path.

    head: a head hash the patient kept, if any. agreed_limit: the limit in
    bits the patient agreed to, if any.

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
    return verify_records(records, head, agreed_limit)


def describe(result, width=text.WIDTH):
    """Plain lines saying what an OK result checked (cell, limit, order, REP per recipient).

    Recipients with the same releases and REP share one line that names them all.
    """
    low, high = result.cell["age_band"]
    sex = "women" if result.cell["sex"] == 1 else "men"
    if result.order == config.INDICATORS:
        note = "the default order of docs/method.md §2"
    else:
        note = f"not the default order of docs/method.md §2: {', '.join(config.INDICATORS)}"
    lines = [*text.wrap(f"patient cell: {sex} aged {low}-{high} (the log does not hold the "
                        "exact age)", width),
             f"limit: {text.bits(result.limit)}",
             *text.wrap(f"order: {', '.join(result.order)} ({note})", width)]
    groups = {}
    for name, item in result.recipients.items():
        groups.setdefault((tuple(item["released"]), item["REP"]), []).append(name)
    for (released, rep), names in groups.items():
        lines += text.wrap(f"{', '.join(names)}: released {', '.join(released) or 'nothing'}; "
                           f"REP {rep:.2f} bits", width, indent="  ")
    return lines


def report(result, width=text.WIDTH):
    """What verify prints: OK with what was checked and the head, or FAILED with the problems."""
    if result.ok:
        return ([f"OK: {result.records} records, chain intact, all bounds recomputed"]
                + describe(result, width) + [f"head: {result.head}"])
    count = len(result.problems)
    lines = [f"FAILED: {count} problem{'' if count == 1 else 's'}"]
    for problem in result.problems:
        lines += text.wrap(problem, width, indent="  ")
    return lines


def released_values(records):
    """{recipient: {indicator: value}} of the release records, in log order."""
    shared = {}
    for record in records[1:]:
        if record["kind"] == "release":
            data = record["data"]
            shared.setdefault(data["recipient"], {})[data["indicator"]] = data["value"]
    return shared
