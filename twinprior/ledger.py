"""Append-only, hash-chained log of a health twin's release decisions.

Every decision is one line of a JSON Lines file::

    {"data": {...}, "hash": "...", "kind": "release", "prev": "...",
     "seq": 3, "time": "2026-01-01T00:00:03+00:00"}

``kind`` is one of ``setup``, ``release`` or ``denied``. The first record
(``seq`` 0) must be a ``setup`` record and its ``prev`` is the genesis value
of 64 zeros. Every later record stores the ``hash`` of the record before it
in ``prev``. ``hash`` is the SHA-256 (hex) of the canonical JSON of the
other five fields. ``check_chain`` reports a record that was changed,
inserted, reordered or deleted from the middle of the log.

The log is tamper-EVIDENT, not tamper-proof. ``check_chain`` cannot see
two kinds of tampering, because what is left is still a valid chain:
records removed from the end (up to emptying the file), and a whole chain
rewritten with recomputed hashes. Both are only caught by ``check_head``
against a head hash the patient kept from earlier.

Canonical JSON is ``json.dumps(..., sort_keys=True, separators=(",", ":"),
ensure_ascii=False, allow_nan=False)`` encoded as UTF-8. NaN and infinity
are rejected. Floats are written with Python's shortest round-trip
representation, so a float read back from the file is bit-for-bit the same
value and hashes the same. A verifier written in another language must
reproduce this exact text (key order, separators, float formatting such as
``1e-07`` and ``1.0``) to recompute the hashes. Every line in the file must
be exactly the canonical JSON of its record; ``read`` rejects anything else
(duplicate keys, extra spaces, escaped characters, CRLF line ends).

The writer assumes it is the only process appending to the file.
"""

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

GENESIS = "0" * 64
SCHEMA = "twinprior-log"  # the schema and version of the setup record that twin.share writes
VERSION = 1
KINDS = ("setup", "release", "denied")
FIELDS = ("seq", "kind", "time", "prev", "data", "hash")


class LedgerError(ValueError):
    """The log file cannot be read or must not be appended to."""


def canonical(value):
    """Return the canonical JSON text of ``value`` (see module docstring)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def record_hash(record):
    """Return the SHA-256 hex digest of a record without its ``hash`` field."""
    body = {field: record[field] for field in FIELDS if field != "hash"}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def utc_now():
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fixed_clock(start="2026-01-01T00:00:00+00:00", step_seconds=1):
    """Return a clock that yields ``start``, ``start + step``, ... as ISO strings.

    Use it instead of ``utc_now`` when a run must give the same head hash
    every time. ``step_seconds`` must be a whole number, so the times have
    the same form as those of ``utc_now``.
    """
    if type(step_seconds) is not int:
        raise TypeError("step_seconds must be an int")
    current = datetime.fromisoformat(start)
    step = timedelta(seconds=step_seconds)

    def clock():
        nonlocal current
        now = current
        current += step
        return now.isoformat(timespec="seconds")

    return clock


def read(path):
    """Read a log file and return its records as a list of dicts.

    A missing file is an empty log. Raises ``LedgerError`` for a line that
    is not valid JSON (for example empty, or cut short by a crash), is not a
    JSON object, or is not exactly the canonical JSON of what it contains.
    The last check rejects duplicate keys, other spacing or escaping, CRLF
    line ends, NaN, and numbers that overflow to infinity such as ``1e999``.
    """
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8", newline="") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.rstrip("\n")
            try:
                record = json.loads(text)
            except ValueError as error:
                raise LedgerError(f"line {number}: not valid JSON ({error})")
            if not isinstance(record, dict):
                raise LedgerError(f"line {number}: not a JSON object")
            try:
                same = text == canonical(record)
            except ValueError:
                same = False
            if not same:
                raise LedgerError(f"line {number}: not in canonical JSON form")
            records.append(record)
    return records


def check_chain(records):
    """Return a list of problems with the chain; an empty list means it is intact.

    Problems are reported per line (line = position in the file, from 1).
    An empty log has no problems; use ``check_head`` to notice that records
    were removed.
    """
    problems = []
    expected_prev = GENESIS
    for index, record in enumerate(records):
        where = f"line {index + 1}"
        if not isinstance(record, dict):
            problems.append(f"{where}: not a JSON object")
            expected_prev = None
            continue
        missing = [field for field in FIELDS if field not in record]
        if missing:
            problems.append(f"{where}: missing fields {', '.join(missing)}")
            expected_prev = record.get("hash")
            continue
        extra = sorted(set(record) - set(FIELDS))
        if extra:
            problems.append(f"{where}: unexpected fields {', '.join(extra)}")
        if type(record["seq"]) is not int or record["seq"] != index:
            problems.append(f"{where}: seq is {record['seq']!r}, expected {index}")
        if record["kind"] not in KINDS:
            problems.append(f"{where}: unknown kind {record['kind']!r}")
        if index == 0 and record["kind"] != "setup":
            problems.append(f"{where}: first record is {record['kind']!r}, not 'setup'")
        if index > 0 and record["kind"] == "setup":
            problems.append(f"{where}: 'setup' is only allowed as the first record")
        if record["prev"] != expected_prev:
            problems.append(f"{where}: prev does not match the hash of the record before")
        try:
            computed = record_hash(record)
        except (TypeError, ValueError) as error:
            problems.append(f"{where}: cannot hash record ({error})")
        else:
            if computed != record["hash"]:
                problems.append(f"{where}: stored hash does not match its contents")
        expected_prev = record["hash"]
    return problems


def check_head(records, expected_head):
    """Compare the log's last hash with a head hash the patient kept.

    This catches a rewritten chain with recomputed hashes, which
    ``check_chain`` cannot see, and records removed from the end. Returns
    a list of problems; an empty list means the heads match.
    """
    if records and "hash" not in records[-1]:
        return ["the last record has no hash"]
    actual = records[-1]["hash"] if records else GENESIS
    if actual == expected_head:
        return []
    problem = f"head is {actual}, but the kept head is {expected_head}"
    hashes = [record.get("hash") for record in records]
    if expected_head in hashes:
        later = len(hashes) - 1 - hashes.index(expected_head)
        problem += f"; the kept head is found earlier, {later} records follow it"
    else:
        problem += "; the kept head is not in the log"
    return [problem]


class Ledger:
    """Writer that appends records to a log file and keeps the chain.

    Opening an existing file reads and checks its whole chain first and
    raises ``LedgerError`` if it is broken, so nothing is ever appended to
    a damaged log. A non-empty file must end with a newline, otherwise the
    next record would be glued onto the last line. New records continue
    from the last ``seq`` and hash.
    """

    def __init__(self, path, clock=utc_now):
        self.path = Path(path)
        self.clock = clock
        if self.path.exists():
            content = self.path.read_bytes()
            if content and not content.endswith(b"\n"):
                raise LedgerError(
                    f"refusing to append to {self.path}: the last line has no newline"
                )
        records = read(self.path)
        problems = check_chain(records)
        if problems:
            raise LedgerError(
                f"refusing to append to broken log {self.path}: " + "; ".join(problems)
            )
        self._next_seq = len(records)
        self._head = records[-1]["hash"] if records else GENESIS

    def head(self):
        """Return the hash of the last record, or the genesis value if empty."""
        return self._head

    def append(self, kind, data):
        """Append one record and return it as written.

        ``kind`` must be one of ``KINDS``; the first record must be ``setup``
        and no later record may be. ``data`` must be a JSON object (dict); it
        is stored in its JSON form, so the returned record equals what
        ``read`` gives back. A rejected record does not use a clock tick.
        """
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
        if self._next_seq == 0 and kind != "setup":
            raise ValueError(f"the first record must be 'setup', not {kind!r}")
        if self._next_seq > 0 and kind == "setup":
            raise ValueError("'setup' is only allowed as the first record")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        stored = json.loads(canonical(data))
        record = {
            "seq": self._next_seq,
            "kind": kind,
            "time": self.clock(),
            "prev": self._head,
            "data": stored,
        }
        record["hash"] = record_hash(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            handle.write(canonical(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._next_seq += 1
        self._head = record["hash"]
        return record
