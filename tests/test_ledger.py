import json
import math
import tempfile
import unittest
from pathlib import Path

from twinprior.ledger import (
    GENESIS,
    Ledger,
    LedgerError,
    canonical,
    check_chain,
    check_head,
    fixed_clock,
    read,
    record_hash,
)

SETUP = {"patient": "P001", "indicators": ["diabetes", "smoker"], "epsilon": 0.5}
RELEASES = [
    ("release", {"recipient": "insurer", "indicator": "smoker", "value": True,
                 "bound": 0.1 + 0.2}),
    ("denied", {"recipient": "family", "indicator": "diabetes", "reason": "budget"}),
    ("release", {"recipient": "app", "indicator": "diabetes", "value": False,
                 "bound": 1e-07}),
]

# Head of the demo log above with fixed_clock(); pinned so that a change in
# the canonical form or the hashing shows up as a failing test.
DEMO_HEAD = "7db8ffd24c604a7dda14bbe8be87476eb45ec4b3007c5e423e121d621384c703"


def write_demo(path):
    ledger = Ledger(path, clock=fixed_clock())
    ledger.append("setup", SETUP)
    for kind, data in RELEASES:
        ledger.append(kind, data)
    return ledger


def write_records(path, records):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        for record in records:
            handle.write(canonical(record) + "\n")


def rehash(records, renumber=True):
    """Rewrite a chain from scratch with recomputed hashes, like an attacker."""
    prev = GENESIS
    for seq, record in enumerate(records):
        if renumber:
            record["seq"] = seq
        record["prev"] = prev
        record["hash"] = record_hash(record)
        prev = record["hash"]
    return records


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "log.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def demo(self):
        ledger = write_demo(self.path)
        return ledger, read(self.path)

    def test_round_trip(self):
        ledger, records = self.demo()
        self.assertEqual(len(records), 4)
        self.assertEqual(check_chain(records), [])
        self.assertEqual(check_head(records, ledger.head()), [])
        self.assertEqual(records[0]["prev"], GENESIS)
        self.assertEqual([r["seq"] for r in records], [0, 1, 2, 3])
        self.assertEqual(records[0]["data"], SETUP)
        self.assertEqual(records[1]["data"]["bound"], 0.1 + 0.2)
        self.assertEqual(records[3]["data"]["bound"], 1e-07)

    def test_append_returns_record_as_read_back(self):
        ledger = Ledger(self.path, clock=fixed_clock())
        written = ledger.append("setup", {"pair": (1, 2)})
        self.assertEqual(read(self.path), [written])

    def test_deterministic_head_with_fixed_clock(self):
        first = write_demo(self.path).head()
        other = Path(self.tmp.name) / "other.jsonl"
        second = write_demo(other).head()
        self.assertEqual(first, second)
        self.assertEqual(self.path.read_bytes(), other.read_bytes())
        self.assertEqual(first, DEMO_HEAD)

    def test_fixed_clock_times(self):
        clock = fixed_clock("2026-01-01T00:00:00+00:00", step_seconds=2)
        self.assertEqual(clock(), "2026-01-01T00:00:00+00:00")
        self.assertEqual(clock(), "2026-01-01T00:00:02+00:00")

    def test_empty_ledger_head_is_genesis(self):
        self.assertEqual(Ledger(self.path).head(), GENESIS)
        self.assertEqual(read(self.path), [])

    def test_changed_value_detected(self):
        _, records = self.demo()
        records[1]["data"]["value"] = False
        problems = check_chain(records)
        self.assertEqual(len(problems), 1)
        self.assertIn("line 2", problems[0])
        self.assertIn("hash", problems[0])

    def test_changed_setup_detected(self):
        _, records = self.demo()
        records[0]["data"]["epsilon"] = 5.0
        problems = check_chain(records)
        self.assertTrue(problems)
        self.assertIn("line 1", problems[0])

    def test_deleted_record_detected(self):
        _, records = self.demo()
        del records[2]
        problems = check_chain(records)
        self.assertTrue(any("seq" in p for p in problems))
        self.assertTrue(any("prev" in p for p in problems))

    def test_deleted_last_record_caught_by_head(self):
        ledger, records = self.demo()
        records.pop()
        self.assertEqual(check_chain(records), [])
        self.assertTrue(check_head(records, ledger.head()))

    def test_reordered_records_detected(self):
        _, records = self.demo()
        records[1], records[2] = records[2], records[1]
        problems = check_chain(records)
        self.assertTrue(any("seq" in p for p in problems))
        self.assertTrue(any("prev" in p for p in problems))

    def test_inserted_record_detected(self):
        _, records = self.demo()
        fake = {"seq": 2, "kind": "release", "time": records[1]["time"],
                "prev": records[1]["hash"],
                "data": {"recipient": "insurer", "value": False}}
        fake["hash"] = record_hash(fake)
        records.insert(2, fake)
        problems = check_chain(records)
        self.assertFalse(any(p.startswith("line 3:") for p in problems))
        self.assertIn("line 4: seq is 2, expected 3", problems)
        self.assertIn("line 4: prev does not match the hash of the record before",
                      problems)

    def test_extra_field_detected(self):
        _, records = self.demo()
        records[1]["note"] = "not covered by the hash"
        self.assertEqual(check_chain(records), ["line 2: unexpected fields note"])

    def test_seq_must_be_int(self):
        _, records = self.demo()
        records[1]["seq"] = True
        records[2]["seq"] = 2.0
        problems = check_chain(rehash(records, renumber=False))
        self.assertEqual(problems, ["line 2: seq is True, expected 1",
                                    "line 3: seq is 2.0, expected 2"])

    def test_second_setup_rejected(self):
        ledger, records = self.demo()
        records[2]["kind"] = "setup"
        problems = check_chain(rehash(records))
        self.assertEqual(problems,
                         ["line 3: 'setup' is only allowed as the first record"])
        with self.assertRaises(ValueError):
            ledger.append("setup", SETUP)

    def test_unknown_kind_and_missing_fields_detected(self):
        _, records = self.demo()
        records[1]["kind"] = "leak"
        del records[2]["time"]
        problems = check_chain(records)
        self.assertTrue(any("unknown kind" in p for p in problems))
        self.assertTrue(any("missing fields time" in p for p in problems))

    def test_first_record_must_be_setup(self):
        _, records = self.demo()
        rewritten = rehash(records[1:])
        problems = check_chain(rewritten)
        self.assertEqual(len(problems), 1)
        self.assertIn("not 'setup'", problems[0])
        with self.assertRaises(ValueError):
            Ledger(Path(self.tmp.name) / "new.jsonl").append("release", {})

    def test_rewritten_chain_caught_only_by_head(self):
        ledger, records = self.demo()
        kept_head = ledger.head()
        records[1]["data"]["value"] = False
        rewritten = rehash(records)
        self.assertEqual(check_chain(rewritten), [])
        problems = check_head(rewritten, kept_head)
        self.assertEqual(len(problems), 1)
        self.assertIn("not in the log", problems[0])

    def test_check_head_reports_records_after_kept_head(self):
        write_demo(self.path)
        records = read(self.path)
        kept_head = records[1]["hash"]
        problems = check_head(records, kept_head)
        self.assertIn("2 records follow it", problems[0])

    def test_refuses_to_append_to_broken_file(self):
        _, records = self.demo()
        records[1]["data"]["value"] = False
        write_records(self.path, records)
        with self.assertRaises(LedgerError):
            Ledger(self.path)

    def test_check_head_without_hash(self):
        ledger, records = self.demo()
        del records[-1]["hash"]
        self.assertEqual(check_head(records, ledger.head()),
                         ["the last record has no hash"])

    def test_refuses_missing_final_newline(self):
        self.demo()
        text = self.path.read_text(encoding="utf-8")
        self.path.write_text(text.rstrip("\n"), encoding="utf-8", newline="")
        self.assertEqual(len(read(self.path)), 4)
        with self.assertRaises(LedgerError):
            Ledger(self.path)

    def replace_line(self, number, new_text):
        lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
        lines[number - 1] = new_text
        self.path.write_text("".join(lines), encoding="utf-8", newline="")

    def test_duplicate_key_rejected(self):
        _, records = self.demo()
        line = canonical(records[1])
        fake = '{"data":{"value":false},' + line[1:] + "\n"
        self.assertEqual(json.loads(fake), records[1])
        self.replace_line(2, fake)
        with self.assertRaises(LedgerError):
            read(self.path)

    def test_reformatted_line_rejected(self):
        _, records = self.demo()
        line = canonical(records[2])
        variants = (
            json.dumps(records[2], sort_keys=True),
            line + "\r",
            line.replace('"family"', '"f\\u0061mily"'),
        )
        for text in variants:
            self.assertEqual(json.loads(text), records[2])
            self.replace_line(3, text + "\n")
            with self.assertRaises(LedgerError):
                read(self.path)

    def test_overflowing_number_rejected(self):
        _, records = self.demo()
        line = canonical(records[3]).replace('"bound":1e-07', '"bound":1e999')
        self.replace_line(4, line + "\n")
        with self.assertRaises(LedgerError):
            read(self.path)

    def test_refuses_truncated_line(self):
        self.demo()
        text = self.path.read_text(encoding="utf-8")
        self.path.write_text(text[:-10], encoding="utf-8", newline="")
        with self.assertRaises(LedgerError):
            Ledger(self.path)

    def test_resume_appending_to_existing_file(self):
        first = Ledger(self.path, clock=fixed_clock())
        first.append("setup", SETUP)
        first.append(*RELEASES[0])
        resumed = Ledger(self.path, clock=fixed_clock("2026-01-01T00:00:02+00:00"))
        self.assertEqual(resumed.head(), first.head())
        for kind, data in RELEASES[1:]:
            record = resumed.append(kind, data)
        self.assertEqual(record["seq"], 3)
        records = read(self.path)
        self.assertEqual(check_chain(records), [])
        self.assertEqual(resumed.head(), DEMO_HEAD)

    def test_nan_rejected(self):
        ledger = Ledger(self.path)
        ledger.append("setup", SETUP)
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                ledger.append("release", {"bound": bad})
        self.assertEqual(len(read(self.path)), 1)

    def test_nan_in_file_rejected(self):
        self.path.write_text('{"seq": NaN}\n', encoding="utf-8", newline="")
        with self.assertRaises(LedgerError):
            read(self.path)

    def test_rejected_append_keeps_clock(self):
        ledger = Ledger(self.path, clock=fixed_clock())
        ledger.append("setup", SETUP)
        with self.assertRaises(ValueError):
            ledger.append("release", {"bound": math.nan})
        record = ledger.append("release", {"bound": 0.5})
        self.assertEqual(record["time"], "2026-01-01T00:00:01+00:00")

    def test_fixed_clock_needs_whole_seconds(self):
        with self.assertRaises(TypeError):
            fixed_clock(step_seconds=0.5)

    def test_unknown_kind_rejected_on_append(self):
        ledger = Ledger(self.path)
        with self.assertRaises(ValueError):
            ledger.append("leak", {})


if __name__ == "__main__":
    unittest.main()
