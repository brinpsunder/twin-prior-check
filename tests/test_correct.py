import json
import math
import tempfile
import unittest
from pathlib import Path

from tests.fake_data import fake_frame, hand_bank
from twinprior import config, correct, leakage, ledger, models, twin

YOUNG = {"age": 35, "sex": 1, "bmi_over_30": 1, "high_bp": 0, "high_chol": 0}

# Twin, young: bmi 0.8, bp 0.45, chol -0.3 bits. The rich models add
# income low +0.5 bit and pills +1 bit, so KNOW = 1.5 for low income and pills.
BANK = hand_bank({"bmi_over_30": 0.8, "high_bp": 0.45, "high_chol": -0.3},
                 rich_bits={"income_low": 0.5, "bp_pills": 1.0})


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


class HandCorrectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "log.jsonl"
        self.head = twin.share(BANK, YOUNG, self.path, clock=ledger.fixed_clock())["head"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_exact_numbers(self):
        rows = correct.correct(self.path, BANK, "low", 1, ["insurer"], self.head)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        # released {bmi = 1, chol = 0}: rep = REP = 0.8, REL = 0.8, KNOW = 1.5
        self.assertEqual(row["values"], {"bmi_over_30": 1, "high_chol": 0})
        expected = {"REP": 0.8, "rep": 0.8, "know": 1.5, "rel": 0.8, "tot": 2.3,
                    "delta": 1.5, "factor": 2 ** 1.5, "part_b": 0.0, "slack": 0.0,
                    "bound_rich": 0.8}
        for key, value in expected.items():
            self.assertAlmostEqual(row[key], value, places=12, msg=key)
        self.assertAlmostEqual(row["p_twin_max"], leakage.max_probability(sigmoid(-2), 0.8))
        self.assertAlmostEqual(row["p_informed"], sigmoid(-2 + 2.3 * math.log(2)), places=12)
        line = correct.explain(row)
        self.assertIn("insurer: under the model, a recipient who knows the patient has low "
                      "income and takes blood-pressure pills has odds 2.83x the largest odds the "
                      "twin's bound allows "
                      "(model estimate of what it could infer: 40.0% chance of diabetes; the "
                      "twin's bound allows at most 19.1%)", line)
        self.assertNotIn("your chance", line)

    def test_no_extra_knowledge_changes_nothing(self):
        for row in correct.correct(self.path, BANK, "high", 0):
            self.assertAlmostEqual(row["know"], 0.0, places=12)
            self.assertAlmostEqual(row["delta"], 0.0, places=12)
            self.assertAlmostEqual(row["p_informed"], row["p_twin_max"], places=12)
            self.assertIn("a recipient who knows the patient has high income and does not "
                          "take blood-pressure pills stays within the twin's bound (one-sided",
                          correct.explain(row))

    def test_all_recipients_and_table(self):
        rows = correct.correct(self.path, BANK, "middle", 1)
        self.assertEqual([r["recipient"] for r in rows], list(config.RECIPIENTS))
        table = correct.format_table(rows)
        self.assertIn("released to insurer: bmi_over_30=1, high_chol=0", table)
        self.assertTrue(all(len(line) <= 88 for line in table.split("\n")), msg=table)
        flat = " ".join(table.split())  # wrapped lines joined back
        for recipient in config.RECIPIENTS:
            self.assertIn(f"{recipient}: under the model", flat)
        self.assertIn("(not this patient's actual risk)", flat)

    def test_matches_decompose(self):
        person = {**YOUNG, "income_group": "low", "bp_pills": 1}
        expected = leakage.decompose(BANK, person, ("bmi_over_30", "high_chol"))
        row = correct.correct(self.path, BANK, "low", 1, ["health_app"])[0]
        for key, value in expected.items():
            self.assertEqual(row[key], value, msg=key)

    def test_refuses_bad_input(self):
        for income, pills in (("poor", 1), (None, 1), ("low", 2), ("low", None),
                              ("low", float("nan")), ("low", True)):
            with self.assertRaises(ValueError, msg=(income, pills)):
                correct.correct(self.path, BANK, income, pills)
        with self.assertRaises(ValueError):
            correct.correct(self.path, BANK, "low", 1, ["neighbour"])

    def test_refuses_log_that_does_not_verify(self):
        records = ledger.read(self.path)
        records[1]["data"]["bound"] = 0.1
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            for record in records:
                handle.write(ledger.canonical(record) + "\n")
        with self.assertRaisesRegex(ValueError, "does not verify"):
            correct.correct(self.path, BANK, "low", 1)

    def test_refuses_wrong_head(self):
        with self.assertRaisesRegex(ValueError, "does not verify"):
            correct.correct(self.path, BANK, "low", 1, head="0" * 64)

    def test_refuses_other_limit(self):
        self.assertEqual(len(correct.correct(self.path, BANK, "low", 1, agreed_limit=1.0)), 3)
        with self.assertRaisesRegex(ValueError, "the agreed limit is 0.5 bits"):
            correct.correct(self.path, BANK, "low", 1, agreed_limit=0.5)

    def test_refuses_other_twin(self):
        other = hand_bank({"bmi_over_30": 0.7, "high_bp": 0.45, "high_chol": -0.3})
        with self.assertRaisesRegex(ValueError, "differs from the one in the log"):
            correct.correct(self.path, other, "low", 1)

    def test_refuses_bank_without_rich_models(self):
        twin_only = models.ModelBank({key: model for key, model in BANK.models.items()
                                      if key[0] == leakage.TWIN})
        with self.assertRaisesRegex(ValueError, "lacks a rich model"):
            correct.correct(self.path, twin_only, "low", 1)

    def test_load_bank_round_trip(self):
        path = Path(self.tmp.name) / "models.json"
        path.write_text(json.dumps(BANK.to_dict()), encoding="utf-8")
        rows = correct.correct(self.path, correct.load_bank(path), "low", 1)
        self.assertAlmostEqual(rows[0]["delta"], 1.5, places=12)


class FittedCorrectTest(unittest.TestCase):
    """End to end on a bank fitted to fake people: share, then correct."""

    @classmethod
    def setUpClass(cls):
        frame = fake_frame(n=1500, seed=1)
        cls.bank = models.fit_bank(frame, [leakage.TWIN, leakage.RICH], config.INDICATORS)
        cls.people = frame.dropna().iloc[::150].to_dict("records")

    def test_split_and_decompose(self):
        with tempfile.TemporaryDirectory() as tmp:
            for k, person in enumerate(self.people):
                path = Path(tmp) / f"{k}.jsonl"
                twin.share(self.bank, person, path)
                rows = correct.correct(path, self.bank, person["income_group"],
                                       int(person["bp_pills"]))
                for row in rows:
                    released = tuple(row["values"])
                    self.assertEqual(row["values"], {n: int(person[n]) for n in released})
                    self.assertAlmostEqual(row["delta"],
                                           row["know"] + row["part_b"] + row["slack"], places=12)
                    self.assertLessEqual(row["slack"], 1e-12)
                    expected = leakage.decompose(self.bank, person, released)
                    for key, value in expected.items():
                        self.assertAlmostEqual(row[key], value, places=12, msg=key)


if __name__ == "__main__":
    unittest.main()
