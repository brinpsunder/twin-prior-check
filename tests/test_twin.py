import math
import tempfile
import unittest
from pathlib import Path

from tests.fake_data import hand_bank
from twinprior import config, leakage, ledger, models, twin

INDICATORS = config.INDICATORS
YOUNG = {"age": 35, "sex": 1, "bmi_over_30": 1, "high_bp": 0, "high_chol": 1}
OLD = {"age": 72, "sex": 0, "bmi_over_30": 0, "high_bp": 1, "high_chol": 1}

# Young: bmi 0.8, bp 0.45, chol -0.3 bits; old: bmi 0.3, bp 0.45, chol 0.4.
BANK = hand_bank({"bmi_over_30": 0.8, "high_bp": 0.45, "high_chol": -0.3},
                 {"bmi_over_30": 0.3, "high_bp": 0.45, "high_chol": 0.4})


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


class ShareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "log.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def share(self, patient=YOUNG, **kwargs):
        return twin.share(BANK, patient, self.path, clock=ledger.fixed_clock(), **kwargs)

    def test_setup_record(self):
        self.share()
        records = ledger.read(self.path)
        self.assertEqual(ledger.check_chain(records), [])
        setup = records[0]
        self.assertEqual(setup["kind"], "setup")
        data = setup["data"]
        self.assertEqual((data["schema"], data["version"]), (twin.SCHEMA, twin.VERSION))
        self.assertEqual(data["patient"], {"age": 35.0, "sex": 1})  # nothing else
        self.assertEqual(data["limit_bits"], config.DEFAULT_LIMIT_BITS)
        self.assertEqual(data["order"], list(INDICATORS))
        self.assertEqual(data["recipients"], list(config.RECIPIENTS))
        logged = data["twin_models"]["models"]
        self.assertEqual(len(logged), 8)
        self.assertTrue(all(item["knowledge"] == ["age", "sex"] for item in logged))
        rebuilt = models.ModelBank.from_dict(data["twin_models"])
        for released in models.subsets(INDICATORS):
            self.assertEqual(list(rebuilt.model(leakage.TWIN, released).params),
                             list(BANK.model(leakage.TWIN, released).params))

    def test_decisions_per_recipient(self):
        self.share()
        records = ledger.read(self.path)
        self.assertEqual(len(records), 1 + 3 * len(config.RECIPIENTS))
        for k, recipient in enumerate(config.RECIPIENTS):
            bmi, bp, chol = records[1 + 3 * k: 4 + 3 * k]
            self.assertEqual([r["kind"] for r in (bmi, bp, chol)], ["release", "denied", "release"])
            self.assertEqual(set(bmi["data"]), {"recipient", "indicator", "value", "bound",
                                                "cost", "spent"})
            self.assertEqual(set(bp["data"]), {"recipient", "indicator", "bound_if_released",
                                               "spent"})  # a denied value is never logged
            self.assertEqual(bmi["data"]["recipient"], recipient)
            self.assertEqual((bmi["data"]["value"], chol["data"]["value"]), (1, 1))
            self.assertAlmostEqual(bmi["data"]["bound"], 0.8, places=12)
            self.assertAlmostEqual(bmi["data"]["cost"], 0.8, places=12)
            self.assertAlmostEqual(bp["data"]["bound_if_released"], 1.25, places=12)
            self.assertAlmostEqual(bp["data"]["spent"], 0.8, places=12)
            self.assertAlmostEqual(chol["data"]["bound"], 0.8, places=12)  # {bmi, chol}
            self.assertEqual(chol["data"]["cost"], 0.0)

    def test_summary(self):
        out = self.share(OLD)
        self.assertEqual(out["head"], ledger.read(self.path)[-1]["hash"])
        for s in out["recipients"]:
            # old: bmi 0.3, bmi + bp 0.75, all three 1.15 > 1 withheld
            self.assertEqual(s["released"], ["bmi_over_30", "high_bp"])
            self.assertEqual(s["values"], {"bmi_over_30": 0, "high_bp": 1})
            self.assertAlmostEqual(s["REP"], 0.75, places=12)
            self.assertAlmostEqual(s["p_cell"], sigmoid(-2.0), places=15)
            self.assertAlmostEqual(s["p_max"], leakage.max_probability(sigmoid(-2.0), s["REP"]))
        text = twin.format_summary(out["recipients"])
        self.assertIn("insurer: shared bmi_over_30, high_bp; reported bound 0.75 bits", text)

    def test_limit_and_recipients(self):
        out = self.share(limit_bits=0.5, recipients=("insurer",))
        self.assertEqual([s["recipient"] for s in out["recipients"]], ["insurer"])
        # young at 0.5: bmi 0.8 withheld; bp 0.45; bp + chol 0.45
        self.assertEqual(out["recipients"][0]["released"], ["high_bp", "high_chol"])
        self.assertEqual(len(ledger.read(self.path)), 4)

    def test_same_head_with_fixed_clock(self):
        head = self.share()["head"]
        other = Path(self.tmp.name) / "other.jsonl"
        again = twin.share(BANK, YOUNG, other, clock=ledger.fixed_clock())["head"]
        self.assertEqual(head, again)

    def test_missing_inputs_write_nothing(self):
        bad = [{**YOUNG, "age": float("nan")}, {**YOUNG, "sex": None},
               {k: v for k, v in YOUNG.items() if k != "age"}, {**YOUNG, "sex": 2},
               {**YOUNG, "high_bp": float("nan")}, {**YOUNG, "high_chol": None},
               {**YOUNG, "bmi_over_30": 0.5}, {**YOUNG, "age": 15}]
        for patient in bad:
            with self.assertRaises(ValueError, msg=patient):
                self.share(patient)
            self.assertFalse(self.path.exists())
        for kwargs in ({"limit_bits": float("nan")}, {"limit_bits": -1},
                       {"order": ("bmi_over_30", "bmi_over_30")}, {"order": ("weight",)},
                       {"recipients": ("insurer", "insurer")}):
            with self.assertRaises(ValueError, msg=kwargs):
                self.share(**kwargs)
            self.assertFalse(self.path.exists())

    def test_refuses_existing_log(self):
        self.share()
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.share()
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
