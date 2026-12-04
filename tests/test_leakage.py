import unittest

import numpy as np

from tests.fake_data import fake_frame, hand_bank
from twinprior import config, leakage, models

TWIN, RICH = leakage.TWIN, leakage.RICH
INDICATORS = config.INDICATORS
YOUNG = {"age": 35, "sex": 1}
OLD = {"age": 72, "sex": 0}


class HelperTest(unittest.TestCase):
    def test_max_probability_ten_percent_one_bit(self):
        self.assertAlmostEqual(leakage.max_probability(0.1, 1.0), 2 / 11, places=15)
        self.assertAlmostEqual(leakage.max_probability(0.3, 0.0), 0.3, places=15)

    def test_bits(self):
        self.assertAlmostEqual(leakage.bits(2 / 11, 0.1), 1.0, places=12)
        self.assertAlmostEqual(leakage.bits(0.1, 2 / 11), -1.0, places=12)
        self.assertAlmostEqual(leakage.lo(0.5), 0.0)
        self.assertAlmostEqual(leakage.odds(0.25), 1 / 3)


class HandBankBoundTest(unittest.TestCase):
    """Exact bounds from a bank with chosen effects in bits."""

    bank = hand_bank({"bmi_over_30": 0.8, "high_bp": 0.5, "high_chol": -0.3},
                     {"bmi_over_30": 0.3, "high_bp": 0.5, "high_chol": 0.4})

    def test_empty_set_is_zero(self):
        self.assertEqual(leakage.bound(self.bank, YOUNG, []), 0.0)

    def test_worst_case_over_all_values(self):
        cases = [
            (YOUNG, ["bmi_over_30"], 0.8),
            (YOUNG, ["bmi_over_30", "high_bp"], 1.3),
            (YOUNG, ["bmi_over_30", "high_chol"], 0.8),  # mixed signs: worst is r = (1, 0)
            (YOUNG, list(INDICATORS), 1.3),
            (OLD, list(INDICATORS), 1.2),
            (OLD, ["high_chol"], 0.4),
        ]
        for person, released, expected in cases:
            self.assertAlmostEqual(leakage.bound(self.bank, person, released), expected,
                                   places=10, msg=(person, released))

    def test_bound_reads_only_age_and_sex(self):
        person = {**YOUNG, "bmi_over_30": "not read", "high_bp": None, "high_chol": object(),
                  "diabetes": "not read", "income_group": "low", "bp_pills": 1}
        self.assertEqual(leakage.bound(self.bank, person, INDICATORS),
                         leakage.bound(self.bank, YOUNG, INDICATORS))

    def test_realised_rep_is_signed(self):
        person = {**YOUNG, "bmi_over_30": 0, "high_bp": 0, "high_chol": 1}
        self.assertAlmostEqual(leakage.realised_rep(self.bank, person, INDICATORS), -0.3)
        person = {**OLD, "bmi_over_30": 1, "high_bp": 1, "high_chol": 0}
        self.assertAlmostEqual(leakage.realised_rep(self.bank, person, INDICATORS), 0.8)


    def test_missing_cell_raises(self):
        for person in ({"age": float("nan"), "sex": 1}, {"age": 50, "sex": float("nan")},
                       {"age": 50}):
            for released in ([], ["high_bp"], INDICATORS):
                with self.assertRaises(ValueError):
                    leakage.bound(self.bank, person, released)

    def test_missing_own_value_raises(self):
        with self.assertRaises(ValueError):
            leakage.realised_rep(self.bank, {**YOUNG, "high_bp": float("nan")}, ["high_bp"])


class RichHandBankTest(unittest.TestCase):
    """Hand-computed §3 quantities when the rich model differs from the twin."""

    # Twin, young: bmi 0.8, bp 0.45, chol -0.3 bits.
    # Rich adds pills +1 bit and high_bp x pills -0.5 bit.
    bank = hand_bank({"bmi_over_30": 0.8, "high_bp": 0.45, "high_chol": -0.3},
                     rich_bits={"bp_pills": 1.0, "high_bp_x_bp_pills": -0.5})
    person = {**YOUNG, "income_group": "high", "bp_pills": 1,
              "bmi_over_30": 1, "high_bp": 1, "high_chol": 0}

    def check(self, person, released, expected):
        d = leakage.decompose(self.bank, person, released)
        for key, value in expected.items():
            self.assertAlmostEqual(d[key], value, places=12, msg=key)

    def test_bmi_and_bp_with_pills(self):
        # rep = REP = 0.8 + 0.45; KNOW = 1; REL = 0.8 + 0.45 - 0.5 = 0.75
        # bound_rich = max(|0.75|, |0.8|, |-0.05|) = 0.8
        self.check(self.person, ["bmi_over_30", "high_bp"], {
            "know": 1.0, "rel": 0.75, "tot": 1.75, "rep": 1.25, "REP": 1.25,
            "delta": 0.5, "part_b": -0.5, "slack": 0.0, "factor": 2 ** 0.5,
            "bound_rich": 0.8})

    def test_bp_only_eps_az_measured_from_rich_empty_model(self):
        # bp released with value 0: rep = 0, REP = 0.45, REL = 0, KNOW = 1.
        # eps_AZ from P(D | a, z) is |0.45 - 0.5| = 0.05; measured from
        # P(D | a) it would be 1.0, so this pins the docs/method.md §5 reading.
        person = {**self.person, "high_bp": 0}
        self.check(person, ["high_bp"], {
            "know": 1.0, "rel": 0.0, "rep": 0.0, "REP": 0.45, "delta": 0.55,
            "part_b": 0.0, "slack": -0.45, "bound_rich": 0.05})
        self.assertAlmostEqual(leakage.bound(self.bank, person, ["high_bp"], RICH), 0.05,
                               places=12)

    def test_without_pills_rich_equals_twin(self):
        person = {**self.person, "bp_pills": 0}
        self.check(person, ["bmi_over_30", "high_bp"], {
            "know": 0.0, "rel": 1.25, "rep": 1.25, "REP": 1.25, "delta": 0.0,
            "bound_rich": 1.25})


class FittedBankTest(unittest.TestCase):
    """Properties of §3 on a bank fitted to fake people."""

    @classmethod
    def setUpClass(cls):
        frame = fake_frame(n=1500, seed=1)
        cls.bank = models.fit_bank(frame, [TWIN, RICH], INDICATORS)
        complete = frame.dropna()
        cls.people = complete.iloc[::15].to_dict("records")

    def test_bound_at_least_abs_rep(self):
        for person in self.people:
            for released in models.subsets(INDICATORS):
                rep = leakage.realised_rep(self.bank, person, released)
                self.assertGreaterEqual(leakage.bound(self.bank, person, released),
                                        abs(rep) - 1e-12)

    def test_split_adds_up(self):
        for person in self.people:
            for released in models.subsets(INDICATORS):
                d = leakage.decompose(self.bank, person, released)
                self.assertLessEqual(d["slack"], 1e-12)
                self.assertAlmostEqual(d["tot"], d["know"] + d["rel"], places=12)
                self.assertAlmostEqual(d["delta"], d["tot"] - d["REP"], places=12)
                self.assertAlmostEqual(d["delta"], d["know"] + d["part_b"] + d["slack"],
                                       places=12)
                self.assertAlmostEqual(d["factor"], 2.0 ** d["delta"], places=12)
                self.assertAlmostEqual(d["delta_abs"], abs(d["tot"]) - d["REP"], places=12)
                self.assertAlmostEqual(d["REP"], leakage.bound(self.bank, person, released))
                self.assertAlmostEqual(d["bound_rich"],
                                       leakage.bound(self.bank, person, released, RICH))
                if not released:
                    self.assertEqual(d["rel"], 0.0)
                    self.assertEqual(d["delta"], d["know"])

    def test_know_uses_extra_knowledge(self):
        know = [leakage.decompose(self.bank, p, [])["know"] for p in self.people]
        self.assertGreater(max(know), 0.1)
        self.assertLess(min(know), -0.1)


class IndependentIndicatorTest(unittest.TestCase):
    def test_bound_near_zero_for_independent_indicator(self):
        frame = fake_frame(n=40000, seed=2)
        rng = np.random.default_rng(3)
        frame["high_chol"] = (rng.random(len(frame)) < 0.5).astype(float)
        bank = models.ModelBank({
            models.ModelBank.key(TWIN, released): models.fit_one(frame, TWIN, released)
            for released in [(), ("high_chol",), ("bmi_over_30",)]
        })
        for age in (25, 45, 55, 65, 75):
            for sex in (0, 1):
                person = {"age": age, "sex": sex}
                self.assertLess(leakage.bound(bank, person, ["high_chol"]), 0.15)
                # bmi has a conditional log odds ratio of 0.7 (about 1 bit);
                # without income and pills in the model it is attenuated
                self.assertGreater(leakage.bound(bank, person, ["bmi_over_30"]), 0.3)


if __name__ == "__main__":
    unittest.main()
