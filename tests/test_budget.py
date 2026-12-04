import unittest

from tests.fake_data import fake_frame, hand_bank
from twinprior import budget, config, leakage, models

INDICATORS = config.INDICATORS


class BudgetTest(unittest.TestCase):
    def test_running_max_and_charges(self):
        b = budget.Budget(1.0)
        self.assertEqual((b.spent, b.remaining, b.closed), (0.0, 1.0, False))
        self.assertAlmostEqual(b.charge_to(0.4), 0.4)
        self.assertEqual(b.charge_to(0.3), 0.0)  # a smaller bound is not refunded
        self.assertAlmostEqual(b.spent, 0.4)
        self.assertAlmostEqual(b.charge_to(0.9), 0.5)
        self.assertAlmostEqual(b.spent, 0.9)
        self.assertAlmostEqual(b.remaining, 0.1)
        self.assertAlmostEqual(b.charge_to(1.0), 0.1)  # exactly at the limit is allowed

    def test_refuses_past_limit(self):
        b = budget.Budget(1.0)
        b.charge_to(0.6)
        self.assertFalse(b.allows(1.01))
        with self.assertRaises(ValueError):
            b.charge_to(1.01)
        self.assertAlmostEqual(b.spent, 0.6)
        self.assertTrue(b.allows(0.2))

    def test_no_refund(self):
        b = budget.Budget(1.0)
        b.charge_to(0.7)
        for total in (0.0, 0.2, 0.69):
            self.assertEqual(b.charge_to(total), 0.0)
            self.assertAlmostEqual(b.spent, 0.7)

    def test_spent_equals_running_max_exactly(self):
        b = budget.Budget(1.0)
        for total in (0.1, 0.30000000000000004, 0.2, 0.7):
            b.charge_to(total)
        self.assertEqual(b.spent, 0.7)

    def test_rejects_non_finite_totals(self):
        b = budget.Budget(1.0)
        for total in (float("nan"), float("inf"), -0.1):
            with self.assertRaises(ValueError):
                b.allows(total)
            with self.assertRaises(ValueError):
                b.charge_to(total)
        self.assertEqual(b.spent, 0.0)

    def test_closed_allows_nothing(self):
        b = budget.Budget(1.0)
        b.close()
        self.assertFalse(b.allows(0.0))
        with self.assertRaises(ValueError):
            b.charge_to(0.0)


class HandBankFilterTest(unittest.TestCase):
    bank = hand_bank({"bmi_over_30": 0.8, "high_bp": 0.45, "high_chol": -0.3},
                     {"bmi_over_30": 0.3, "high_bp": 0.45, "high_chol": 0.4})

    def check(self, person, limit, expected):
        decisions = budget.run_filter(self.bank, person, limit_bits=limit)
        self.assertEqual([d.indicator for d in decisions], list(INDICATORS))
        for d, (released, cost, spent) in zip(decisions, expected):
            self.assertEqual(d.released, released, msg=d)
            self.assertAlmostEqual(d.cost, cost, places=10, msg=d)
            self.assertAlmostEqual(d.spent_after, spent, places=10, msg=d)

    def test_skip_and_continue(self):
        young = {"age": 30, "sex": 0}
        # bmi 0.8; bmi + bp 1.25 > 1, withheld; bmi + chol still 0.8, released at no cost
        self.check(young, 1.0, [(True, 0.8, 0.8), (False, 0, 0.8), (True, 0, 0.8)])
        # bmi 0.8 > 0.5 withheld; bp 0.45; bp + chol 0.45
        self.check(young, 0.5, [(False, 0, 0), (True, 0.45, 0.45), (True, 0, 0.45)])

    def test_missing_cell_never_releases(self):
        for person in ({"age": float("nan"), "sex": 0}, {"age": 30, "sex": None},
                       {"sex": 1}):
            with self.assertRaises(ValueError):
                budget.run_filter(self.bank, person)

    def test_old_cell(self):
        old = {"age": 61, "sex": 1}
        # bmi 0.3; bmi + bp 0.75; all three 1.15 > 1, withheld
        self.check(old, 1.0, [(True, 0.3, 0.3), (True, 0.45, 0.75), (False, 0, 0.75)])
        self.assertEqual(budget.released_set(budget.run_filter(self.bank, old, limit_bits=2.0)),
                         INDICATORS)


class FittedFilterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = fake_frame(n=1500, seed=4)
        cls.bank = models.fit_bank(frame, [leakage.TWIN, leakage.RICH], INDICATORS)
        cls.people = frame.dropna().iloc[::10].to_dict("records")

    def test_invariant_to_own_values(self):
        # Decisions depend only on the age and sex cell (docs/method.md §2).
        for person in self.people:
            for limit in (0.5, 1.0, 2.0):
                base = budget.run_filter(self.bank, person, limit_bits=limit)
                for name in INDICATORS + ("diabetes", "bp_pills"):
                    for value in (0.0, 1.0, float("nan")):
                        other = {**person, name: value}
                        self.assertEqual(budget.run_filter(self.bank, other, limit_bits=limit),
                                         base)
                for group in ("low", "middle", "high", None):
                    other = {**person, "income_group": group}
                    self.assertEqual(budget.run_filter(self.bank, other, limit_bits=limit), base)

    def test_spent_never_decreases_and_stays_within_limit(self):
        for person in self.people:
            for limit in (0.5, 1.0, 2.0):
                decisions = budget.run_filter(self.bank, person, limit_bits=limit)
                spent = [0.0] + [d.spent_after for d in decisions]
                self.assertEqual(spent, sorted(spent))
                self.assertLessEqual(spent[-1], limit)
                self.assertAlmostEqual(sum(d.cost for d in decisions), spent[-1], places=12)
                released = budget.released_set(decisions)
                self.assertAlmostEqual(spent[-1], max(
                    [0.0] + [leakage.bound(self.bank, person, released[:k + 1])
                             for k in range(len(released))]), places=12)


if __name__ == "__main__":
    unittest.main()
