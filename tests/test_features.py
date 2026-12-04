import math
import unittest

import numpy as np
import pandas as pd

from twinprior import features

BASE = ("age", "sex")
RICH = ("age", "sex", "income", "bp_pills")


class ColumnsTest(unittest.TestCase):
    def test_base_without_release(self):
        names = features.columns(BASE, [])
        self.assertEqual(names[0], "const")
        self.assertEqual(len(names), 10)  # constant + 9 cell dummies
        self.assertNotIn(features.REFERENCE_CELL, names)

    def test_release_adds_main_effect_and_old_interaction(self):
        names = features.columns(BASE, ["high_chol", "bmi_over_30"])
        self.assertEqual(names[10:], ["bmi_over_30", "bmi_over_30_x_old",
                                      "high_chol", "high_chol_x_old"])

    def test_rich_model_columns(self):
        self.assertEqual(features.columns(RICH, [])[10:],
                         ["income_low", "income_mid", "bp_pills"])
        self.assertEqual(features.columns(RICH, ["high_bp"])[-1], "high_bp_x_bp_pills")
        self.assertNotIn("high_bp_x_bp_pills", features.columns(RICH, ["high_chol"]))

    def test_order_of_inputs_does_not_matter(self):
        self.assertEqual(features.columns(("sex", "bp_pills", "age"), ["b", "a"]),
                         features.columns(("age", "sex", "bp_pills"), ["a", "b"]))

    def test_rejects_bad_knowledge(self):
        with self.assertRaises(ValueError):
            features.columns(("age",), [])
        with self.assertRaises(ValueError):
            features.columns(("age", "sex", "postcode"), [])


class EncodeTest(unittest.TestCase):
    def test_cells(self):
        row = features.encode({"age": 20, "sex": 0}, BASE, [])
        self.assertEqual(sum(v for k, v in row.items() if k != "const"), 0)  # reference
        cases = [(39, 0, "male_20_39"), (40, 1, "female_40_49"), (59, 0, "male_50_59"),
                 (60, 1, "female_60_69"), (80, 0, "male_70_80"), (25, 1, "female_20_39")]
        for age, sex, cell in cases:
            row = features.encode({"age": age, "sex": sex}, BASE, [])
            if cell != features.REFERENCE_CELL:
                self.assertEqual(row[cell], 1.0)
            self.assertEqual(sum(v for k, v in row.items() if k != "const"),
                             0.0 if cell == features.REFERENCE_CELL else 1.0)

    def test_old_interaction(self):
        young = features.encode({"age": 59, "sex": 0, "high_bp": 1}, BASE, ["high_bp"])
        old = features.encode({"age": 60, "sex": 0, "high_bp": 1}, BASE, ["high_bp"])
        self.assertEqual((young["high_bp"], young["high_bp_x_old"]), (1.0, 0.0))
        self.assertEqual((old["high_bp"], old["high_bp_x_old"]), (1.0, 1.0))

    def test_income_dummies_reference_high(self):
        expected = {"low": (1.0, 0.0), "middle": (0.0, 1.0), "high": (0.0, 0.0)}
        for group, dummies in expected.items():
            row = features.encode({"age": 50, "sex": 1, "income_group": group, "bp_pills": 0},
                                  RICH, [])
            self.assertEqual((row["income_low"], row["income_mid"]), dummies)

    def test_high_bp_pills_interaction(self):
        person = {"age": 50, "sex": 1, "income_group": "high", "bp_pills": 1, "high_bp": 1}
        self.assertEqual(features.encode(person, RICH, ["high_bp"])["high_bp_x_bp_pills"], 1.0)
        person["bp_pills"] = 0
        self.assertEqual(features.encode(person, RICH, ["high_bp"])["high_bp_x_bp_pills"], 0.0)

    def test_rejects_bad_sex(self):
        with self.assertRaises(ValueError):
            features.encode({"age": 50, "sex": 2}, BASE, [])

    def test_pandas_na_counts_as_missing(self):
        row = features.encode({"age": 50, "sex": 1, "income_group": pd.NA, "bp_pills": pd.NA},
                              RICH, [])
        self.assertTrue(math.isnan(row["income_low"]))
        self.assertTrue(math.isnan(row["bp_pills"]))
        row = features.encode({"age": pd.NA, "sex": 1}, BASE, [])
        self.assertTrue(math.isnan(row["female_40_49"]))

    def test_missing_inputs_give_nan(self):
        row = features.encode({"age": 50, "sex": 1, "income_group": np.nan,
                               "bp_pills": np.nan, "high_bp": 1}, RICH, ["high_bp"])
        for name in ("income_low", "income_mid", "bp_pills", "high_bp_x_bp_pills"):
            self.assertTrue(math.isnan(row[name]))
        self.assertEqual(row["const"], 1.0)


class DesignMatrixTest(unittest.TestCase):
    def test_matches_encode_row_by_row(self):
        frame = pd.DataFrame({
            "age": [25.0, 65.0, 45.0], "sex": [0.0, 1.0, 1.0],
            "income_group": ["low", np.nan, "high"], "bp_pills": [0.0, 1.0, 1.0],
            "high_bp": [0.0, 1.0, np.nan],
        })
        X, names = features.design_matrix(frame, RICH, ["high_bp"])
        self.assertEqual(list(X.columns), names)
        for i, person in enumerate(frame.to_dict("records")):
            expected = features.encode(person, RICH, ["high_bp"])
            np.testing.assert_array_equal(X.iloc[i].to_numpy(), list(expected.values()))


if __name__ == "__main__":
    unittest.main()
