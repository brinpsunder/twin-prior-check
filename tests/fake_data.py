"""Random made-up people with the columns of nhanes.build_frame (for tests)."""
import numpy as np
import pandas as pd


def fake_frame(n=1500, seed=0, strata=3):
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 81, n).astype(float)
    sex = rng.integers(0, 2, n).astype(float)
    income = rng.choice(["low", "middle", "high"], n).astype(object)
    bp_pills = (rng.random(n) < 0.2 + 0.005 * (age - 20)).astype(float)
    bmi = (rng.random(n) < 0.4).astype(float)
    high_bp = (rng.random(n) < 0.15 + 0.3 * bp_pills).astype(float)
    high_chol = (rng.random(n) < 0.12).astype(float)
    z = (-3 + 0.03 * (age - 20) + 0.8 * (income == "low") + 1.2 * bp_pills
         + 0.7 * bmi + 0.3 * high_bp + 0.2 * high_chol)
    diabetes = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    frame = pd.DataFrame({
        "age": age, "sex": sex, "income_group": income, "bp_pills": bp_pills,
        "bmi_over_30": bmi, "high_bp": high_bp, "high_chol": high_chol,
        "diabetes": diabetes,
        "weight": rng.uniform(1000, 50000, n),
        "stratum": rng.integers(0, strata, n) + 173,
        "psu": rng.integers(1, 3, n),
    })
    # a few gaps, as in real data
    frame.loc[rng.random(n) < 0.05, "income_group"] = np.nan
    frame.loc[rng.random(n) < 0.05, "high_chol"] = np.nan
    return frame
