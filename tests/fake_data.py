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


def hand_bank(bits_young, bits_old=None, const=-2.0, rich_bits=None):
    """A ModelBank with chosen effects and no data (for exact tests).

    bits_young / bits_old: {indicator: effect in bits} for ages < 60 / >= 60.
    Every model has const, zero cell terms and, for each released indicator,
    beta = bits_young * ln 2 and gamma = (bits_old - bits_young) * ln 2.
    rich_bits: {column: effect in bits} for the rich models only, e.g.
    {"bp_pills": 1.0, "high_bp_x_bp_pills": -0.5}; a column is used where the
    model has it. Without rich_bits the rich models equal the twin models.
    """
    from twinprior import config, features, models

    bits_old = bits_young if bits_old is None else bits_old
    knowledge_sets = (config.BASE_KNOWLEDGE, config.BASE_KNOWLEDGE + config.EXTRA_KNOWLEDGE)
    bank = {}
    for knowledge in knowledge_sets:
        for released in models.subsets(config.INDICATORS):
            names = features.columns(knowledge, released)
            params = {name: 0.0 for name in names}
            params["const"] = const
            for name in released:
                params[name] = bits_young[name] * np.log(2)
                params[f"{name}_x_old"] = (bits_old[name] - bits_young[name]) * np.log(2)
            if knowledge != config.BASE_KNOWLEDGE:
                for name, value in (rich_bits or {}).items():
                    if name in params:
                        params[name] = value * np.log(2)
            bank[models.ModelBank.key(knowledge, released)] = models.LogitModel(
                names, [params[name] for name in names])
    return models.ModelBank(bank)
