"""Synthetic population for the demo, drawn from models fitted on NHANES.

Definition: docs/method.md §6

The population is for the demo only, never for results. Every person is
drawn step by step from aggregate parameters (weighted shares and logistic
coefficients) fitted on the NHANES analysis frame with the weight WTPH2YR:

  1. exact age and sex          weighted shares of (age, sex)
  2. income group | cell        weighted shares in each of the 10 cells
  3. bp_pills | cell, income    weighted logit
  4. diabetes | ... , pills     weighted logit
  5-7. bmi_over_30, high_bp, high_chol, each given all of the above

No NHANES record or identifier is copied: only the parameters are used.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twinprior import config, features, models, nhanes, survey, text

# Columns of the synthetic population, in order.
COLUMNS = ("person_id", "age", "sex", "income_group", "bp_pills",
           "diabetes", "bmi_over_30", "high_bp", "high_chol")
NUMBER_COLUMNS = tuple(c for c in COLUMNS if c not in ("person_id", "income_group"))

# Definition: docs/method.md §6
# Logistic steps 3-7: (outcome, terms besides the constant and cell dummies).
# "income_group" gives dummies for low and middle (reference: high);
# "a_x_b" is the product of a and b; old = age >= 60. The indicator models
# keep diabetes x old and the high_bp model keeps bp_pills x diabetes,
# because the analysis models (§2, §3) use those interactions.
STEPS = (
    ("bp_pills", ("income_group",)),
    ("diabetes", ("income_group", "bp_pills")),
    ("bmi_over_30", ("income_group", "bp_pills", "diabetes", "diabetes_x_old")),
    ("high_bp", ("income_group", "bp_pills", "diabetes", "diabetes_x_old",
                 "bmi_over_30", "bp_pills_x_diabetes")),
    ("high_chol", ("income_group", "bp_pills", "diabetes", "diabetes_x_old",
                   "bmi_over_30", "high_bp")),
)

# Check statistics, docs/method.md §6: (name, column, value) for prevalences.
PREVALENCES = (
    ("prevalence_diabetes", "diabetes", 1.0),
    ("prevalence_bp_pills", "bp_pills", 1.0),
    ("prevalence_low_income", "income_group", "low"),
) + tuple((f"prevalence_{name}", name, 1.0) for name in config.INDICATORS)


def analysis_sample(frame):
    """The common complete-case sample of the analysis (docs/method.md §1)."""
    return models.common_sample(frame, config.KNOWLEDGE_SETS, config.INDICATORS)


def _cell_dummies(frame):
    """Constant and the 9 age x sex cell dummies, as in every analysis model."""
    X, _ = features.design_matrix(frame[["age", "sex"]], config.TWIN_KNOWLEDGE, ())
    return X


def _value(frame, name):
    if name == "old":
        return (frame["age"] >= config.OLD_AGE).astype(float)
    return frame[name].astype(float)


def _design(frame, cells, terms):
    """Cell dummies plus the columns for terms (see STEPS)."""
    X = cells.copy()
    for term in terms:
        if term == "income_group":
            X["income_low"] = (frame["income_group"] == "low").astype(float)
            X["income_mid"] = (frame["income_group"] == "middle").astype(float)
        elif "_x_" in term:
            first, second = term.split("_x_")
            X[term] = _value(frame, first) * _value(frame, second)
        else:
            X[term] = _value(frame, term)
    return X


def fit(frame):
    """Fit all draw steps on the common sample of frame; return the parameters.

    frame: the NHANES analysis frame (nhanes.build_frame) with weight column
    "weight". The result holds aggregate numbers only and can be saved as JSON.
    """
    sample = analysis_sample(frame)
    weight = sample["weight"].to_numpy(dtype=float)
    cells = _cell_dummies(sample)

    # Step 1: weighted shares of exact (age, sex).
    age_sex = (sample.assign(age=sample["age"].astype(int), sex=sample["sex"].astype(int))
               .groupby(["age", "sex"])["weight"].sum())
    age_sex = age_sex / age_sex.sum()

    # Step 2: weighted income shares within each age x sex cell.
    cell_names = [features.cell_name(a, s) for a, s in zip(sample["age"], sample["sex"])]
    income = pd.DataFrame({"cell": cell_names, "group": sample["income_group"].to_numpy(),
                           "weight": weight})
    groups = list(config.INCOME_GROUPS)
    totals = (income.groupby(["cell", "group"])["weight"].sum().unstack(fill_value=0.0)
              .reindex(index=features.CELLS, columns=groups, fill_value=0.0))
    if (totals.sum(axis=1) <= 0).any():
        raise ValueError("every age x sex cell needs at least one person")
    shares = totals.div(totals.sum(axis=1), axis=0)
    income_given_cell = {cell: {group: float(shares.loc[cell, group]) for group in groups}
                         for cell in features.CELLS}

    # Steps 3-7: weighted logits.
    fitted = {}
    for outcome, terms in STEPS:
        X = _design(sample, cells, terms)
        params = survey.fit_logit(X, sample[outcome], weight)
        fitted[outcome] = {"terms": list(terms), "columns": list(X.columns),
                           "params": [float(b) for b in params]}

    return {
        "fitted_on": {"people": int(len(sample)), "weight": "WTPH2YR"},
        "age_sex": [{"age": int(age), "sex": int(sex), "share": float(share)}
                    for (age, sex), share in age_sex.items()],
        "income_given_cell": income_given_cell,
        "models": fitted,
    }


def draw(params, n=config.SYNTH_N, seed=config.SYNTH_SEED):
    """Draw n synthetic people from fitted parameters with a fixed seed.

    Returns a DataFrame with COLUMNS: person_id "S00001", ...; age and sex
    as in nhanes.build_frame; income_group "low" / "middle" / "high"; the
    0 / 1 columns as floats. Each person counts once (no weights).
    """
    rng = np.random.default_rng(seed)

    # Step 1
    table = params["age_sex"]
    shares = np.array([row["share"] for row in table], dtype=float)
    pick = rng.choice(len(table), size=n, p=shares / shares.sum())
    frame = pd.DataFrame({
        "age": np.array([row["age"] for row in table], dtype=float)[pick],
        "sex": np.array([row["sex"] for row in table], dtype=float)[pick],
    })

    # Step 2
    cell_names = [features.cell_name(a, s) for a, s in zip(frame["age"], frame["sex"])]
    groups = config.INCOME_GROUPS
    cumulative = np.array([[params["income_given_cell"][cell][group] for group in groups]
                           for cell in cell_names]).cumsum(axis=1)
    # Inverse-CDF sampling: the group is the first whose cumulative share exceeds a uniform draw.
    index = (rng.random(n)[:, None] >= cumulative[:, :-1]).sum(axis=1)
    frame["income_group"] = pd.Series(np.array(groups, dtype=object)[index], dtype=object)

    # Steps 3-7
    cells = _cell_dummies(frame)
    for outcome, terms in STEPS:
        model = params["models"][outcome]
        X = _design(frame, cells, terms)
        if list(X.columns) != model["columns"]:
            raise ValueError(f"columns for {outcome} differ from the fitted model")
        p = survey.predict(X, model["params"])
        frame[outcome] = (rng.random(n) < p).astype(float)

    width = max(5, len(str(n)))
    frame["person_id"] = pd.Series([f"S{i:0{width}d}" for i in range(1, n + 1)], dtype=object)
    return frame[list(COLUMNS)]


def load_population(path=config.SYNTH_DIR / "population.csv"):
    """Read the synthetic population with the dtypes of nhanes.build_frame.

    Adds weight = 1.0 (each synthetic person counts once), so the frame can
    be passed to models.fit_bank directly.
    """
    frame = pd.read_csv(path, dtype={"person_id": object, "income_group": object})
    frame = frame.astype({column: float for column in NUMBER_COLUMNS})
    frame["weight"] = 1.0
    return frame


def _logit(p):
    return np.log(p) - np.log1p(-p)


def _statistics(frame, rich, cells, weight):
    """Every check statistic on its estimation scale: logit for prevalences,
    log odds ratio for odds ratios."""
    stats = {}
    for name, column, value in PREVALENCES:
        hit = (frame[column] == value).to_numpy(dtype=float)
        stats[name] = _logit(np.average(hit, weights=weight))
    # Diabetes model with cell, income and pills (the rich model with no
    # release, docs/method.md §3).
    params = survey.fit_logit(rich, frame["diabetes"], weight)
    stats["or_diabetes_low_income"] = params[list(rich.columns).index("income_low")]
    stats["or_diabetes_bp_pills"] = params[list(rich.columns).index("bp_pills")]
    # Diabetes and each indicator, adjusted for the cell.
    for name in config.INDICATORS:
        X = cells.assign(**{name: frame[name].astype(float)})
        stats[f"or_diabetes_{name}"] = survey.fit_logit(X, frame["diabetes"], weight)[-1]
    return stats


def _back(name, value):
    """From the estimation scale to a proportion or an odds ratio."""
    if name.startswith("prevalence_"):
        return 1.0 / (1.0 + np.exp(-value))
    return np.exp(value)


# Definition: docs/method.md §6, §4
def check(frame, population):
    """Compare the synthetic population with NHANES.

    frame: NHANES analysis frame (with weight, stratum, psu); its common
    sample is used. NHANES 95% CIs come from Fay BRR (§4): proportions on
    the logit scale, odds ratios on the log scale. Returns a DataFrame with
    statistic, nhanes, ci_low, ci_high, synthetic, inside.
    """
    sample = analysis_sample(frame)
    rich, _ = features.design_matrix(sample, config.RICH_KNOWLEDGE, ())
    cells = _cell_dummies(sample)
    full = _statistics(sample, rich, cells, sample["weight"].to_numpy(dtype=float))
    replicates = [_statistics(sample, rich, cells, w) for w in survey.fay_brr_weights(sample)]
    df = survey.design_df(sample)

    synthetic = population.reset_index(drop=True)
    synth_rich, _ = features.design_matrix(synthetic, config.RICH_KNOWLEDGE, ())
    synth_stats = _statistics(synthetic, synth_rich, _cell_dummies(synthetic),
                              np.ones(len(synthetic)))

    rows = []
    for name, estimate in full.items():
        _, low, high = survey.brr_ci([r[name] for r in replicates], estimate, df=df)
        ci_low, ci_high = _back(name, low), _back(name, high)
        value = _back(name, synth_stats[name])
        rows.append({"statistic": name, "nhanes": _back(name, estimate),
                     "ci_low": ci_low, "ci_high": ci_high, "synthetic": value,
                     "inside": bool(ci_low <= value <= ci_high)})
    return pd.DataFrame(rows, columns=["statistic", "nhanes", "ci_low", "ci_high",
                                       "synthetic", "inside"])


def save(population, params, table, out_dir=config.SYNTH_DIR):
    """Write population.csv, params.json and check.csv into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    whole = population.astype({column: int for column in NUMBER_COLUMNS})
    whole.to_csv(out_dir / "population.csv", index=False, lineterminator="\n")
    (out_dir / "params.json").write_text(json.dumps(params, indent=1) + "\n",
                                          encoding="utf-8", newline="\n")
    table.to_csv(out_dir / "check.csv", index=False, float_format="%.6g",
                 lineterminator="\n")


def main(raw_dir=config.RAW_DIR, out_dir=config.SYNTH_DIR,
         n=config.SYNTH_N, seed=config.SYNTH_SEED):
    """Download NHANES if needed, fit, draw, check and save; print a summary."""
    nhanes.download(raw_dir=raw_dir)
    frame = nhanes.build_frame(nhanes.load_raw(raw_dir))
    params = {"seed": seed, "n": n, **fit(frame),
              "nhanes_files": nhanes.file_manifest(raw_dir).to_dict("records")}
    population = draw(params, n, seed)
    table = check(frame, population)
    save(population, params, table, out_dir)

    inside = int(table["inside"].sum())
    print(f"Synthetic population: {n} people (seed {seed}), fitted on "
          f"{params['fitted_on']['people']} NHANES adults.")
    print(f"Check: {inside} of {len(table)} statistics inside the NHANES 95% CI.")
    for row in table[~table["inside"]].itertuples():
        print(f"  outside: {row.statistic} = {row.synthetic:.3f} "
              f"(NHANES {row.nhanes:.3f}, CI {row.ci_low:.3f} to {row.ci_high:.3f})")
    print(f"Written to {text.shown(out_dir)}")
    return 0
