"""Main estimates on NHANES 2021-2023, as aggregate numbers.

Definition: docs/method.md §1, §3, §4, §5

Steps: build the common complete-case sample (§1), fit the model bank once
on the full weights, run the twin's filter and the split of §3 for every
person at each limit, and summarise them with weighted shares and
quantiles. 95% CIs come from Fay BRR (§4): in each replicate only the rich
models are refitted; the twin's decisions (S, REP, rep and P(D | a)) stay
as fitted on the full weights. report.py writes and prints the results.
"""
import itertools
import math

import numpy as np
import pandas as pd
import scipy.stats

from twinprior import budget, config, features, leakage, models, survey

TWIN, RICH = leakage.TWIN, leakage.RICH
SUBSETS = models.subsets(config.INDICATORS)
LIMITS = (0.5, 1.0, 2.0)          # §2: strict, default, loose
RHO = 0.5                         # §4: Fay's rho
LN2 = math.log(2)

# §5: the decision is on Q95(Δ) at B = 1 against 1 bit.
DECISION_LIMIT = 1.0
DECISION_BITS = 1.0
# §5 "also reported", next to the decision; no decision rule applies to them.
ALSO_REPORTED = ("know_q95", "share_know_ge_1")

# The parts of leakage.decompose used here.
PARTS = ("know", "rel", "tot", "rep", "REP", "delta", "delta_abs", "part_b", "slack",
         "bound_rich")

# The label of every estimate added after the main run (docs/method.md §5).
NOT_PRESET = "Not part of the pre-set test (§5), added after the main run."
# Headline numbers of all three sensitivity runs: WTMEC2YR (§1), age interactions
# and post-stratified weights.
SENSITIVITY_STATS = ("delta_q50", "delta_q95", "share_delta_ge_1", "know_q95",
                     "share_know_ge_1", "withheld_overall")


def is_share(name):
    """Names starting with "share_" or "withheld_" are proportions (CI on the logit
    scale, §4); the others are in bits."""
    return name.startswith(("share_", "withheld_"))


def _expit(x):
    return 1.0 / (1.0 + math.exp(-x))


# Definition: docs/method.md §2, §3
def person_parts(bank, sample, limit):
    """Run the filter and leakage.decompose for every person, one at a time.

    Returns (parts, released, withheld): parts maps each name in PARTS to an
    array over people; released is the released set of each person; withheld
    is a (people x indicators) bool array in config.INDICATORS order.
    """
    values = {name: [] for name in PARTS}
    released, withheld = [], []
    for person in sample.to_dict("records"):
        decisions = budget.run_filter(bank, person, limit_bits=limit)
        chosen = budget.released_set(decisions)
        split = leakage.decompose(bank, person, chosen)
        for name in PARTS:
            values[name].append(split[name])
        released.append(chosen)
        withheld.append([not d.released for d in decisions])
    parts = {name: np.array(v, dtype=float) for name, v in values.items()}
    return parts, released, np.array(withheld, dtype=bool)


def subset_index(released):
    """Position of each person's released set in SUBSETS."""
    return np.array([SUBSETS.index(features.released_key(s)) for s in released])


def design_matrices(sample):
    """Design matrices for every model of the bank, for all people at once.

    For each (knowledge, S): the matrix with each person's own values of S
    (this is also the matrix the model is fitted on), and one matrix per
    possible value r_S, with every person given r_S (for the bounds of §2).
    """
    people = sample[["age", "sex", "income_group", "bp_pills", *config.INDICATORS]]
    mats = {}
    for knowledge in config.KNOWLEDGE_SETS:
        for subset in SUBSETS:
            own = features.design_matrix(people, knowledge, subset)[0].to_numpy()
            fixed = []
            for values in itertools.product((0.0, 1.0), repeat=len(subset)):
                given = people.assign(**dict(zip(subset, values)))
                fixed.append(features.design_matrix(given, knowledge, subset)[0].to_numpy())
            mats[models.ModelBank.key(knowledge, subset)] = (own, fixed)
    return mats


# Definition: docs/method.md §2, §3
def vector_parts(bank, mats, index):
    """The values of leakage.decompose for all people at once.

    index: each person's released set as a position in SUBSETS (fixed by
    the twin's filter). Uses matrix products instead of one person at a time;
    the results equal person_parts up to rounding.
    """
    def lo(knowledge, subset, X):
        return X @ bank.model(knowledge, subset).params

    lo_a = lo(TWIN, (), mats[models.ModelBank.key(TWIN, ())][0])
    lo_az = lo(RICH, (), mats[models.ModelBank.key(RICH, ())][0])
    lo_ar, lo_azr = np.empty(len(index)), np.empty(len(index))
    REP, bound_rich = np.zeros(len(index)), np.zeros(len(index))
    for position, subset in enumerate(SUBSETS):
        rows = index == position
        if not rows.any():
            continue
        # Fills lo_ar and REP for the twin, lo_azr and bound_rich for the rich model, in place.
        for knowledge, own_lo, worst, lo_0 in ((TWIN, lo_ar, REP, lo_a),
                                              (RICH, lo_azr, bound_rich, lo_az)):
            own, fixed = mats[models.ModelBank.key(knowledge, subset)]
            own_lo[rows] = lo(knowledge, subset, own[rows])
            for X in fixed:
                gap = np.abs(lo(knowledge, subset, X[rows]) - lo_0[rows]) / LN2
                worst[rows] = np.maximum(worst[rows], gap)
    know = (lo_az - lo_a) / LN2
    rel = (lo_azr - lo_az) / LN2
    rep = (lo_ar - lo_a) / LN2
    tot = know + rel
    return {"know": know, "rel": rel, "tot": tot, "rep": rep, "REP": REP,
            "delta": tot - REP, "delta_abs": np.abs(tot) - REP, "part_b": rel - rep,
            "slack": rep - REP, "bound_rich": bound_rich}


# Definition: docs/method.md §4
def refit_rich(bank, mats, y, weight):
    """A bank with the twin models of bank and the rich models refitted with weight."""
    fitted = dict(bank.models)
    for subset in SUBSETS:
        key = models.ModelBank.key(RICH, subset)
        params = survey.fit_logit(mats[key][0], y, weight)
        fitted[key] = models.LogitModel(bank.models[key].columns, params, n=len(y))
    return models.ModelBank(fitted, bank.outcome)


# Definition: docs/method.md §5
def statistics(parts, withheld, weight, limit):
    """Weighted statistics of one limit.

    Medians (q50) and 95th percentiles (q95) of Δ, |Δ|, KNOW, |KNOW|, part (b),
    the bound slack rep − REP and the bound gap ε_AZ − ε_A; the shares with
    Δ ≥ 1, KNOW ≥ 1 and ε_AZ > B; and the shares of release decisions withheld,
    over all indicators and per indicator.
    """
    def q(x, level):
        return survey.weighted_quantile(x, weight, level)

    def share(x):
        return float(np.average(np.asarray(x, dtype=float), weights=weight))

    know, delta, delta_abs = parts["know"], parts["delta"], parts["delta_abs"]
    bound_gap = parts["bound_rich"] - parts["REP"]
    stats = {
        "delta_q50": q(delta, 0.5), "delta_q95": q(delta, 0.95),
        "share_delta_ge_1": share(delta >= 1),
        "delta_abs_q50": q(delta_abs, 0.5), "delta_abs_q95": q(delta_abs, 0.95),
        "know_q50": q(know, 0.5), "know_q95": q(know, 0.95),
        "know_abs_q50": q(np.abs(know), 0.5), "know_abs_q95": q(np.abs(know), 0.95),
        "share_know_ge_1": share(know >= 1),
        "part_b_q50": q(parts["part_b"], 0.5), "part_b_q95": q(parts["part_b"], 0.95),
        "slack_q50": q(parts["slack"], 0.5), "slack_q95": q(parts["slack"], 0.95),
        "bound_gap_q50": q(bound_gap, 0.5), "bound_gap_q95": q(bound_gap, 0.95),
        "share_bound_rich_over_limit": share(parts["bound_rich"] > limit),
        # each person makes one decision per indicator
        "withheld_overall": share(withheld.mean(axis=1)),
    }
    for column, name in enumerate(config.INDICATORS):
        stats[f"withheld_{name}"] = share(withheld[:, column])
    return stats


# Definition: docs/method.md §4
def interval(full, replicates, df, proportion):
    """Estimate with Fay BRR standard error and 95% CI as a dict.

    Proportions use the logit scale. If a proportion is 0 or 1 in the full
    sample or a replicate, the logit is not finite; the CI is then taken on
    the raw scale and clipped to [0, 1], and scale is "raw" (§4).
    """
    values = [full, *replicates]
    if proportion and all(0 < v < 1 for v in values):
        logits = [leakage.lo(v) for v in replicates]
        se, low, high = survey.brr_ci(logits, leakage.lo(full), RHO, df=df)
        low, high, scale = _expit(low), _expit(high), "logit"
    else:
        se, low, high = survey.brr_ci(replicates, full, RHO, df=df)
        scale = "bits"
        if proportion:
            low, high, scale = max(0.0, low), min(1.0, high), "raw"
    return {"estimate": float(full), "ci_low": float(low), "ci_high": float(high),
            "se": float(se), "scale": scale}


def with_factor(entry):
    """Add F = 2^x of a gap in bits, converted after the CI (§4)."""
    entry["factor"] = {key: 2.0 ** entry[key] for key in ("estimate", "ci_low", "ci_high")}
    return entry


# Definition: docs/method.md §5
def decide(lower, upper, threshold):
    """supported if lower >= threshold, refuted if upper < threshold, else inconclusive."""
    if lower >= threshold:
        return "supported"
    if upper < threshold:
        return "refuted"
    return "inconclusive"


def gap_source(parts, weight):
    """Where the gap comes from, as weighted point estimates (no CI).

    Q95 of REL - REP; the share with REL <= REP (the releases stay within the
    twin's bound); and, among people with delta >= 1 bit, the shares with
    KNOW < 1 bit or with REL >= REP.
    """
    rel_rep = parts["rel"] - parts["REP"]
    big = parts["delta"] >= 1

    def share(x):
        return float(np.average(x, weights=weight))
    return {"rel_minus_rep_q95": survey.weighted_quantile(rel_rep, weight, 0.95),
            "share_delta_ge_1_know_below_1": share(big & (parts["know"] < 1)),
            "share_rel_within_rep": share(rel_rep <= 0),
            "share_delta_ge_1_rel_at_least_rep": share(big & (rel_rep >= 0))}


def analyse(frame, limits=LIMITS, sensitivity=True):
    """All estimates and CIs for an analysis frame (nhanes.build_frame).

    Returns a dict of aggregate numbers only.
    """
    sample = models.common_sample(frame, config.KNOWLEDGE_SETS, config.INDICATORS)
    sample = sample.reset_index(drop=True)
    y = sample["diabetes"].to_numpy(dtype=float)
    weight = sample["weight"].to_numpy(dtype=float)
    df = survey.design_df(sample)
    bank = models.fit_bank(sample, config.KNOWLEDGE_SETS, config.INDICATORS)
    mats = design_matrices(sample)
    replicate_weights = survey.fay_brr_weights(sample, RHO)
    replicate_banks = [refit_rich(bank, mats, y, w) for w in replicate_weights]

    prevalence = interval(float(np.average(y, weights=weight)),
                          [float(np.average(y, weights=w)) for w in replicate_weights],
                          df, proportion=True)
    result = {
        "sample": {"n": int(len(sample)), "cases": int(y.sum()),
                   "prevalence_diabetes": prevalence},
        "design": {"replicates": len(replicate_weights), "rho": RHO, "df": df,
                   "t": float(scipy.stats.t.ppf(0.975, df))},
        "limits": {},
        "withheld_counts": {},
    }
    for limit in limits:
        parts, released, withheld = person_parts(bank, sample, limit)
        index = subset_index(released)
        fast = vector_parts(bank, mats, index)
        for name in PARTS:
            if not np.allclose(fast[name], parts[name], rtol=0, atol=1e-9):
                raise RuntimeError(f"vectorised {name} differs from leakage.decompose")
        full = statistics(parts, withheld, weight, limit)
        replicates = [statistics(vector_parts(b, mats, index), withheld, w, limit)
                      for b, w in zip(replicate_banks, replicate_weights)]
        stats = {}
        for name, value in full.items():
            stats[name] = interval(value, [r[name] for r in replicates], df, is_share(name))
            if name in ("delta_q50", "delta_q95"):
                with_factor(stats[name])
        result["limits"][f"{limit:g}"] = stats
        # how many indicators a person withholds: the distinct counts only
        counts = np.unique(withheld.sum(axis=1))
        result["withheld_counts"][f"{limit:g}"] = [int(c) for c in counts]
        if limit == DECISION_LIMIT:
            result["gap_source"] = {"limit": limit, "note": NOT_PRESET,
                                    **gap_source(parts, weight)}
            at_decision = (index, withheld)

    result["decision"] = decision(result["limits"][f"{DECISION_LIMIT:g}"])
    if sensitivity and "weight_mec" in sample:
        result["sensitivity_wtmec2yr"] = sensitivity_run(sample)
    if sensitivity:  # not part of the pre-set test (§5)
        result["sensitivity_interactions"] = {
            **interaction_run(bank, mats, sample, *at_decision),
            "note": f"{NOT_PRESET} Rich models with pills x old and income group x old."}
        weighted = sample.assign(weight_ps=poststratified_weight(frame, sample))
        result["sensitivity_poststratified"] = {
            **sensitivity_run(weighted, "weight_ps"),
            "note": f"{NOT_PRESET} WTPH2YR post-stratified to the age x sex weight totals "
                    "of all adults with a known diabetes status; all models refitted."}
    return result


def decision(stats):
    """§5 decision on Q95(Δ) at B = 1, and the names of the statistics also reported."""
    q95 = stats["delta_q95"]
    return {"statistic": "delta_q95", "limit": DECISION_LIMIT, "threshold": DECISION_BITS,
            "result": decide(q95["ci_low"], q95["ci_high"], DECISION_BITS),
            "also_reported": list(ALSO_REPORTED)}


def _headline(parts, withheld, weight, y):
    """The SENSITIVITY_STATS point estimates at B = 1 and the weighted prevalence."""
    stats = statistics(parts, withheld, weight, DECISION_LIMIT)
    out = {name: float(stats[name]) for name in SENSITIVITY_STATS}
    out["prevalence_diabetes"] = float(np.average(y, weights=weight))
    out["limit"] = DECISION_LIMIT
    return out


def sensitivity_run(sample, weight_col="weight_mec"):
    """Point estimates at B = 1 with all models refitted with another weight, same people.

    Default: the exam weight WTMEC2YR (§1).
    """
    weight = sample[weight_col].to_numpy(dtype=float)
    bank = models.fit_bank(sample, config.KNOWLEDGE_SETS, config.INDICATORS,
                           weight_col=weight_col)
    parts, _, withheld = person_parts(bank, sample, DECISION_LIMIT)
    return _headline(parts, withheld, weight, sample["diabetes"])


# Definition: docs/method.md §5, not part of the pre-set test
def poststratified_weight(frame, sample):
    """sample's weights scaled so each age x sex cell sums to the weight of all
    people in frame with a known diabetes status."""
    def cells(f):
        return pd.Series([features.cell_name(a, s) for a, s in zip(f["age"], f["sex"])],
                         index=f.index)
    known = frame[frame["diabetes"].notna()]
    target = known["weight"].groupby(cells(known)).sum()
    current = sample["weight"].groupby(cells(sample)).sum()
    return sample["weight"] * (target / current).reindex(cells(sample)).to_numpy()


# Definition: docs/method.md §5, not part of the pre-set test
def interaction_run(bank, mats, sample, index, withheld):
    """Point estimates at B = 1 with rich models that add pills x old, low income x old
    and middle income x old. The twin, and so its decisions, stay as they are."""
    old = (sample["age"] >= config.OLD_AGE).to_numpy(dtype=float)
    extra = np.column_stack([sample["bp_pills"].to_numpy(dtype=float) * old,
                             (sample["income_group"] == "low").to_numpy(dtype=float) * old,
                             (sample["income_group"] == "middle").to_numpy(dtype=float) * old])
    y = sample["diabetes"].to_numpy(dtype=float)
    weight = sample["weight"].to_numpy(dtype=float)
    fitted, wider = dict(bank.models), dict(mats)
    for subset in SUBSETS:
        key = models.ModelBank.key(RICH, subset)
        own, fixed = mats[key]
        wider[key] = (np.hstack([own, extra]), [np.hstack([X, extra]) for X in fixed])
        columns = bank.models[key].columns + ["bp_pills_x_old", "income_low_x_old",
                                              "income_mid_x_old"]
        fitted[key] = models.LogitModel(columns, survey.fit_logit(wider[key][0], y, weight))
    parts = vector_parts(models.ModelBank(fitted, bank.outcome), wider, index)
    return _headline(parts, withheld, weight, y)
