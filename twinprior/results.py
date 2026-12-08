"""Main estimates on NHANES 2021-2023: python -m twinprior results.

Definition: docs/method.md §1, §3, §4, §5

Steps: download NHANES if needed, build the common complete-case sample
(§1), fit the model bank once on the full weights, run the twin's filter
and the split of §3 for every person at each limit, and summarise them with
weighted shares and quantiles. 95% CIs come from Fay BRR (§4): in each
replicate only the rich models are refitted; the twin's decisions (S, REP,
rep and P(D | a)) stay as fitted on the full weights.

Only aggregate numbers are written: no per-person value and no SEQN.
"""
import itertools
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.stats
import statsmodels

from twinprior import budget, config, features, leakage, models, nhanes, survey, text

TWIN, RICH = leakage.TWIN, leakage.RICH
KNOWLEDGE_SETS = (TWIN, RICH)
SUBSETS = models.subsets(config.INDICATORS)
LIMITS = (0.5, 1.0, 2.0)          # §2: strict, default, loose
RHO = 0.5                         # §4: Fay's rho
LN2 = math.log(2)

# §1: expected size of the common sample on the real data.
EXPECTED_N = 4607
EXPECTED_CASES = 755

# §5: the decision is on Q95(Δ) at B = 1 against 1 bit.
DECISION_LIMIT = 1.0
DECISION_BITS = 1.0
# §5 "also reported", next to the decision; no decision rule applies to them.
ALSO_REPORTED = ("know_q95", "share_know_ge_1")

# The parts of leakage.decompose used here.
PARTS = ("know", "rel", "tot", "rep", "REP", "delta", "delta_abs", "part_b", "slack",
         "bound_rich")

# Statistic name -> label. Names starting with "share_" or "withheld_" are
# proportions (CI on the logit scale, §4); the others are in bits.
LABELS = {
    "delta_q50": "Gap Δ = TOT − REP, median (bits)",
    "delta_q95": "Gap Δ, 95th percentile (bits)",
    "share_delta_ge_1": "Share with Δ ≥ 1 bit",
    "delta_abs_q50": "Two-sided gap |TOT| − REP, median (bits)",
    "delta_abs_q95": "Two-sided gap |TOT| − REP, 95th percentile (bits)",
    "know_q50": "KNOW, median (bits)",
    "know_q95": "KNOW, 95th percentile (bits)",
    "know_abs_q50": "|KNOW|, median (bits)",
    "know_abs_q95": "|KNOW|, 95th percentile (bits)",
    "share_know_ge_1": "Share with KNOW ≥ 1 bit",
    "part_b_q50": "Part (b) REL − rep, median (bits)",
    "part_b_q95": "Part (b) REL − rep, 95th percentile (bits)",
    "slack_q50": "Bound slack rep − REP, median (bits)",
    "slack_q95": "Bound slack rep − REP, 95th percentile (bits)",
    "bound_gap_q50": "Bound gap ε_AZ − ε_A, median (bits)",
    "bound_gap_q95": "Bound gap ε_AZ − ε_A, 95th percentile (bits)",
    "share_bound_rich_over_limit": "Share with ε_AZ > B",
    "withheld_overall": "Release decisions withheld, all indicators",
    **{f"withheld_{name}": f"Withheld: {name}" for name in config.INDICATORS},
}
# These do not depend on the limit: KNOW compares two models with no release.
KNOW_STATS = ("know_q50", "know_q95", "know_abs_q50", "know_abs_q95", "share_know_ge_1")
# Headline numbers for the WTMEC2YR sensitivity run (§1).
SENSITIVITY_STATS = ("delta_q50", "delta_q95", "share_delta_ge_1", "know_q95",
                     "share_know_ge_1", "withheld_overall")


# Markdown mark for a share whose CI uses the raw-scale fallback (§4).
RAW_MARK = "†"
RAW_NOTE = ("The share is 0% or 100% in the full sample or in a replicate, so it has no "
            "logit: its CI is on the raw scale, clipped to 0–100% (scale \"raw\" in "
            "results.json).")


def is_share(name):
    return name.startswith(("share_", "withheld_"))


def _logit(p):
    return math.log(p) - math.log1p(-p)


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
    for knowledge in KNOWLEDGE_SETS:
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
    """Weighted statistics of one limit; see LABELS."""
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
        se, low, high = survey.brr_ci([_logit(v) for v in replicates], _logit(full), RHO, df=df)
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


def analyse(frame, limits=LIMITS, sensitivity=True):
    """All estimates and CIs for an analysis frame (nhanes.build_frame).

    Returns a dict of aggregate numbers only.
    """
    sample = models.common_sample(frame, KNOWLEDGE_SETS, config.INDICATORS).reset_index(drop=True)
    y = sample["diabetes"].to_numpy(dtype=float)
    weight = sample["weight"].to_numpy(dtype=float)
    df = survey.design_df(sample)
    bank = models.fit_bank(sample, KNOWLEDGE_SETS, config.INDICATORS)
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

    result["decision"] = decision(result["limits"][f"{DECISION_LIMIT:g}"])
    if sensitivity and "weight_mec" in sample:
        result["sensitivity_wtmec2yr"] = sensitivity_run(sample)
    return result


def decision(stats):
    """§5 decision on Q95(Δ) at B = 1, and the names of the statistics also reported."""
    q95 = stats["delta_q95"]
    return {"statistic": "delta_q95", "limit": DECISION_LIMIT, "threshold": DECISION_BITS,
            "result": decide(q95["ci_low"], q95["ci_high"], DECISION_BITS),
            "also_reported": list(ALSO_REPORTED)}


def sensitivity_run(sample):
    """Point estimates at B = 1 with the exam weight WTMEC2YR (§1), same people."""
    weight = sample["weight_mec"].to_numpy(dtype=float)
    bank = models.fit_bank(sample, KNOWLEDGE_SETS, config.INDICATORS, weight_col="weight_mec")
    parts, _, withheld = person_parts(bank, sample, DECISION_LIMIT)
    stats = statistics(parts, withheld, weight, DECISION_LIMIT)
    out = {name: float(stats[name]) for name in SENSITIVITY_STATS}
    out["prevalence_diabetes"] = float(np.average(sample["diabetes"], weights=weight))
    out["limit"] = DECISION_LIMIT
    return out


def _rounded(value):
    """Round floats to 6 decimals so the file is stable across runs."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def software():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__}


# Text output ---------------------------------------------------------------

def _bits(value):
    return f"{value:.2f}"


def _pct(value):
    return f"{100 * value:.1f}%"


def _show(name, entry):
    """(estimate, CI) as text, in % for shares and bits (with factor) otherwise."""
    if is_share(name):
        ci = f"{_pct(entry['ci_low'])} to {_pct(entry['ci_high'])}"
        return _pct(entry["estimate"]), ci + (f" {RAW_MARK}" if entry["scale"] == "raw" else "")
    estimate, ci = _bits(entry["estimate"]), f"{_bits(entry['ci_low'])} to {_bits(entry['ci_high'])}"
    if "factor" in entry:
        f = entry["factor"]
        estimate += f" (×{f['estimate']:.2f})"
        ci += f" (×{f['ci_low']:.2f} to ×{f['ci_high']:.2f})"
    return estimate, ci


def decision_lines(result):
    """The §5 decision and the statistics also reported next to it, as sentences."""
    stats = result["limits"][f"{DECISION_LIMIT:g}"]
    q95, know, share = stats["delta_q95"], stats["know_q95"], stats["share_know_ge_1"]
    return [
        f"Decision (§5, B = 1, Q95 of Δ against 1 bit): {result['decision']['result']}. "
        f"Q95(Δ) = {_bits(q95['estimate'])} bits, 95% CI {_bits(q95['ci_low'])} to "
        f"{_bits(q95['ci_high'])}.",
        f"Also reported (§5): Q95(KNOW) = {_bits(know['estimate'])} bits, 95% CI "
        f"{_bits(know['ci_low'])} to {_bits(know['ci_high'])}; share with KNOW ≥ 1 bit "
        f"(extra knowledge alone exceeds the whole default limit) = "
        f"{_pct(share['estimate'])}, 95% CI {_pct(share['ci_low'])} to "
        f"{_pct(share['ci_high'])}.",
    ]


def _cell(label):
    """A label for a Markdown table cell (| would end the cell)."""
    return label.replace("|", "\\|")


def _table(stats, names):
    """A Markdown table, with a footnote if a row uses the raw-scale fallback."""
    lines = ["| Statistic | Estimate | 95% CI |", "|---|---|---|"]
    for name in names:
        estimate, ci = _show(name, stats[name])
        lines.append(f"| {_cell(LABELS[name])} | {estimate} | {ci} |")
    if any(stats[name]["scale"] == "raw" for name in names):
        lines += ["", f"{RAW_MARK} {RAW_NOTE}"]
    return lines


def reading_notes(result):
    """Plain sentences on CIs of zero width and on jumpy shares."""
    fixed = [f"{counts[0]} at B = {text.bits(float(limit))}"
             for limit, counts in result["withheld_counts"].items() if len(counts) == 1]
    notes = []
    if fixed:
        notes.append(
            "Every person withholds the same number of the 3 indicators at a given limit "
            f"({', '.join(fixed)}), under the twin fitted once. So the overall withheld "
            "share is the same in every replicate and its CI has zero width.")
    notes += [
        "Quantiles that sit on a value shared by many people, such as those of the bound "
        "slack, which depends only on the fixed twin, can also be the same in every "
        "replicate and have a CI of zero width.",
        "The withheld share of each indicator depends only on the fixed twin decisions, "
        "which depend only on the age and sex cell. Its CI reflects only how the weighted "
        "age–sex mix changes across replicates, not uncertainty in the twin fit.",
        "The share with ε_AZ > B counts people above a threshold. It jumps when a "
        "refitted rich model moves a whole group (same age–sex cell, income group and "
        "pills) across B, so its CI is unstable.",
    ]
    return notes


def markdown(result):
    """results.md: short, plain English, aggregate numbers only."""
    sample = result["sample"]
    prev = sample["prevalence_diabetes"]
    lines = [
        "# Results",
        "",
        "Produced by `make results` (`python -m twinprior results`); definitions in "
        "[docs/method.md](../docs/method.md). All numbers are population-level and "
        "model-based, for US civilian non-institutionalised adults aged 20 and over, "
        "NHANES 2021–2023, complete cases (§1). They are weighted with WTPH2YR; 95% CIs "
        "use Fay BRR with 16 replicates and 15 degrees of freedom (§4). Bits are log2 of an "
        "odds ratio (change in log2 odds); ×F is the factor 2^bits on the odds. The twin is "
        "fitted once; in each replicate only the rich models are refitted. Shares use the "
        "logit scale for their CI; rows marked † use the raw scale (see below).",
        "",
        f"Common sample: {sample['n']:,} adults, {sample['cases']:,} with diabetes; weighted "
        f"diabetes prevalence {_pct(prev['estimate'])} (95% CI {_pct(prev['ci_low'])} to "
        f"{_pct(prev['ci_high'])}).",
        "",
        "An exploratory run was made while the definitions in docs/method.md were being set. "
        "The claim and decision rule (§5) have not changed since 4 December 2026; after the "
        "main run, only the raw-scale interval for shares at 0% or 100% (§4) was added.",
        "",
        "## Decision and also reported",
        "",
    ]
    for line in decision_lines(result):
        lines += [f"- {line}"]
    lines += ["", "## Reading the intervals", ""]
    lines += [f"- {note}" for note in reading_notes(result)]
    lines += [f"- {RAW_MARK} {RAW_NOTE}"]
    one = result["limits"][f"{DECISION_LIMIT:g}"]
    lines += ["", "## Extra knowledge alone (same at every limit)", ""]
    lines += _table(one, KNOW_STATS)
    for limit, stats in result["limits"].items():
        names = [name for name in LABELS if name not in KNOW_STATS]
        lines += ["", f"## Limit B = {text.bits(float(limit))}", ""]
        lines += _table(stats, names)
    sens = result.get("sensitivity_wtmec2yr")
    if sens:
        lines += ["", "## Sensitivity: exam weight WTMEC2YR (B = 1, point estimates)", "",
                  "Same people; all models refitted with WTMEC2YR (§1).", "",
                  "| Statistic | Estimate |", "|---|---|"]
        for name in SENSITIVITY_STATS:
            value = _pct(sens[name]) if is_share(name) else _bits(sens[name])
            lines.append(f"| {_cell(LABELS[name])} | {value} |")
        lines.append(f"| Weighted diabetes prevalence | {_pct(sens['prevalence_diabetes'])} |")
    return "\n".join(lines) + "\n"


def summary(result):
    """Compact terminal summary (at most 40 lines of at most text.WIDTH characters)."""
    sample = result["sample"]
    prev = sample["prevalence_diabetes"]
    ok = (sample["n"], sample["cases"]) == (EXPECTED_N, EXPECTED_CASES)
    lines = [
        f"Common sample: n = {sample['n']:,}, {sample['cases']:,} with diabetes "
        f"({'as expected' if ok else f'expected {EXPECTED_N:,} and {EXPECTED_CASES:,}'}).",
        f"Weighted diabetes prevalence {_pct(prev['estimate'])} "
        f"(95% CI {_pct(prev['ci_low'])} to {_pct(prev['ci_high'])}).",
        "",
        f"{'B':>4}  {'Q50 Δ':>6}  {'Q95 Δ (95% CI)':<20} {'F95':>5}  "
        f"{'Δ ≥ 1 (95% CI)':<21} {'withheld':>8}",
    ]
    for limit, stats in result["limits"].items():
        q95, share = stats["delta_q95"], stats["share_delta_ge_1"]
        lines.append(
            f"{limit:>4}  {_bits(stats['delta_q50']['estimate']):>6}  "
            f"{_bits(q95['estimate']) + ' (' + _bits(q95['ci_low']) + ' to ' + _bits(q95['ci_high']) + ')':<20} "
            f"{q95['factor']['estimate']:>5.2f}  "
            f"{_pct(share['estimate']) + ' (' + _pct(share['ci_low']) + ' to ' + _pct(share['ci_high']) + ')':<21} "
            f"{_pct(stats['withheld_overall']['estimate']):>8}")
    one = result["limits"][f"{DECISION_LIMIT:g}"]
    know, share = one["know_q95"], one["share_know_ge_1"]
    lines += [
        "",
        f"KNOW (any limit): Q95 {_bits(know['estimate'])} bits ({_bits(know['ci_low'])} to "
        f"{_bits(know['ci_high'])}), share ≥ 1 bit {_pct(share['estimate'])} "
        f"({_pct(share['ci_low'])} to {_pct(share['ci_high'])}).",
        "",
    ]
    for line in decision_lines(result):
        lines += text.wrap(line)
    sens = result.get("sensitivity_wtmec2yr")
    if sens:
        lines += [""] + text.wrap(
            f"Sensitivity, WTMEC2YR at B = 1: Q95(Δ) {_bits(sens['delta_q95'])} bits, "
            f"share Δ ≥ 1 {_pct(sens['share_delta_ge_1'])}, share KNOW ≥ 1 "
            f"{_pct(sens['share_know_ge_1'])}, withheld {_pct(sens['withheld_overall'])}.")
    return lines


def _shown(path):
    """path relative to the working directory if it lies below it, else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def write(result, out_dir, manifest):
    """Write results.json and results.md into out_dir; return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "population": "US civilian non-institutionalised adults aged 20+, NHANES "
                      "2021-2023, complete cases (docs/method.md §1)",
        "weight": "WTPH2YR",
        "note": "An exploratory run was made while the definitions were being set "
                "(docs/method.md §5). The claim and decision rule (§5) have not changed "
                "since 4 December 2026; after the main run, only the raw-scale interval "
                "for shares at 0% or 100% (§4) was added.",
        "se_note": "se is on the stated scale: logit for scale \"logit\", the "
                   "proportion for scale \"raw\", bits for scale \"bits\".",
        **result,
        "nhanes_files": manifest.to_dict("records"),
        "software": software(),
    }
    json_path, md_path = out_dir / "results.json", out_dir / "results.md"
    json_path.write_text(json.dumps(_rounded(data), indent=1, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    md_path.write_text(markdown(result), encoding="utf-8")
    return json_path, md_path


def manifest_warnings(json_path, manifest):
    """Warnings for NHANES files that differ from those of an earlier results.json.

    The CDC may revise a file; then the numbers can change. Returns an empty
    list if there is no earlier results.json or every SHA-256 matches.
    """
    json_path = Path(json_path)
    if not json_path.exists():
        return []
    try:
        earlier = {row["name"]: row["sha256"]
                   for row in json.loads(json_path.read_text(encoding="utf-8"))["nhanes_files"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [f"Warning: cannot read the NHANES file list in {json_path.name} ({error})."]
    changed = [row["name"] for row in manifest.to_dict("records")
               if earlier.get(row["name"]) != row["sha256"]]
    if not changed:
        return []
    return [f"Warning: NHANES file(s) {', '.join(changed)} differ (SHA-256) from those "
            f"used for the earlier {json_path.name}; the CDC may have revised them, so "
            f"numbers may differ."]


def main(raw_dir=config.RAW_DIR, out_dir=config.RESULTS_DIR, limits=LIMITS):
    """Download NHANES if needed, estimate, write the results and print a summary."""
    start = time.monotonic()
    nhanes.download(raw_dir=raw_dir)
    frame = nhanes.build_frame(nhanes.load_raw(raw_dir))
    manifest = nhanes.file_manifest(raw_dir)
    warnings = manifest_warnings(Path(out_dir) / "results.json", manifest)
    result = analyse(frame, limits)
    json_path, md_path = write(result, out_dir, manifest)
    for line in summary(result):
        print(line)
    for warning in warnings:
        print("\n".join(text.wrap(warning)))
    folder = _shown(json_path.parent)
    print(f"Written to {folder}/{json_path.name} and {md_path.name} "
          f"in {time.monotonic() - start:.0f} s.")
    return 0
