"""Write and print the main estimates: python -m twinprior results.

Downloads NHANES if needed, runs results.analyse, writes results.json and
results.md and prints a short summary. Only aggregate numbers are written:
no per-person value and no SEQN.
"""
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels

from twinprior import config, nhanes, results, text

# §1: expected size of the common sample on the real data.
EXPECTED_N = 4607
EXPECTED_CASES = 755

# Statistic name -> label, in the order of results.statistics.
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

# Point-estimate sensitivity runs in results.json: key -> (title, short name, note).
SENSITIVITY_RUNS = {
    "sensitivity_wtmec2yr": ("exam weight WTMEC2YR", "WTMEC2YR",
                             "Same people; all models refitted with WTMEC2YR (§1)."),
    "sensitivity_interactions": (
        "age interactions in the rich model", "age interactions (not pre-set)",
        results.NOT_PRESET + " The rich models also have pills × old, low income × old and "
        "middle income × old; the twin and its decisions are unchanged."),
    "sensitivity_poststratified": (
        "post-stratified weights", "post-stratified (not pre-set)",
        results.NOT_PRESET + " Same people; WTPH2YR scaled so that each age × sex cell has the "
        "weight total of all adults with a known diabetes status (§1), and all models "
        "refitted."),
}

# What changed after the exploratory run (docs/method.md status line).
CHANGES_NOTE = ("The claim and decision rule (§5) have not changed since 4 December 2026; after "
                "the main run, the raw-scale interval for shares at 0% or 100% (§4) was added, "
                "and so were point estimates that are not part of the pre-set test (§5).")

# Markdown mark for a share whose CI uses the raw-scale fallback (§4).
RAW_MARK = "†"
RAW_NOTE = ("The share is 0% or 100% in the full sample or in at least one replicate, where "
            "the logit is undefined. So its CI is estimate ± t × SE on the raw scale, cut off "
            "at 0% and 100% (scale \"raw\" in results.json). For an estimate of 0% this gives "
            "0% to t × SE.")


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


def _bits(value):
    """Two decimals, with the same minus sign (−) as the README."""
    return f"{value:.2f}".replace("-", "−")


def _pct(value):
    return f"{100 * value:.1f}%"


def _show(name, entry):
    """(estimate, CI) as text, in % for shares and bits (with factor) otherwise."""
    if results.is_share(name):
        ci = f"{_pct(entry['ci_low'])} to {_pct(entry['ci_high'])}"
        return _pct(entry["estimate"]), ci + (f" {RAW_MARK}" if entry["scale"] == "raw" else "")
    estimate = _bits(entry["estimate"])
    ci = f"{_bits(entry['ci_low'])} to {_bits(entry['ci_high'])}"
    if "factor" in entry:
        f = entry["factor"]
        estimate += f" (×{f['estimate']:.2f})"
        ci += f" (×{f['ci_low']:.2f} to ×{f['ci_high']:.2f})"
    return estimate, ci


def decision_lines(result):
    """The §5 decision and the statistics also reported next to it, as sentences."""
    stats = result["limits"][f"{results.DECISION_LIMIT:g}"]
    q95, know, share = stats["delta_q95"], stats["know_q95"], stats["share_know_ge_1"]
    return [
        f"Decision (§5, B = 1, Q95 of Δ against 1 bit): {result['decision']['result']}. "
        f"Q95(Δ) = {_bits(q95['estimate'])} bits, 95% CI {_bits(q95['ci_low'])} to "
        f"{_bits(q95['ci_high'])}.",
        f"Also reported (§5): Q95(KNOW) = {_bits(know['estimate'])} bits, 95% CI "
        f"{_bits(know['ci_low'])} to {_bits(know['ci_high'])}; share with KNOW ≥ 1 bit "
        f"(under the model, income and blood-pressure pills alone raise the odds of "
        f"diabetes by at least 1 bit, at least doubling them: at least the whole default "
        f"limit) = "
        f"{_pct(share['estimate'])}, 95% CI {_pct(share['ci_low'])} to "
        f"{_pct(share['ci_high'])}.",
        f"{results.NOT_PRESET} {_gap_source_line(result['gap_source'])}",
    ]


def _gap_source_line(source):
    """Where the gap comes from, in words (point estimates).

    The conclusion is stated only when the numbers support it: Q95(REL - REP) < 0
    and nobody with delta >= 1 bit has KNOW < 1 bit or REL >= REP.
    """
    q95, without_know = source["rel_minus_rep_q95"], source["share_delta_ge_1_know_below_1"]
    rel_at_least = source["share_delta_ge_1_rel_at_least_rep"]
    line = (f"Where the gap comes from (point estimates, limit of "
            f"{text.bits(source['limit'])}): "
            f"Q95(REL − REP) = {_bits(q95)} bits, and REL ≤ REP for "
            f"{_pct(source['share_rel_within_rep'])} of adults.")
    if q95 < 0 and without_know == 0 and rel_at_least == 0:
        return (f"{line} So REL is at least {_bits(-q95)} bits below REP for 95% of adults "
                "(REL: what the releases add for a recipient who also knows income and "
                "blood-pressure pills; REP: the twin's reported bound). Every adult with "
                "Δ ≥ 1 bit has KNOW ≥ 1 bit and REL below REP, so their gap is smaller than "
                "KNOW: the top of the gap comes from what the recipient already knows, not "
                "from the releases.")
    return (f"{line} Among all adults, {_pct(without_know)} have Δ ≥ 1 bit with KNOW < 1 bit, "
            f"and {_pct(rel_at_least)} have Δ ≥ 1 bit with REL ≥ REP.")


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
            "Release decisions withheld, all indicators: with the twin fitted once, everyone "
            "withholds the same number of the 3 indicators at a given limit "
            f"({', '.join(fixed)}). So this share is the same in every replicate and its CI "
            "has zero width.")
    notes += [
        "Some quantiles also have a CI of zero width: when many people share one value, "
        "the quantile can land on it in every replicate. The bound slack is an example, "
        "because it depends only on the fixed twin.",
        "Withheld, each indicator: the twin's decisions depend only on the age and sex "
        "cell, so this CI shows only how the weighted mix of cells changes across "
        "replicates, not uncertainty in the twin's fit.",
        "Share with ε_AZ > B: everyone with the same age and sex cell, income group and "
        "pills has the same ε_AZ, so a refitted rich model can move the whole group across "
        "B at once. The share then jumps, and its CI is unstable.",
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
        "odds ratio (change in log2 odds), not Shannon information; ×F is the factor 2^bits "
        "on the odds. The twin is "
        "fitted once; in each replicate only the rich models are refitted, so the CIs are "
        "conditional on this deployed twin and leave out the uncertainty of its fit. Shares "
        "use the "
        "logit scale for their CI; rows marked † use the raw scale (see below).",
        "",
        f"Common sample: {sample['n']:,} adults, {sample['cases']:,} with diabetes; weighted "
        f"diabetes prevalence {_pct(prev['estimate'])} (95% CI {_pct(prev['ci_low'])} to "
        f"{_pct(prev['ci_high'])}).",
        "",
        "An exploratory run was made while the definitions in docs/method.md were being set. "
        + CHANGES_NOTE,
        "",
        "## Decision and also reported",
        "",
    ]
    for line in decision_lines(result):
        lines += [f"- {line}"]
    lines += ["", "## Reading the intervals", "",
              "Some intervals in the tables below look unusual. This is why:", ""]
    lines += [f"- {note}" for note in reading_notes(result)]
    lines += [f"- {RAW_MARK} {RAW_NOTE}"]
    one = result["limits"][f"{results.DECISION_LIMIT:g}"]
    lines += ["", "## Extra knowledge alone (same at every limit)", ""]
    lines += _table(one, KNOW_STATS)
    for limit, stats in result["limits"].items():
        names = [name for name in LABELS if name not in KNOW_STATS]
        lines += ["", f"## Limit B = {text.bits(float(limit))}", ""]
        lines += _table(stats, names)
    for key, (title, _, note) in SENSITIVITY_RUNS.items():
        sens = result.get(key)
        if not sens:
            continue
        lines += ["", f"## Sensitivity: {title} (B = 1, point estimates)", "", note, "",
                  "| Statistic | Estimate |", "|---|---|"]
        for name in results.SENSITIVITY_STATS:
            value = _pct(sens[name]) if results.is_share(name) else _bits(sens[name])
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
        q95_text = (f"{_bits(q95['estimate'])} ({_bits(q95['ci_low'])} to "
                    f"{_bits(q95['ci_high'])})")
        share_text = (f"{_pct(share['estimate'])} ({_pct(share['ci_low'])} to "
                      f"{_pct(share['ci_high'])})")
        lines.append(
            f"{limit:>4}  {_bits(stats['delta_q50']['estimate']):>6}  {q95_text:<20} "
            f"{q95['factor']['estimate']:>5.2f}  {share_text:<21} "
            f"{_pct(stats['withheld_overall']['estimate']):>8}")
    one = result["limits"][f"{results.DECISION_LIMIT:g}"]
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
    lines.append("")
    for key, (_, short, _) in SENSITIVITY_RUNS.items():
        sens = result.get(key)
        if sens:
            lines += text.wrap(
                f"Sensitivity, {short} at B = 1: Q95(Δ) {_bits(sens['delta_q95'])} bits, "
                f"share Δ ≥ 1 {_pct(sens['share_delta_ge_1'])}, share KNOW ≥ 1 "
                f"{_pct(sens['share_know_ge_1'])}, withheld {_pct(sens['withheld_overall'])}.")
    return lines


def write(result, out_dir, manifest):
    """Write results.json and results.md into out_dir; return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "population": "US civilian non-institutionalised adults aged 20+, NHANES "
                      "2021-2023, complete cases (docs/method.md §1)",
        "weight": "WTPH2YR",
        "note": "An exploratory run was made while the definitions were being set "
                "(docs/method.md §5). " + CHANGES_NOTE,
        "se_note": "se is on the stated scale: logit for scale \"logit\", the "
                   "proportion for scale \"raw\", bits for scale \"bits\".",
        **result,
        "nhanes_files": manifest.to_dict("records"),
        "software": software(),
    }
    json_path, md_path = out_dir / "results.json", out_dir / "results.md"
    json_path.write_text(json.dumps(_rounded(data), indent=1, ensure_ascii=False) + "\n",
                         encoding="utf-8", newline="\n")
    md_path.write_text(markdown(result), encoding="utf-8", newline="\n")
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


def main(raw_dir=config.RAW_DIR, out_dir=config.RESULTS_DIR, limits=results.LIMITS):
    """Download NHANES if needed, estimate, write the results and print a summary."""
    start = time.monotonic()
    nhanes.download(raw_dir=raw_dir)
    frame = nhanes.build_frame(nhanes.load_raw(raw_dir))
    manifest = nhanes.file_manifest(raw_dir)
    warnings = manifest_warnings(Path(out_dir) / "results.json", manifest)
    result = results.analyse(frame, limits)
    json_path, md_path = write(result, out_dir, manifest)
    for line in summary(result):
        print(line)
    for warning in warnings:
        print("\n".join(text.wrap(warning)))
    print(f"Written to {text.shown(json_path)} and {text.shown(md_path)} "
          f"in {time.monotonic() - start:.0f} s.")
    return 0
