# Results

Produced by `make results` (`python -m twinprior results`); definitions in [docs/method.md](../docs/method.md). All numbers are population-level and model-based, for US civilian non-institutionalised adults aged 20 and over, NHANES 2021–2023, complete cases (§1). They are weighted with WTPH2YR; 95% CIs use Fay BRR with 16 replicates and 15 degrees of freedom (§4). Bits are log2 of an odds ratio (change in log2 odds), not Shannon information; ×F is the factor 2^bits on the odds. The twin is fitted once; in each replicate only the rich models are refitted, so the CIs are conditional on this deployed twin and leave out the uncertainty of its fit. Shares use the logit scale for their CI; rows marked † use the raw scale (see below).

Common sample: 4,607 adults, 755 with diabetes; weighted diabetes prevalence 13.6% (95% CI 11.9% to 15.5%).

An exploratory run was made while the definitions in docs/method.md were being set. The claim and decision rule (§5) have not changed since 4 December 2026; after the main run, the raw-scale interval for shares at 0% or 100% (§4) was added, and so were point estimates that are not part of the pre-set test (§5).

## Decision and also reported

- Decision (§5, B = 1, Q95 of Δ against 1 bit): inconclusive. Q95(Δ) = 0.84 bits, 95% CI 0.51 to 1.18.
- Also reported (§5): Q95(KNOW) = 1.45 bits, 95% CI 1.11 to 1.80; share with KNOW ≥ 1 bit (under the model, income and pills alone raise the odds of diabetes by at least 1 bit, at least doubling them: at least the whole default limit) = 12.9%, 95% CI 6.9% to 22.8%.
- Not part of the pre-set test (§5), added after the main run. Where the gap comes from (point estimates, limit of 1 bit): Q95(REL − REP) = −0.15 bits, and REL ≤ REP for 98.0% of adults. So for 95% of adults the releases raise the odds by at least 0.15 bits less than the twin's bound. Every adult with Δ ≥ 1 bit has KNOW ≥ 1 bit and REL below REP, so their gap is smaller than KNOW: the top of the gap comes from what the recipient already knows, not from the releases.

## Reading the intervals

- Every person withholds the same number of the 3 indicators at a given limit (2 at B = 0.5 bits, 1 at B = 1 bit, 0 at B = 2 bits), under the twin fitted once. So the overall withheld share is the same in every replicate and its CI has zero width.
- Quantiles that sit on a value shared by many people, such as those of the bound slack, which depends only on the fixed twin, can also be the same in every replicate and have a CI of zero width.
- The withheld share of each indicator depends only on the fixed twin decisions, which depend only on the age and sex cell. Its CI reflects only how the weighted age–sex mix changes across replicates, not uncertainty in the twin fit.
- The share with ε_AZ > B counts people above a threshold. It jumps when a refitted rich model moves a whole group (same age–sex cell, income group and pills) across B, so its CI is unstable.
- † The share is 0% or 100% in the full sample or in a replicate, so it has no logit: its CI is the symmetric interval estimate ± t × SE on the raw scale, cut off at 0% or 100% (scale "raw" in results.json). For an estimate of 0%, the CI is 0% to t × SE: the symmetric interval with its lower half cut off.

## Extra knowledge alone (same at every limit)

| Statistic | Estimate | 95% CI |
|---|---|---|
| KNOW, median (bits) | −0.04 | −0.56 to 0.47 |
| KNOW, 95th percentile (bits) | 1.45 | 1.11 to 1.80 |
| \|KNOW\|, median (bits) | 0.80 | 0.21 to 1.40 |
| \|KNOW\|, 95th percentile (bits) | 1.68 | 1.21 to 2.15 |
| Share with KNOW ≥ 1 bit | 12.9% | 6.9% to 22.8% |

## Limit B = 0.5 bits

| Statistic | Estimate | 95% CI |
|---|---|---|
| Gap Δ = TOT − REP, median (bits) | −0.13 (×0.91) | −0.72 to 0.46 (×0.61 to ×1.38) |
| Gap Δ, 95th percentile (bits) | 1.33 (×2.52) | 0.91 to 1.75 (×1.88 to ×3.38) |
| Share with Δ ≥ 1 bit | 10.7% | 6.4% to 17.3% |
| Two-sided gap \|TOT\| − REP, median (bits) | 0.57 | 0.26 to 0.89 |
| Two-sided gap \|TOT\| − REP, 95th percentile (bits) | 1.50 | 1.02 to 1.99 |
| Part (b) REL − rep, median (bits) | −0.01 | −0.07 to 0.05 |
| Part (b) REL − rep, 95th percentile (bits) | 0.11 | −0.23 to 0.45 |
| Bound slack rep − REP, median (bits) | −0.08 | −0.09 to −0.08 |
| Bound slack rep − REP, 95th percentile (bits) | −0.06 | −0.07 to −0.04 |
| Bound gap ε_AZ − ε_A, median (bits) | −0.06 | −0.67 to 0.55 |
| Bound gap ε_AZ − ε_A, 95th percentile (bits) | 0.34 | −0.09 to 0.76 |
| Share with ε_AZ > B | 0.0% | 0.0% to 29.4% † |
| Release decisions withheld, all indicators | 66.7% | 66.7% to 66.7% |
| Withheld: bmi_over_30 | 100.0% | 100.0% to 100.0% † |
| Withheld: high_bp | 69.1% | 66.7% to 71.4% |
| Withheld: high_chol | 30.9% | 28.6% to 33.3% |

† The share is 0% or 100% in the full sample or in a replicate, so it has no logit: its CI is the symmetric interval estimate ± t × SE on the raw scale, cut off at 0% or 100% (scale "raw" in results.json). For an estimate of 0%, the CI is 0% to t × SE: the symmetric interval with its lower half cut off.

## Limit B = 1 bit

| Statistic | Estimate | 95% CI |
|---|---|---|
| Gap Δ = TOT − REP, median (bits) | −0.92 (×0.53) | −1.45 to −0.38 (×0.37 to ×0.77) |
| Gap Δ, 95th percentile (bits) | 0.84 (×1.79) | 0.51 to 1.18 (×1.42 to ×2.26) |
| Share with Δ ≥ 1 bit | 2.4% | 0.3% to 15.4% |
| Two-sided gap \|TOT\| − REP, median (bits) | −0.02 | −0.32 to 0.28 |
| Two-sided gap \|TOT\| − REP, 95th percentile (bits) | 1.09 | 0.61 to 1.56 |
| Part (b) REL − rep, median (bits) | 0.02 | −0.11 to 0.14 |
| Part (b) REL − rep, 95th percentile (bits) | 0.34 | 0.15 to 0.53 |
| Bound slack rep − REP, median (bits) | −0.92 | −0.92 to −0.92 |
| Bound slack rep − REP, 95th percentile (bits) | 0.00 | 0.00 to 0.00 |
| Bound gap ε_AZ − ε_A, median (bits) | −0.19 | −0.89 to 0.51 |
| Bound gap ε_AZ − ε_A, 95th percentile (bits) | 0.15 | −0.24 to 0.54 |
| Share with ε_AZ > B | 3.6% | 0.0% to 25.2% † |
| Release decisions withheld, all indicators | 33.3% | 33.3% to 33.3% |
| Withheld: bmi_over_30 | 69.1% | 66.7% to 71.4% |
| Withheld: high_bp | 0.0% | 0.0% to 0.0% † |
| Withheld: high_chol | 30.9% | 28.6% to 33.3% |

† The share is 0% or 100% in the full sample or in a replicate, so it has no logit: its CI is the symmetric interval estimate ± t × SE on the raw scale, cut off at 0% or 100% (scale "raw" in results.json). For an estimate of 0%, the CI is 0% to t × SE: the symmetric interval with its lower half cut off.

## Limit B = 2 bits

| Statistic | Estimate | 95% CI |
|---|---|---|
| Gap Δ = TOT − REP, median (bits) | −2.04 (×0.24) | −2.42 to −1.65 (×0.19 to ×0.32) |
| Gap Δ, 95th percentile (bits) | 0.37 (×1.29) | 0.02 to 0.73 (×1.01 to ×1.65) |
| Share with Δ ≥ 1 bit | 0.5% | 0.0% to 9.5% |
| Two-sided gap \|TOT\| − REP, median (bits) | −0.47 | −0.81 to −0.13 |
| Two-sided gap \|TOT\| − REP, 95th percentile (bits) | 0.87 | 0.37 to 1.37 |
| Part (b) REL − rep, median (bits) | 0.12 | −0.11 to 0.35 |
| Part (b) REL − rep, 95th percentile (bits) | 0.39 | 0.06 to 0.72 |
| Bound slack rep − REP, median (bits) | −1.88 | −2.08 to −1.68 |
| Bound slack rep − REP, 95th percentile (bits) | −0.31 | −0.31 to −0.31 |
| Bound gap ε_AZ − ε_A, median (bits) | −0.20 | −0.99 to 0.59 |
| Bound gap ε_AZ − ε_A, 95th percentile (bits) | 0.07 | −0.67 to 0.80 |
| Share with ε_AZ > B | 0.0% | 0.0% to 0.0% † |
| Release decisions withheld, all indicators | 0.0% | 0.0% to 0.0% † |
| Withheld: bmi_over_30 | 0.0% | 0.0% to 0.0% † |
| Withheld: high_bp | 0.0% | 0.0% to 0.0% † |
| Withheld: high_chol | 0.0% | 0.0% to 0.0% † |

† The share is 0% or 100% in the full sample or in a replicate, so it has no logit: its CI is the symmetric interval estimate ± t × SE on the raw scale, cut off at 0% or 100% (scale "raw" in results.json). For an estimate of 0%, the CI is 0% to t × SE: the symmetric interval with its lower half cut off.

## Sensitivity: exam weight WTMEC2YR (B = 1, point estimates)

Same people; all models refitted with WTMEC2YR (§1).

| Statistic | Estimate |
|---|---|
| Gap Δ = TOT − REP, median (bits) | −0.92 |
| Gap Δ, 95th percentile (bits) | 0.87 |
| Share with Δ ≥ 1 bit | 2.4% |
| KNOW, 95th percentile (bits) | 1.47 |
| Share with KNOW ≥ 1 bit | 12.8% |
| Release decisions withheld, all indicators | 33.3% |
| Weighted diabetes prevalence | 13.5% |

## Sensitivity: age interactions in the rich model (B = 1, point estimates)

Not part of the pre-set test (§5), added after the main run. The rich models also have pills × old, low income × old and middle income × old; the twin and its decisions are unchanged.

| Statistic | Estimate |
|---|---|
| Gap Δ = TOT − REP, median (bits) | −0.86 |
| Gap Δ, 95th percentile (bits) | 1.01 |
| Share with Δ ≥ 1 bit | 5.3% |
| KNOW, 95th percentile (bits) | 1.67 |
| Share with KNOW ≥ 1 bit | 8.8% |
| Release decisions withheld, all indicators | 33.3% |
| Weighted diabetes prevalence | 13.6% |

## Sensitivity: post-stratified weights (B = 1, point estimates)

Not part of the pre-set test (§5), added after the main run. Same people; WTPH2YR scaled so that each age × sex cell has the weight total of all adults with a known diabetes status (§1), and all models refitted.

| Statistic | Estimate |
|---|---|
| Gap Δ = TOT − REP, median (bits) | −0.96 |
| Gap Δ, 95th percentile (bits) | 0.85 |
| Share with Δ ≥ 1 bit | 2.6% |
| KNOW, 95th percentile (bits) | 1.46 |
| Share with KNOW ≥ 1 bit | 12.7% |
| Release decisions withheld, all indicators | 33.3% |
| Weighted diabetes prevalence | 13.5% |
