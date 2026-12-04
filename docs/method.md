# Method

This document fixes the definitions used by the code. Code comments refer to its sections (§).
Status: draft, to be frozen before the main analysis is run.

## §1 Data

NHANES 2021–2023 (files DEMO_L, DIQ_L, GHB_L, BPQ_L, BMX_L, BPXO_L, TCHOL_L), public data from the National Center for Health Statistics.

- **Sample:** adults with `RIDAGEYR >= 20`, `RIDSTATR == 2` (interviewed and examined) and phlebotomy weight `WTPH2YR > 0`.
- **Weight:** `WTPH2YR`, because the outcome and one indicator come from blood tests. `WTMEC2YR` is used only as a sensitivity check.
  - When reading XPT files with pandas, zero is read as about `5.4e-79`. Weights below 1 are therefore set to 0 before any `> 0` test.
- **Design:** strata `SDMVSTRA` (15 strata) and PSUs `SDMVPSU` (2 per stratum).
- **Diabetes (D):**
  - 1 if `DIQ010 == 1` (told by a doctor) or HbA1c `LBXGH >= 6.5`;
  - 0 if `DIQ010` is 2 or 3 (no or borderline) and `LBXGH < 6.5`;
  - missing otherwise.
- **Income:** poverty income ratio `INDFMPIR`, grouped as low (< 1.3), middle (1.3 to < 3.5) and high (≥ 3.5, reference).
- **Blood-pressure pills:**
  - 1 if `BPQ020 == 1` and `BPQ150 == 1`;
  - 0 if `BPQ020 == 2` (never told of high blood pressure; `BPQ150` is not asked), or if `BPQ020 == 1` and `BPQ150 == 2`;
  - missing otherwise.
- **Indicators the twin can release:**
  - `bmi_over_30`: `BMXBMI >= 30`;
  - `high_bp`: mean of the available `BPXOSY1–3 >= 140` or mean of `BPXODI1–3 >= 90`;
  - `high_chol`: `LBXTC >= 240` mg/dL.
- **Age and sex cells:** ages 20–39, 40–49, 50–59, 60–69 and 70–80, crossed with sex (10 cells); `old` means age ≥ 60.
- **Missing data:** complete cases. Weights are not readjusted for item nonresponse.

## §2 What the twin reports

The twin assumes that a recipient knows only the age and sex cell `a`. Log-odds: `lo(p) = ln(p / (1 − p))`.

- **Twin model** for each released subset `S`: `logit P(D) = cell(a) + Σ_{j∈S} (β_j R_j + γ_j R_j·old)`.
- **Bound for a set of releases:** `ε_A(S; a) = max over r_S of |log2 [odds(D | a, r_S) / odds(D | a)]|`.
  - The maximum runs over all possible released values, so it does not depend on the patient's own values.
  - A refusal therefore reveals nothing.
- **Lifetime budget:** after releases `S_k`, the amount spent is `ε_A(S_k; a)`, taken as at least the amount spent before.
  - Each release is charged the increase.
  - Nothing is ever refunded.
- **Filter:** fixed order BMI → blood pressure → cholesterol. Indicator `j` is released if `ε_A(S ∪ {j}; a) ≤ B`, otherwise it is withheld.
  - Limits: `B` = 0.5 (strict), 1 (default: odds may at most double) and 2 bits (loose).
- **Reported number:** `REP = ε_A(S; a)`. This is what the patient sees and what `verify` recomputes.

## §3 What the recipient can really infer

The recipient also knows `z` = (income group, blood-pressure pills).

- **Rich model:** the twin model plus income (low, middle), pills, and `high_bp × pills` when `high_bp ∈ S`.
- **Part (a), extra knowledge alone:** `KNOW = [lo P(D | a, z) − lo P(D | a)] / ln 2`.
- **Releases given the extra knowledge:** `REL = [lo P(D | a, z, r_S) − lo P(D | a, z)] / ln 2`.
- **Total:** `TOT = KNOW + REL`. This is the recipient's belief relative to the twin's assumed starting point.
- **Gap in bits:** `Δ = TOT − REP`.
  - On the odds scale: `F = 2^Δ` = real odds ÷ the largest odds the twin reported.
- **Exact split:** `Δ = KNOW + (REL − rep) + (rep − REP)`.
  - `rep` is the twin's realised (not worst-case) value for the patient.
  - Part (b) is `REL − rep`, in either direction.
  - The last term is bound slack, ≤ 0 by construction.
- **Direction:** the primary analysis is signed (the recipient's belief that the patient has diabetes goes up). A two-sided version, `|TOT| − REP`, is secondary.
- **Not a claim:** that some people have `KNOW > 0` follows from the model. Only sizes and shares above a threshold are empirical.

## §4 Estimation and uncertainty

- **Fitting:** `statsmodels` GLM Binomial with `freq_weights = w / mean(w)`. Only point estimates are used.
- **Twin fit:** the twin model is fitted once on the full weights, as a deployed system would be. In each replicate only the rich models are refitted.
- **Confidence intervals:** Fay's balanced repeated replication.
  - Hadamard matrix of order 16, ρ = 0.5, 16 replicates.
  - `V = Σ_r (θ_r − θ̂)² / (16 (1 − ρ)²)`.
  - t distribution with 15 degrees of freedom (30 PSUs − 15 strata).
  - Odds ratios on the log scale, proportions on the logit scale.
- **Weighted quantiles:** SAS definition, as in `statsmodels` `DescrStatsW.quantile`.

## §5 Claim and decision rule (draft)

- **Default limit:** `B = 1`.
- **Statistic:** `Q95(Δ)`, the weighted 95th percentile of the gap.
- **Decision:**
  - **supported** if the lower 95% CI bound of `Q95(Δ)` is ≥ 1 bit, meaning that for at least 5% of adults the real odds are at least twice what the twin reported;
  - **refuted** if the upper bound is < 1 bit;
  - **inconclusive** otherwise.
- **Also reported:**
  - the share with `Δ ≥ 1`;
  - the quantiles of each part of the split;
  - the share with `KNOW ≥ 1` (extra knowledge alone exceeds the whole default limit);
  - the share of withheld releases at each limit.

An exploratory run was made while these definitions were being set. This is stated with the results.

## §6 Synthetic population (demo only)

The synthetic population is used only for the demo, never for results.

**Sequential draws** with a fixed seed, fitted on NHANES with `WTPH2YR`:
1. exact age and sex;
2. income group given the cell;
3. pills given cell and income;
4. diabetes given cell, income and pills;
5. BMI indicator given all of the above;
6. blood-pressure indicator given all of the above;
7. cholesterol indicator given all of the above.

**What is published:** only aggregate parameters and the sampled file, with no NHANES identifiers.

**Check:** synthetic prevalences and odds ratios must fall within the NHANES 95% confidence intervals.
