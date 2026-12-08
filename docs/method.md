# Method

This document fixes the definitions used by the code. Code comments refer to its sections (§).
Status: this version was used for results/results.md on 8 December 2026. An exploratory run was made while the definitions were being set. The claim and decision rule (§5) have not changed since 4 December 2026; after the main run, the raw-scale interval for shares at 0% or 100% (§4) was added, and so were point estimates that are not part of the pre-set test (§5). Wording in §1–§5 was clarified without changing any definition. Nothing was preregistered publicly.

## §1 Data

NHANES 2021–2023 (files DEMO_L, DIQ_L, GHB_L, BPQ_L, BMX_L, BPXO_L, TCHOL_L), public data from the National Center for Health Statistics.

- **Sample:** adults with `RIDAGEYR >= 20`, `RIDSTATR == 2` (interviewed and examined) and phlebotomy weight `WTPH2YR > 0`. Pregnant women are not excluded.
- **Weight:** `WTPH2YR`, because the outcome and one indicator come from blood tests. `WTMEC2YR` is used only as a sensitivity check.
  - When reading XPT files with pandas, zero is read as about `5.4e-79`. Weights below 1 are therefore set to 0 before any `> 0` test.
- **Design:** strata `SDMVSTRA` (15 strata) and PSUs `SDMVPSU` (2 per stratum).
- **Diabetes (D):**
  - 1 if `DIQ010 == 1` (told by a doctor) or HbA1c `LBXGH >= 6.5`;
  - 0 if `DIQ010` is 2 or 3 (no or borderline) and `LBXGH < 6.5`;
  - missing otherwise.
  - So diabetes is diagnosed or defined by HbA1c; fasting glucose is not used.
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
- **Missing data:** complete cases. All models (twin and rich, every released subset) are fitted on one common sample: adults with no missing value in diabetes, income group, pills or any of the three indicators. Weights are not readjusted for item nonresponse.
- **Expected sizes (unweighted):** 6,064 examined adults, of whom 5,792 have a positive phlebotomy weight; 5,770 with D (974 cases); 5,026 also with income and pills (846); 4,607 also with all three indicators (755, main analysis).

## §2 What the twin reports

The twin assumes that a recipient knows only the age and sex cell `a`. Log-odds: `lo(p) = ln(p / (1 − p))`. Bits are log2 odds ratios (1 bit doubles the odds), not Shannon information.

- **Twin model** for each released subset `S` (8 subsets, including the empty set, which is the cell term only): `logit P(D) = cell(a) + Σ_{j∈S} (β_j R_j + γ_j R_j·old)`. `P(D | a)` is the empty-set model.
- **Realised value for the patient:** `rep = [lo P(D | a, r_S) − lo P(D | a)] / ln 2`, signed, using the patient's own released values `r_S`.
- **Bound for a set of releases:** `ε_A(S; a) = max over r_S of |log2 [odds(D | a, r_S) / odds(D | a)]|`.
  - The maximum runs over all possible released values, so it does not depend on the patient's own values.
  - A refusal therefore reveals nothing about the patient's health values: the decision depends only on `a` and `S`.
- **Budget:** one per recipient, for one pass of the filter over the three indicators; nothing carries over to a later session. After releases `S_k`, the amount spent is the running maximum `max(ε_A(S_1; a), …, ε_A(S_k; a))` over the release sets so far. A running maximum is needed because the twin model for each subset is fitted separately, so `ε_A` need not grow when an indicator is added.
  - Each release is charged the increase.
  - Nothing is ever refunded.
- **Filter:** start with `S = ∅` (`ε_A(∅; a) = 0`) and go in fixed order BMI → blood pressure → cholesterol. Indicator `j` is released (`S ← S ∪ {j}`) if `ε_A(S ∪ {j}; a) ≤ B`; otherwise it is withheld and the filter moves on to the next indicator.
  - Limits: `B` = 0.5 (strict), 1 (default: odds may at most double) and 2 bits (loose).
- **Reported number:** `REP = ε_A(S; a)` for the final released set `S`. This is what the patient sees and what `verify` recomputes.
  - The amount spent is a running maximum, so spent ≥ REP (both ≤ `B`), with equality unless adding an indicator lowered `ε_A`. The limit applies to the amount spent; the twin reports REP because it is the bound for the set the recipient actually holds.
  - REP bounds the twin model for all of `S` only. Because the subset models are fitted separately, the twin model for a smaller subset of `S` could in principle move the odds more than REP, and neither REP nor the amount spent covers that; in the NHANES 2021–2023 and synthetic fits it does not happen (spent = REP, and no subset of `S` has a larger bound, in every cell at every limit).
- **Log:** the twin's log stores the age and sex cell `a`, not the exact age, because every bound depends only on `a`.

## §3 What a better-informed recipient can infer

The recipient also knows `z` = (income group, blood-pressure pills).

- **Rich model:** the twin model plus income (low, middle), pills, and `high_bp × pills` when `high_bp ∈ S`.
- **Part (a), extra knowledge alone:** `KNOW = [lo P(D | a, z) − lo P(D | a)] / ln 2`.
- **Releases given the extra knowledge:** `REL = [lo P(D | a, z, r_S) − lo P(D | a, z)] / ln 2`.
- **Total:** `TOT = KNOW + REL`. This is the recipient's belief relative to the twin's assumed starting point.
- **Gap in bits:** `Δ = TOT − REP`.
  - On the odds scale: `F = 2^Δ` = the odds a recipient who also knows `z` computes under the rich model ÷ the largest odds the twin's bound allows. These are model-based odds, not the person's true risk.
- **Exact split:** `Δ = KNOW + (REL − rep) + (rep − REP)`.
  - `rep` is the twin's realised (not worst-case) value for the patient.
  - Part (b) is `REL − rep`, in either direction.
  - The last term is bound slack. It is ≤ 0 by construction, because `rep ≤ |rep| ≤ REP` when `rep` and `REP` use the same twin model and the same `S`.
- **Direction:** the primary analysis is signed (the recipient's belief that the patient has diabetes goes up). A two-sided version, `|TOT| − REP`, is secondary.
- **Not a claim:** the cell terms are saturated, so within each cell the weighted mean of `P(D | a, z)` equals `P(D | a)`. Whenever income or pills carry any information, some people therefore have `KNOW > 0` automatically. Only sizes and shares above a threshold are empirical.

## §4 Estimation and uncertainty

- **Fitting:** `statsmodels` GLM Binomial with `freq_weights = w / mean(w)`. Only point estimates are used.
- **Twin fit:** the twin model is fitted once on the full weights, as a deployed system would be. In each replicate only the rich models are refitted, so the CIs are conditional on this deployed twin: they leave out the uncertainty of the twin's own fit.
- **Confidence intervals:** Fay's balanced repeated replication.
  - Hadamard matrix `H = scipy.linalg.hadamard(16)`, ρ = 0.5, 16 replicates (rows `r = 0..15`).
  - Strata sorted by `SDMVSTRA` (173–187) map to columns `k = 1..15`. Column 0 (all ones) is not used.
  - In replicate `r` and stratum `k`, the selected PSU (`SDMVPSU = 1` if `H[r, k] = +1`, else `SDMVPSU = 2`) gets weight × (2 − ρ) = 1.5, and the other PSU gets × ρ = 0.5. No weight is set to zero.
  - Each replicate recomputes every statistic (rich-model fits, weighted shares and quantiles) with the replicate weights. The twin's decisions (`S`, `REP`, `rep` and `P(D | a)`) stay fixed.
  - `V = Σ_r (θ_r − θ̂)² / (16 (1 − ρ)²)`.
  - CI: `θ̂ ± t_{15, 0.975} · √V` (t = 2.131; 15 degrees of freedom = 30 PSUs − 15 strata). Gaps in bits are converted to factors with `2^x` after the CI is computed.
  - Odds ratios on the log scale, proportions on the logit scale.
  - When a share is 0 or 1 in the full sample or in any replicate, its CI is computed on the raw scale and clipped to [0, 1].
- **Weighted quantiles:** SAS definition, as in `statsmodels` `DescrStatsW.quantile`.

## §5 Claim and decision rule

- **Population:** US civilian non-institutionalised adults aged 20 and over, 2021–2023, complete cases (§1).
- **Default limit:** `B = 1`, with the filter order from §2 and the twin fitted once (§4).
- **Statistic:** `Q95(Δ)`, the weighted 95th percentile of the signed gap (§3), not the mean of the worst 5%.
- **Decision:**
  - **supported** if the lower 95% CI bound of `Q95(Δ)` is ≥ 1 bit. That is, the data support that for at least 5% of adults the model-based odds of a recipient who also knows `z` are at least twice the largest odds the twin's bound allows;
  - **refuted** if the upper bound is < 1 bit;
  - **inconclusive** otherwise.
- **Also reported:**
  - the median and `Q95` of `Δ`, in bits and as `F = 2^Δ`;
  - the share with `Δ ≥ 1`;
  - the two-sided version `|TOT| − REP` and the quantiles of `|KNOW|`;
  - the bound gap `ε_AZ(S; a, z) − ε_A(S; a)`, where `ε_AZ(S; a, z) = max over r_S of |log2 [odds(D | a, z, r_S) / odds(D | a, z)]|` is the §2 bound computed with the rich model, measured from the rich starting point `P(D | a, z)` (so it does not include `KNOW`), and the share with `ε_AZ > B`;
  - the quantiles of each part of the split;
  - the share with `KNOW ≥ 1` (extra knowledge alone raises the odds of diabetes by at least the whole default limit);
  - the share of withheld releases at each limit.
- **Not part of the pre-set test** (added after the main run; point estimates at `B = 1`):
  - where the gap comes from: `Q95(REL − REP)`, the share with `REL ≤ REP`, the share with `Δ ≥ 1` but `KNOW < 1`, and the share with `Δ ≥ 1` and `REL ≥ REP`;
  - rich models with three more terms: pills × old, low income × old and middle income × old (the twin is unchanged);
  - post-stratified weights: `WTPH2YR` of the complete cases scaled so that each age and sex cell has the weight total of all adults with a known diabetes status, with all models refitted.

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

Steps 3–7 are weighted logistic models with the age and sex cell and the earlier variables as main effects. The indicator models (steps 5–7) also include `diabetes × old`, and the blood-pressure model (step 6) also includes `pills × diabetes`, because the analysis models in §2 and §3 use the matching terms (`R_j · old`, `high_bp × pills`). The population has N = 20,000 people, drawn with seed 20231.

**What is published:** only aggregate parameters and the sampled file, with no NHANES identifiers.

**Check:** with N ≈ 20,000 synthetic people, each of these must fall within its NHANES 95% confidence interval from §4: the prevalence of diabetes, pills, low income and each of the three indicators; the odds ratios for low income and for pills (adjusted for the age and sex cell and for each other, as in the §3 rich model with no releases); and the odds ratio of diabetes for each indicator.
