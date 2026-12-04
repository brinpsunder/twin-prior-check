"""Survey-weighted logistic regression and design-based variance.

NHANES is a complex survey: people are sampled in pseudo-PSUs (SDMVPSU)
inside pseudo-strata (SDMVSTRA) with unequal weights. Point estimates use
the weights; variances use the design, either by Fay's balanced repeated
replication (BRR) or by Taylor linearization.
"""
import warnings

import numpy as np
import scipy.linalg
import scipy.stats
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from twinprior import config


def fit_logit(X, y, weight=None):
    """Weighted logistic regression; returns the coefficients as an array.

    Survey weights are passed to statsmodels as freq_weights scaled to mean 1.
    With either freq_weights or var_weights the coefficients solve the same
    weighted score equation sum_i w_i (y_i - p_i) x_i = 0, so they are the
    weighted maximum likelihood estimates; scaling the weights does not change
    them. The standard errors statsmodels reports would treat the weights as
    counts of people and ignore the design, so only the coefficients are
    returned. Use fay_brr_weights / brr_ci or design_vcov for uncertainty.

    Raises RuntimeError if the fit does not converge or statsmodels detects
    perfect separation (coefficients would not be identified).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if weight is None:
        weight = np.ones(len(y))
    weight = np.asarray(weight, dtype=float)
    model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=weight / weight.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        try:
            result = model.fit()
        except PerfectSeparationWarning as exc:
            raise RuntimeError(f"logistic fit failed: {exc}") from exc
    if not result.converged:
        raise RuntimeError("logistic fit did not converge")
    return np.asarray(result.params)


def predict(X, params):
    """Probabilities 1 / (1 + exp(-X b))."""
    return 1.0 / (1.0 + np.exp(-np.asarray(X, dtype=float) @ np.asarray(params)))


def design_vcov(X, y, params, weight, stratum, psu):
    """Taylor linearization covariance of logistic coefficients.

    With-replacement approximation, as in standard survey software:
      bread = X' W V X, with V = p (1 - p)
      u_hi  = total over PSU i in stratum h of w (y - p) x
      meat  = sum over strata of n_h / (n_h - 1)
              * sum over PSUs (u_hi - mean_h u)(u_hi - mean_h u)'
      cov   = bread^-1 meat bread^-1
    n_h is the number of PSUs in stratum h (each stratum needs at least 2).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weight = np.asarray(weight, dtype=float)
    stratum = np.asarray(stratum)
    psu = np.asarray(psu)
    p = predict(X, params)

    bread = X.T @ (X * (weight * p * (1 - p))[:, None])
    scores = X * (weight * (y - p))[:, None]
    meat = np.zeros_like(bread)
    for h in np.unique(stratum):
        in_h = stratum == h
        psus = np.unique(psu[in_h])
        n_h = len(psus)
        if n_h < 2:
            raise ValueError(f"stratum {h} has fewer than 2 PSUs")
        totals = np.array([scores[in_h & (psu == i)].sum(axis=0) for i in psus])
        centred = totals - totals.mean(axis=0)
        meat += n_h / (n_h - 1) * centred.T @ centred
    bread_inv = np.linalg.inv(bread)
    return bread_inv @ meat @ bread_inv


def design_df(frame, stratum_col="stratum", psu_col="psu"):
    """Design degrees of freedom: number of PSUs minus number of strata."""
    n_psus = frame.groupby(stratum_col)[psu_col].nunique().sum()
    return int(n_psus - frame[stratum_col].nunique())


def fay_brr_weights(frame, rho=0.5, weight_col="weight", stratum_col="stratum",
                    psu_col="psu", expected_strata=config.NHANES_STRATA):
    """Replicate weights for Fay's balanced repeated replication.

    The strata must be exactly expected_strata (default: NHANES 2021-2023
    strata 173 to 187), each with two PSUs coded 1 and 2. With a
    Hadamard matrix H of size R (the smallest power of 2 above the number
    of strata), replicate r gives stratum k column k + 1 of H: if
    H[r, k + 1] is +1, PSU 1 gets weight * (2 - rho) and PSU 2 weight * rho;
    otherwise the reverse. For NHANES 2021-2023: 15 strata, R = 16.
    Returns a list of R weight arrays aligned with the rows of frame.
    """
    weight = frame[weight_col].to_numpy(dtype=float)
    stratum = frame[stratum_col].to_numpy()
    psu = frame[psu_col].to_numpy()
    strata = np.sort(np.unique(stratum))
    if list(strata) != sorted(expected_strata):
        raise ValueError(f"strata {list(strata)} differ from the expected {sorted(expected_strata)}")
    for h in strata:
        if set(np.unique(psu[stratum == h])) != {1, 2}:
            raise ValueError(f"stratum {h} must have exactly PSUs 1 and 2")
    size = 1
    while size < len(strata) + 1:
        size *= 2
    H = scipy.linalg.hadamard(size)
    replicates = []
    for r in range(size):
        factor = np.ones(len(weight))
        for k, h in enumerate(strata):
            first = (stratum == h) & (psu == 1)
            second = (stratum == h) & (psu == 2)
            up, down = (2 - rho, rho) if H[r, k + 1] == 1 else (rho, 2 - rho)
            factor[first] = up
            factor[second] = down
        replicates.append(weight * factor)
    return replicates


def brr_ci(estimates, full, rho=0.5, *, df, level=0.95):
    """Fay BRR standard error and t confidence interval.

    estimates: one estimate (or array of estimates) per replicate.
    full: the estimate with the full-sample weights.
    V = sum_r (theta_r - theta)^2 / (R (1 - rho)^2).
    df: design degrees of freedom, #PSUs - #strata (see design_df); 15 for
    NHANES 2021-2023.
    Returns (se, lower, upper).
    """
    estimates = np.asarray(estimates, dtype=float)
    full = np.asarray(full, dtype=float)
    replicates = len(estimates)
    variance = ((estimates - full) ** 2).sum(axis=0) / (replicates * (1 - rho) ** 2)
    se = np.sqrt(variance)
    t = scipy.stats.t.ppf(0.5 + level / 2, df)
    return se, full - t * se, full + t * se


def weighted_quantile(x, w, q):
    """Weighted quantile(s), same definition as SAS and statsmodels DescrStatsW.

    Weights of tied values are summed. With distinct values y_1 < y_2 < ...,
    cumulative weights s_j and total W: if q W lies strictly between s_j and
    s_(j+1) the quantile is y_(j+1); if q W equals s_j it is
    (y_j + y_(j+1)) / 2; if q W < s_1 it is y_1.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    values, index = np.unique(x, return_inverse=True)
    cumulative = np.cumsum(np.bincount(index, weights=w))
    targets = np.atleast_1d(np.asarray(q, dtype=float)) * cumulative[-1]
    position = np.minimum(np.searchsorted(cumulative, targets), len(values) - 1)
    result = values[position]
    exact = np.abs(targets - cumulative[position]) < 1e-10 * cumulative[-1]
    exact &= position < len(values) - 1
    result[exact] = (values[position[exact]] + values[position[exact] + 1]) / 2
    return result if np.ndim(q) else float(result[0])
