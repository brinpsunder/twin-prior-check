"""Leakage budget and the release filter.

Definition: docs/method.md §2
"""
import math
from collections import namedtuple

from twinprior import config, leakage

# bound: eps_A of the released set plus this indicator, whether or not it was released.
Decision = namedtuple("Decision", "indicator released bound cost spent_after")


class Budget:
    """Budget of limit_bits for one recipient and one pass of the filter.

    Definition: docs/method.md §2
    After releases S_k the amount spent is the running maximum
    max(eps_A(S_1; a), ..., eps_A(S_k; a)) over the release sets so far. A
    running maximum is needed because the twin model for each subset is fitted
    separately, so eps_A need not grow when an indicator is added. Each
    release is charged the increase. Nothing is ever refunded, so spent never
    decreases. Nothing carries over to a later session.
    """

    def __init__(self, limit_bits=config.DEFAULT_LIMIT_BITS):
        self.limit = float(limit_bits)
        self.spent = 0.0

    def allows(self, new_total):
        """True if moving to a release set with bound new_total stays within the limit.

        Raises ValueError for a total that is not a finite number >= 0, so a
        failed computation can never be read as "fits".
        """
        if not math.isfinite(new_total) or new_total < 0:
            raise ValueError(f"bound must be a finite number >= 0, got {new_total!r}")
        # Exact comparison, no tolerance: a tolerance would let a bound
        # slightly above the limit through (fail open).
        return max(self.spent, new_total) <= self.limit

    def charge_to(self, new_total):
        """Record a release set with bound new_total; return the cost charged.

        spent becomes max(spent, new_total), so it equals the running maximum
        of eps_A(S_k) exactly; the cost is the increase.
        """
        if not self.allows(new_total):
            raise ValueError(f"budget refuses {new_total:.4f} bits "
                             f"(spent {self.spent:.4f} of {self.limit:.4f})")
        cost = max(0.0, new_total - self.spent)
        self.spent = max(self.spent, new_total)
        return cost


def run_filter(bank, person, order=config.INDICATORS, limit_bits=config.DEFAULT_LIMIT_BITS):
    """Walk the indicators in fixed order and decide which to release.

    Definition: docs/method.md §2
    Start with S = {} (eps_A = 0). Indicator j is released (S <- S + {j}) if
    eps_A(S + {j}; a) <= B; otherwise it is withheld and the filter moves on
    to the next one. Decisions read only the age and sex cell, never the
    person's own values: the bound always uses the twin's knowledge
    (leakage.TWIN). A missing age or sex raises ValueError, so nothing is
    released.
    Returns a list of Decision(indicator, released, bound, cost, spent_after).
    """
    budget = Budget(limit_bits)
    released = []
    decisions = []
    for name in order:
        total = leakage.bound(bank, person, released + [name])
        if budget.allows(total):
            cost = budget.charge_to(total)
            released.append(name)
            decisions.append(Decision(name, True, total, cost, budget.spent))
        else:
            decisions.append(Decision(name, False, total, 0.0, budget.spent))
    return decisions


def released_set(decisions):
    """Tuple of the released indicators, in filter order."""
    return tuple(d.indicator for d in decisions if d.released)
