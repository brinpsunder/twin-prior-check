"""Lifetime leakage budget and the release filter.

Definition: docs/method.md §2
"""
import math
from collections import namedtuple

from twinprior import config, leakage

Decision = namedtuple("Decision", "indicator released cost spent_after")


class Budget:
    """Lifetime budget of limit_bits for one patient.

    Definition: docs/method.md §2
    After releases S_k the amount spent is eps_A(S_k; a), taken as at least
    the amount spent before (a running maximum). Each release is charged the
    increase. Nothing is ever refunded, so spent never decreases. Once
    closed, the budget allows nothing more.
    """

    def __init__(self, limit_bits=config.DEFAULT_LIMIT_BITS):
        self.limit = float(limit_bits)
        self.spent = 0.0
        self.closed = False

    @property
    def remaining(self):
        return self.limit - self.spent

    def allows(self, new_total):
        """True if moving to a release set with bound new_total stays within the limit.

        Raises ValueError for a total that is not a finite number >= 0, so a
        failed computation can never be read as "fits".
        """
        if not math.isfinite(new_total) or new_total < 0:
            raise ValueError(f"bound must be a finite number >= 0, got {new_total!r}")
        # Exact comparison, no tolerance: a tolerance would let a bound
        # slightly above the limit through (fail open).
        return not self.closed and max(self.spent, new_total) <= self.limit

    def charge_to(self, new_total):
        """Record a release set with bound new_total; return the cost charged.

        spent becomes max(spent, new_total), so it equals the running maximum
        of eps_A(S_k) exactly; the cost is the increase.
        """
        if not self.allows(new_total):
            raise ValueError(f"budget refuses {new_total:.4f} bits "
                             f"(spent {self.spent:.4f} of {self.limit:.4f}, closed={self.closed})")
        cost = max(0.0, new_total - self.spent)
        self.spent = max(self.spent, new_total)
        return cost

    def close(self):
        """Close the budget: no later release is allowed."""
        self.closed = True


def run_filter(bank, person, order=config.INDICATORS, limit_bits=config.DEFAULT_LIMIT_BITS):
    """Walk the indicators in fixed order and decide which to release.

    Definition: docs/method.md §2
    Start with S = {} (eps_A = 0). Indicator j is released (S <- S + {j}) if
    eps_A(S + {j}; a) <= B; otherwise it is withheld and the filter moves on
    to the next one. Decisions read only the age and sex cell, never the
    person's own values: the bound always uses the twin's knowledge
    (leakage.TWIN). A missing age or sex raises ValueError, so nothing is
    released. The budget is closed after the last indicator.
    Returns a list of Decision(indicator, released, cost, spent_after).
    """
    budget = Budget(limit_bits)
    released = []
    decisions = []
    for name in order:
        total = leakage.bound(bank, person, released + [name])
        if budget.allows(total):
            cost = budget.charge_to(total)
            released.append(name)
            decisions.append(Decision(name, True, cost, budget.spent))
        else:
            decisions.append(Decision(name, False, 0.0, budget.spent))
    budget.close()
    return decisions


def released_set(decisions):
    """Tuple of the released indicators, in filter order."""
    return tuple(d.indicator for d in decisions if d.released)
