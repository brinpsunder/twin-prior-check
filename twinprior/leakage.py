"""Leakage in bits: what the twin reports and what a recipient can infer.

All quantities are log-odds differences in bits (base 2). One bit means the
odds of diabetes double (or halve).

The twin assumes the recipient knows only the age and sex cell a
(config.BASE_KNOWLEDGE). Its bound eps_A(S; a) is a worst case over all
values the released indicators could take, so it reads only age and sex and
never the patient's own health values. The split in decompose() compares it
with what a recipient who also knows z = (income, pills) can infer.
"""
import itertools
import math

from twinprior import config, features

TWIN = config.BASE_KNOWLEDGE
RICH = config.BASE_KNOWLEDGE + config.EXTRA_KNOWLEDGE

# Known fact -> the person field it reads.
FACT_FIELDS = {"age": "age", "sex": "sex", "income": "income_group", "bp_pills": "bp_pills"}


def odds(p):
    """p / (1 - p)."""
    return p / (1.0 - p)


# Definition: docs/method.md §2
def lo(p):
    """Natural log-odds ln(p / (1 - p))."""
    return math.log(p) - math.log1p(-p)


def bits(p_after, p_before):
    """Signed change in log2 odds from p_before to p_after."""
    return (lo(p_after) - lo(p_before)) / math.log(2)


def max_probability(prior_p, limit_bits):
    """Largest probability reachable from prior_p when odds may grow by 2^limit_bits.

    Example: a 10% prior and 1 bit give odds 1/9 * 2 = 2/9, so p = 2/11.
    """
    grown = odds(prior_p) * 2.0 ** limit_bits
    return grown / (1.0 + grown)


def known_facts(person, knowledge):
    """Only the fields of person that the given knowledge set may read."""
    return {FACT_FIELDS[fact]: person.get(FACT_FIELDS[fact]) for fact in knowledge}


def model_lo(bank, knowledge, released, facts):
    """Natural log-odds of the bank model for (knowledge, released) at facts.

    released: {indicator: 0 or 1}. Uses LogitModel.logodds, so differences
    between models are exact (no round trip through probabilities). Raises
    ValueError if the result is not finite, for example when age, sex or
    another needed input is missing: a missing input must never look like
    zero leakage.
    """
    row = features.encode({**facts, **released}, knowledge, released)
    z = bank.model(knowledge, released).logodds(row)
    if not math.isfinite(z):
        raise ValueError(f"log-odds not finite for knowledge {tuple(knowledge)}, "
                         f"released {sorted(released)}: a needed input is missing")
    return z


# Definition: docs/method.md §2
def bound(bank, person, released, knowledge=TWIN):
    """eps(S) = max over all r_S in {0,1}^|S| of |log2 odds(D | k, r_S) / odds(D | k)|.

    k is the knowledge. With TWIN (default) k is the age and sex cell a and
    this is eps_A(S; a). With RICH k = (a, z) and this is eps_AZ(S; a, z),
    measured from the rich empty-set model P(D | a, z), not from P(D | a)
    (docs/method.md §5: "the §2 bound computed with the rich model").
    Only the known facts of person are read, never its released values.
    eps(empty set) = 0. Raises ValueError if a known fact is missing.
    """
    released = tuple(released)
    facts = known_facts(person, knowledge)
    lo_0 = model_lo(bank, knowledge, {}, facts)  # also checks the cell is known
    worst = 0.0
    for values in itertools.product((0, 1), repeat=len(released)):
        lo_r = model_lo(bank, knowledge, dict(zip(released, values)), facts)
        worst = max(worst, abs(lo_r - lo_0) / math.log(2))
    return worst


def own_values(person, released):
    """The person's actual values of the released indicators."""
    return {name: person[name] for name in released}


# Definition: docs/method.md §2
def realised_rep(bank, person, released, knowledge=TWIN):
    """rep = [lo P(D | a, r_S) - lo P(D | a)] / ln 2 with the person's own r_S (signed)."""
    facts = known_facts(person, knowledge)
    lo_r = model_lo(bank, knowledge, own_values(person, released), facts)
    return (lo_r - model_lo(bank, knowledge, {}, facts)) / math.log(2)


# Definition: docs/method.md §3
def decompose(bank, person, released, twin=TWIN, rich=RICH):
    """Gap between what a recipient knowing z infers and what the twin reported.

    The bank must be fitted on one common complete-case sample, so that the
    twin and rich models describe the same people (models.fit_bank does this).

    Returns a dict:
      know       KNOW = [lo P(D | a, z) - lo P(D | a)] / ln 2
      rel        REL  = [lo P(D | a, z, r_S) - lo P(D | a, z)] / ln 2
      tot        TOT  = KNOW + REL
      rep        twin's realised value for the person (signed)
      REP        eps_A(S; a), the reported bound
      delta      TOT - REP (signed gap, primary)
      delta_abs  |TOT| - REP (two-sided gap, secondary)
      factor     F = 2^delta: real odds / largest odds the twin reported
      part_b     REL - rep
      slack      rep - REP (<= 0 by construction)
      bound_rich eps_AZ(S; a, z): the §2 bound under the rich model,
                 measured from P(D | a, z) (see bound)
    Exact split: delta = know + part_b + slack.
    """
    released = tuple(released)
    twin_facts = known_facts(person, twin)
    rich_facts = known_facts(person, rich)
    values = own_values(person, released)

    lo_a = model_lo(bank, twin, {}, twin_facts)
    lo_az = model_lo(bank, rich, {}, rich_facts)
    lo_azr = model_lo(bank, rich, values, rich_facts)

    know = (lo_az - lo_a) / math.log(2)
    rel = (lo_azr - lo_az) / math.log(2)
    tot = know + rel
    rep = realised_rep(bank, person, released, twin)
    REP = bound(bank, person, released, twin)
    delta = tot - REP
    return {
        "know": know, "rel": rel, "tot": tot, "rep": rep, "REP": REP,
        "delta": delta, "delta_abs": abs(tot) - REP, "factor": 2.0 ** delta,
        "part_b": rel - rep, "slack": rep - REP,
        "bound_rich": bound(bank, person, released, rich),
    }
