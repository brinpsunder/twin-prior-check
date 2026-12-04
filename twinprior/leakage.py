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

from twinprior import config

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


# Definition: docs/method.md §2
def bound(bank, person, released, knowledge=TWIN):
    """eps(S) = max over all r_S in {0,1}^|S| of |log2 odds(D | k, r_S) / odds(D | k)|.

    k is the knowledge (by default the age and sex cell a, giving eps_A(S; a);
    with RICH it gives eps_AZ(S; a, z)). Only the known facts of person are
    read, never its released values. eps(empty set) = 0.
    """
    released = tuple(released)
    if not released:
        return 0.0
    facts = known_facts(person, knowledge)
    p0 = bank.prob(knowledge, {}, facts)
    worst = 0.0
    for values in itertools.product((0, 1), repeat=len(released)):
        p = bank.prob(knowledge, dict(zip(released, values)), facts)
        worst = max(worst, abs(bits(p, p0)))
    return worst


def own_values(person, released):
    """The person's actual values of the released indicators."""
    return {name: person[name] for name in released}


# Definition: docs/method.md §2
def realised_rep(bank, person, released, knowledge=TWIN):
    """rep = [lo P(D | a, r_S) - lo P(D | a)] / ln 2 with the person's own r_S (signed)."""
    facts = known_facts(person, knowledge)
    p = bank.prob(knowledge, own_values(person, released), facts)
    return bits(p, bank.prob(knowledge, {}, facts))


# Definition: docs/method.md §3
def decompose(bank, person, released, twin=TWIN, rich=RICH):
    """Gap between what a recipient knowing z infers and what the twin reported.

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
      bound_rich eps_AZ(S; a, z), the §2 bound under the rich model
    Exact split: delta = know + part_b + slack.
    """
    released = tuple(released)
    twin_facts = known_facts(person, twin)
    rich_facts = known_facts(person, rich)
    values = own_values(person, released)

    p_a = bank.prob(twin, {}, twin_facts)
    p_az = bank.prob(rich, {}, rich_facts)
    p_azr = bank.prob(rich, values, rich_facts)

    know = bits(p_az, p_a)
    rel = bits(p_azr, p_az)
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
