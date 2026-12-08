"""Turn a person's known facts and released indicators into model columns.

Definition: docs/method.md §2, §3

Every model has a constant and dummies for the 10 age x sex cells (the
reference cell, men aged 20-39, is absorbed by the constant), so age and sex
are modelled without any shape assumption. For each released indicator R_j
the model adds R_j and R_j * old (old = age >= 60). A recipient that also
knows income gets dummies for low and middle income (reference: high); one
that knows blood-pressure pills gets bp_pills and, if high blood pressure is
released, high_bp * bp_pills.

The same encode() is used for fitting (design_matrix) and for one person
(models.ModelBank.prob), so the two can never disagree.
"""
import math

import pandas as pd

from twinprior import config

KNOWN_FACTS = config.RICH_KNOWLEDGE


def _cell_name(sex, band):
    low, high = band
    return f"{'female' if sex == 1 else 'male'}_{low}_{high}"


CELLS = [_cell_name(sex, band) for sex in (0, 1) for band in config.AGE_BANDS]
REFERENCE_CELL = CELLS[0]  # men, youngest band


def knowledge_key(knowledge):
    """Canonical tuple for a set of known facts; age and sex are required."""
    knowledge = set(knowledge)
    unknown = knowledge - set(KNOWN_FACTS)
    if unknown:
        raise ValueError(f"unknown facts: {sorted(unknown)}")
    if not {"age", "sex"} <= knowledge:
        raise ValueError("knowledge must include age and sex")
    return tuple(fact for fact in KNOWN_FACTS if fact in knowledge)


def cell_facts(cell):
    """Age and sex facts for the models from a cell {"age_band": [low, high], "sex": 0 or 1}.

    The lowest age of the band stands for the cell. The bound reads only the
    cell and old = age >= 60, a band boundary, so any age in the band gives
    the same numbers.
    """
    return {"age": cell["age_band"][0], "sex": cell["sex"]}


def released_key(released):
    """Canonical (sorted) tuple of released indicator names."""
    return tuple(sorted(released))


# Definition: docs/method.md §2, §3
def columns(knowledge, released):
    """Column names of the design matrix, in order."""
    knowledge = knowledge_key(knowledge)
    released = released_key(released)
    names = ["const"] + [cell for cell in CELLS if cell != REFERENCE_CELL]
    for name in released:
        names += [name, f"{name}_x_old"]
    if "income" in knowledge:
        names += ["income_low", "income_mid"]
    if "bp_pills" in knowledge:
        names.append("bp_pills")
        if "high_bp" in released:
            names.append("high_bp_x_bp_pills")
    return names


def _missing(value):
    """True for None, NaN and pandas NA."""
    return value is None or bool(pd.isna(value))


def _number(value):
    return math.nan if _missing(value) else float(value)


def cell_name(age, sex):
    """Name of the age x sex cell, or None if age or sex is unknown."""
    if _missing(age) or _missing(sex):
        return None
    if sex not in (0, 1):
        raise ValueError(f"sex must be 0 (male) or 1 (female), got {sex!r}")
    for band in reversed(config.AGE_BANDS):
        if age >= band[0]:
            return _cell_name(sex, band)
    raise ValueError(f"age {age} is below the youngest band")


# Definition: docs/method.md §2, §3
def encode(person, knowledge, released):
    """Model inputs for one person as {column: value}.

    person: dict with age, sex and, as needed, income_group, bp_pills and the
    released indicators (0 / 1). Missing inputs give NaN in the columns that
    use them.
    """
    cell = cell_name(person.get("age"), person.get("sex"))
    row = {"const": 1.0}
    for name in CELLS[1:]:
        row[name] = math.nan if cell is None else float(cell == name)

    age = person.get("age")
    old = math.nan if _missing(age) else float(age >= config.OLD_AGE)
    for name in released_key(released):
        value = _number(person.get(name))
        row[name] = value
        row[f"{name}_x_old"] = value * old

    knowledge = knowledge_key(knowledge)
    if "income" in knowledge:
        group = person.get("income_group")
        if _missing(group):
            row["income_low"] = row["income_mid"] = math.nan
        else:
            row["income_low"] = float(group == "low")
            row["income_mid"] = float(group == "middle")
    if "bp_pills" in knowledge:
        pills = _number(person.get("bp_pills"))
        row["bp_pills"] = pills
        if "high_bp" in released:
            row["high_bp_x_bp_pills"] = _number(person.get("high_bp")) * pills

    return {name: row[name] for name in columns(knowledge, released)}


def design_matrix(frame, knowledge, released):
    """Design matrix for all rows of frame; returns (X, column names).

    Rows with a missing input keep NaN; the caller drops incomplete rows.
    """
    names = columns(knowledge, released)
    rows = [encode(person, knowledge, released) for person in frame.to_dict("records")]
    X = pd.DataFrame(rows, columns=names, index=frame.index, dtype=float)
    return X, names
