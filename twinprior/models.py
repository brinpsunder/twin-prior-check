"""A bank of weighted logistic models for P(diabetes | what a recipient knows).

One model per (known facts, released indicators) pair. A model is stored as
column names and coefficients only, so the bank can be saved as JSON and used
without the data it was fitted on.
"""
import itertools
import math

import numpy as np

from twinprior import features, survey


class LogitModel:
    """Logistic model: P(y = 1) = 1 / (1 + exp(-sum_c params[c] * row[c]))."""

    def __init__(self, columns, params, n=None):
        self.columns = list(columns)
        self.params = np.asarray(params, dtype=float)
        self.n = n  # number of people the model was fitted on
        if len(self.columns) != len(self.params):
            raise ValueError("columns and params differ in length")

    def prob(self, row):
        x = np.array([row[name] for name in self.columns], dtype=float)
        z = float(x @ self.params)
        if z >= 0:  # two branches avoid overflow in exp
            return 1.0 / (1.0 + math.exp(-z))
        return math.exp(z) / (1.0 + math.exp(z))

    def to_dict(self):
        return {"columns": self.columns, "params": [float(b) for b in self.params], "n": self.n}

    @classmethod
    def from_dict(cls, data):
        return cls(data["columns"], data["params"], data.get("n"))


class ModelBank:
    """Models keyed by (known facts, released indicators)."""

    def __init__(self, models, outcome="diabetes"):
        self.models = dict(models)
        self.outcome = outcome

    @staticmethod
    def key(knowledge, released):
        return features.knowledge_key(knowledge), features.released_key(released)

    def model(self, knowledge, released):
        return self.models[self.key(knowledge, released)]

    def prob(self, knowledge, released, person):
        """P(outcome) for a person given known facts and released values.

        released: {indicator: 0 or 1} for the indicators the twin released.
        person: dict with age, sex and, as needed, income_group and bp_pills.
        """
        values = dict(person)
        values.update(released)
        row = features.encode(values, knowledge, released)
        return self.model(knowledge, released).prob(row)

    def to_dict(self):
        return {
            "outcome": self.outcome,
            "models": [
                {"knowledge": list(knowledge), "released": list(released), **model.to_dict()}
                for (knowledge, released), model in self.models.items()
            ],
        }

    @classmethod
    def from_dict(cls, data):
        models = {}
        for item in data["models"]:
            models[cls.key(item["knowledge"], item["released"])] = LogitModel.from_dict(item)
        return cls(models, data["outcome"])


def subsets(indicators):
    """All subsets of indicators, from empty to full, as sorted tuples."""
    indicators = sorted(indicators)
    return [combo for size in range(len(indicators) + 1)
            for combo in itertools.combinations(indicators, size)]


def fit_one(frame, knowledge, released, outcome="diabetes", weight_col="weight"):
    """Fit one weighted logistic model on the complete cases for it."""
    X, names = features.design_matrix(frame, knowledge, released)
    y = frame[outcome]
    complete = X.notna().all(axis=1) & y.notna()
    params = survey.fit_logit(X[complete], y[complete], frame.loc[complete, weight_col])
    return LogitModel(names, params, n=int(complete.sum()))


def fit_bank(frame, knowledge_sets, indicators, weight_col="weight", outcome="diabetes"):
    """Fit one model per knowledge set and per subset of released indicators.

    Each model uses its own complete cases: people missing an input that the
    model does not use are kept.
    """
    models = {}
    for knowledge in knowledge_sets:
        for released in subsets(indicators):
            model = fit_one(frame, knowledge, released, outcome, weight_col)
            models[ModelBank.key(knowledge, released)] = model
    return ModelBank(models, outcome)
