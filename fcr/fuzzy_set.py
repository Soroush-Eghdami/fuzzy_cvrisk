from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .membership import gaussmf, trapmf, trimf

MF_TYPES = {"trimf": trimf, "trapmf": trapmf, "gaussmf": gaussmf}
MF_ARITY = {"trimf": 3, "trapmf": 4, "gaussmf": 2}


@dataclass
class FuzzySet:
    name: str
    mf: str
    params: list

    def __post_init__(self):
        if self.mf not in MF_TYPES:
            raise ValueError(f"unknown membership function '{self.mf}'")
        expected = MF_ARITY[self.mf]
        if len(self.params) != expected:
            raise ValueError(f"{self.mf} takes {expected} params, got {len(self.params)}")

    def __call__(self, x):
        return MF_TYPES[self.mf](x, *self.params)


@dataclass
class LinguisticVariable:
    name: str
    label: str
    unit: str
    universe: np.ndarray
    terms: Dict[str, FuzzySet] = field(default_factory=dict)

    def mu(self, term, x):
        return self.terms[term](x)

    def fuzzify(self, x):
        # crisp value -> degree for every term
        lo, hi = self.universe[0], self.universe[-1]
        if not lo <= x <= hi:
            raise ValueError(f"{self.name}={x} outside universe [{lo}, {hi}]")
        return {name: float(fs(x)) for name, fs in self.terms.items()}

    def curves(self):
        return {name: fs(self.universe) for name, fs in self.terms.items()}

    def coverage_gaps(self, tol=1e-9):
        # points of the universe that no term covers
        total = np.sum(list(self.curves().values()), axis=0)
        return self.universe[total <= tol]
