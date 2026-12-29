from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .membership import alpha_cut, gaussmf, gbellmf, sigmf, trapmf, trimf

MF_TYPES = {
    "trimf": trimf,
    "trapmf": trapmf,
    "gaussmf": gaussmf,
    "gbellmf": gbellmf,
    "sigmf": sigmf,
}
MF_ARITY = {"trimf": 3, "trapmf": 4, "gaussmf": 2, "gbellmf": 3, "sigmf": 2}


def support(universe, mu, tol=1e-12):
    points = universe[np.asarray(mu) > tol]
    return None if points.size == 0 else (float(points.min()), float(points.max()))


def core(universe, mu, tol=1e-9):
    points = universe[np.asarray(mu) >= 1.0 - tol]
    return None if points.size == 0 else (float(points.min()), float(points.max()))


def height(mu):
    return float(np.max(mu))


def is_normal(mu, tol=1e-6):
    return height(mu) >= 1.0 - tol


def crossover_points(universe, mu):
    # dense sample so 0.5 crossings are not missed between universe steps
    lo, hi = float(universe[0]), float(universe[-1])
    grid = np.linspace(lo, hi, 4001)
    values = np.interp(grid, universe, mu) - 0.5
    crossings = []
    for i in range(len(grid) - 1):
        if values[i] == 0:
            crossings.append(float(grid[i]))
        elif values[i] * values[i + 1] < 0:
            t = values[i] / (values[i] - values[i + 1])
            crossings.append(float(grid[i] + t * (grid[i + 1] - grid[i])))
    if values[-1] == 0:
        crossings.append(float(grid[-1]))

    unique = []
    for point in sorted(crossings):
        if not unique or abs(point - unique[-1]) > 1e-3:
            unique.append(point)
    return unique


def bandwidth(universe, mu):
    points = crossover_points(universe, mu)
    return float(points[-1] - points[0]) if len(points) >= 2 else None


def is_convex(universe, mu, tol=1e-9):
    # unimodal shape: rise, maybe a flat top, then fall
    values = np.interp(np.linspace(universe[0], universe[-1], 201), universe, mu)
    peak = int(np.argmax(values))
    rising = np.all(np.diff(values[: peak + 1]) >= -tol)
    falling = np.all(np.diff(values[peak:]) <= tol)
    return bool(rising and falling)


def is_symmetric(universe, mu, center=None, tol=1e-6):
    if center is None:
        center = 0.5 * (universe[0] + universe[-1])
        top = core(universe, mu)
        if top is not None:
            center = 0.5 * (top[0] + top[1])
    reflected = 2 * center - universe
    return bool(np.allclose(np.interp(reflected, universe, mu), mu, atol=tol))


def boundary_limits(universe, mu):
    # degrees at the two ends of the universe
    return float(mu[0]), float(mu[-1])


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

    def alpha_cut(self, term, alpha):
        return alpha_cut(self.universe, self.curves()[term], alpha)

    def term_properties(self, term):
        mu = self.curves()[term]
        return {
            "support": support(self.universe, mu),
            "core": core(self.universe, mu),
            "height": height(mu),
            "normal": is_normal(mu),
            "crossover": crossover_points(self.universe, mu),
            "bandwidth": bandwidth(self.universe, mu),
            "convex": is_convex(self.universe, mu),
            "symmetric": is_symmetric(self.universe, mu),
            "limits": boundary_limits(self.universe, mu),
        }

    def partition_summary(self):
        # complete means no gaps; orthogonal means memberships sum to 1
        curves = np.array(list(self.curves().values()))
        total = curves.sum(axis=0)
        return {
            "complete": self.coverage_gaps().size == 0,
            "sum_min": float(total.min()),
            "sum_max": float(total.max()),
            "orthogonality_error": float(np.max(np.abs(total - 1.0))),
            "orthogonal": bool(np.allclose(total, 1.0, atol=1e-3)),
        }
