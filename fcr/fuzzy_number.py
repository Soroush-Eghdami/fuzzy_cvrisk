"""Fuzzy numbers and interval arithmetic via alpha-cuts."""
from dataclasses import dataclass

import numpy as np

from .membership import trimf


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError("interval needs lo <= hi")

    @property
    def width(self):
        return self.hi - self.lo

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        corners = [self.lo * other.lo, self.lo * other.hi,
                   self.hi * other.lo, self.hi * other.hi]
        return Interval(min(corners), max(corners))

    def __truediv__(self, other):
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("cannot divide by an interval containing zero")
        return self * Interval(1 / other.hi, 1 / other.lo)


def interval_add(a, b):
    return a + b


def interval_sub(a, b):
    return a - b


def interval_mul(a, b):
    return a * b


def interval_div(a, b):
    return a / b


@dataclass(frozen=True)
class TriangularFuzzyNumber:
    a: float
    b: float
    c: float

    def __post_init__(self):
        if not self.a <= self.b <= self.c:
            raise ValueError("triangular number needs a <= b <= c")

    def membership(self, x):
        return trimf(x, self.a, self.b, self.c)

    def alpha_cut(self, alpha):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        return Interval(self.a + alpha * (self.b - self.a),
                        self.c - alpha * (self.c - self.b))

    def __add__(self, other):
        return TriangularFuzzyNumber(self.a + other.a, self.b + other.b, self.c + other.c)

    def __sub__(self, other):
        return TriangularFuzzyNumber(self.a - other.c, self.b - other.b, self.c - other.a)

    def scale(self, k):
        corners = [k * self.a, k * self.b, k * self.c]
        return TriangularFuzzyNumber(min(corners), sorted(corners)[1], max(corners))

    def product_cuts(self, other, alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
        # product is not triangular in general, so return alpha-cut intervals
        return {alpha: self.alpha_cut(alpha) * other.alpha_cut(alpha) for alpha in alphas}
