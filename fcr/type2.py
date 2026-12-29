"""Interval type-2 fuzzy set with a Gaussian footprint of uncertainty."""
from dataclasses import dataclass

import numpy as np

from .membership import gaussmf


@dataclass
class GaussianIT2:
    x: np.ndarray
    mean: float
    sigma: float
    uncertainty: float = 0.2

    def __post_init__(self):
        if self.sigma <= 0 or not 0 <= self.uncertainty < 1:
            raise ValueError("need sigma > 0 and uncertainty in [0, 1)")
        self.x = np.asarray(self.x, dtype=float)
        # uncertain standard deviation: narrower LMF, wider UMF
        self.lmf = gaussmf(self.x, self.mean, self.sigma * (1 - self.uncertainty))
        self.umf = gaussmf(self.x, self.mean, self.sigma * (1 + self.uncertainty))
        self.fou = self.umf - self.lmf

    @property
    def fou_area(self):
        return float(np.trapezoid(self.fou, self.x))

    def membership_interval(self, value):
        lo = float(np.interp(value, self.x, self.lmf))
        hi = float(np.interp(value, self.x, self.umf))
        return lo, hi

    def centroid_interval(self):
        # simple demo bound from the two type-1 slices
        def center(mu):
            total = mu.sum()
            return None if total == 0 else float((self.x * mu).sum() / total)

        low, high = center(self.lmf), center(self.umf)
        if low is None or high is None:
            return None
        return (min(low, high), max(low, high))
