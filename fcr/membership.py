import numpy as np


def _prepare(x):
    arr = np.asarray(x, dtype=float)
    return np.atleast_1d(arr), arr.ndim == 0


def _finish(y, scalar):
    return float(y[0]) if scalar else y


def trimf(x, a, b, c):
    # triangle with feet a, c and peak b
    if not a <= b <= c:
        raise ValueError("trimf needs a <= b <= c")
    x, scalar = _prepare(x)
    y = np.zeros_like(x)

    if b > a:
        mask = (x > a) & (x < b)
        y[mask] = (x[mask] - a) / (b - a)
    if c > b:
        mask = (x > b) & (x < c)
        y[mask] = (c - x[mask]) / (c - b)
    y[x == b] = 1.0

    return _finish(y, scalar)


def trapmf(x, a, b, c, d):
    # trapezoid with plateau [b, c]; a == b or c == d gives a shoulder
    if not a <= b <= c <= d:
        raise ValueError("trapmf needs a <= b <= c <= d")
    x, scalar = _prepare(x)
    y = np.zeros_like(x)

    if b > a:
        mask = (x > a) & (x < b)
        y[mask] = (x[mask] - a) / (b - a)
    if d > c:
        mask = (x > c) & (x < d)
        y[mask] = (d - x[mask]) / (d - c)
    y[(x >= b) & (x <= c)] = 1.0

    return _finish(y, scalar)


def gaussmf(x, mean, sigma):
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    x, scalar = _prepare(x)
    y = np.exp(-((x - mean) ** 2) / (2 * sigma**2))
    return _finish(y, scalar)


def gbellmf(x, a, b, c):
    # generalized bell: flat top grows with b
    if a <= 0 or b <= 0:
        raise ValueError("gbellmf needs a > 0 and b > 0")
    x, scalar = _prepare(x)
    y = 1.0 / (1.0 + np.abs((x - c) / a) ** (2 * b))
    return _finish(y, scalar)


def sigmf(x, a, c):
    # smooth step; c is the 0.5 point and a is the slope
    x, scalar = _prepare(x)
    y = 1.0 / (1.0 + np.exp(-a * (x - c)))
    return _finish(y, scalar)


def alpha_cut(universe, mu, alpha):
    # crisp interval where membership is at least alpha
    universe = np.asarray(universe, dtype=float)
    mu = np.asarray(mu, dtype=float)
    kept = universe[mu >= alpha]
    if kept.size == 0:
        return None
    return float(kept.min()), float(kept.max())
