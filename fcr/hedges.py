"""Linguistic hedges: very, more or less, not, intensification."""
import numpy as np


def very(mu):
    return np.asarray(mu, float) ** 2


def more_or_less(mu):
    return np.sqrt(np.asarray(mu, float))


def not_(mu):
    return 1.0 - np.asarray(mu, float)


def intensify(mu):
    mu = np.asarray(mu, float)
    return np.where(mu <= 0.5, 2 * mu**2, 1 - 2 * (1 - mu) ** 2)
