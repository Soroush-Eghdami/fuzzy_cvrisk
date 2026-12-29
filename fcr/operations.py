"""Set operations, fuzzy relations, composition and relation checks."""
import numpy as np


def t_norm(a, b, kind="min"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if kind == "min":
        return np.minimum(a, b)
    if kind == "product":
        return a * b
    if kind == "lukasiewicz":
        return np.maximum(0.0, a + b - 1.0)
    raise ValueError(f"unknown t-norm '{kind}'")


def s_norm(a, b, kind="max"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if kind == "max":
        return np.maximum(a, b)
    if kind == "algebraic":
        return a + b - a * b
    if kind == "bounded":
        return np.minimum(1.0, a + b)
    raise ValueError(f"unknown s-norm '{kind}'")


def fuzzy_complement(mu):
    return 1.0 - np.asarray(mu, float)


def fuzzy_union(a, b, kind="max"):
    return s_norm(a, b, kind)


def fuzzy_intersection(a, b, kind="min"):
    return t_norm(a, b, kind)


def max_min_compose(R, S):
    # (R o S)[i, k] = max_j min(R[i, j], S[j, k])
    R, S = np.asarray(R, float), np.asarray(S, float)
    if R.shape[1] != S.shape[0]:
        raise ValueError("inner dimensions must match")
    out = np.zeros((R.shape[0], S.shape[1]))
    for i in range(R.shape[0]):
        for k in range(S.shape[1]):
            out[i, k] = np.max(np.minimum(R[i, :], S[:, k]))
    return out


def relation_project(R, axis=1):
    # project away one axis by taking the max over it
    return np.max(np.asarray(R, float), axis=axis)


def cylindrical_extend(mu, n):
    mu = np.asarray(mu, float)
    return np.tile(mu, (n,) + (1,) * (mu.ndim - 1))


def relation_properties(R, tol=1e-9):
    R = np.asarray(R, float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("relation matrix must be square")
    reflexive = bool(np.allclose(np.diag(R), 1.0, atol=tol))
    symmetric = bool(np.allclose(R, R.T, atol=tol))
    transitive = bool(np.all(R + tol >= max_min_compose(R, R)))
    return {
        "reflexive": reflexive,
        "symmetric": symmetric,
        "transitive": transitive,
        "equivalence": reflexive and symmetric and transitive,
    }


def relation_alpha_cut(R, alpha):
    return (np.asarray(R, float) >= alpha).astype(int)
