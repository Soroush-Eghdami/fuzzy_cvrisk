"""Plots for fuzzy sets, membership functions and inference results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_variable(var, value=None, ax=None):
    # draw each term's membership curve
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.8))
    for name, mu in var.curves().items():
        ax.plot(var.universe, mu, lw=2, label=name)

    if value is not None:
        # show where a crisp value sits and its degree in each term
        ax.axvline(value, color="0.3", ls="--", lw=1)
        for name, degree in var.fuzzify(value).items():
            ax.plot(value, degree, "o", color="0.2", ms=5)
            ax.annotate(f"{degree:.2f}", (value, degree), textcoords="offset points",
                        xytext=(5, 5), fontsize=8)

    ax.set(title=var.label, xlabel=f"{var.name} ({var.unit})", ylabel="membership")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right")
    return ax


def plot_all(variables, cols=2):
    # overview grid with every variable
    n = len(variables)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.4 * rows))
    for ax, var in zip(axes.flat, variables.values()):
        plot_variable(var, ax=ax)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_result(result, out_var, path=None):
    # output term curves plus the clipped, aggregated shape
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, mu in out_var.curves().items():
        ax.plot(out_var.universe, mu, lw=1, ls=":", label=name)

    ax.fill_between(result.universe, result.aggregated, alpha=0.4,
                    color="tab:red", label="aggregated")
    if result.score is not None:
        ax.axvline(result.score, color="black", lw=2, label=f"centroid = {result.score:.1f}")

    ax.set(title="Mamdani output", xlabel="risk score", ylabel="membership", ylim=(-0.03, 1.08))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if path:
        fig.savefig(path, dpi=140)
        plt.close(fig)
    return fig


def plot_relation(R, row_labels, col_labels, title="Fuzzy relation", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.2))
    R = np.asarray(R, float)
    ax.imshow(R, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=25, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_title(title)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center",
                    color="white" if R[i, j] > 0.55 else "black", fontsize=9)
    return ax


def plot_fuzzy_number(fuzzy_number, x=None, alpha=None, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.8))
    if x is None:
        pad = 0.15 * (fuzzy_number.c - fuzzy_number.a)
        x = np.linspace(fuzzy_number.a - pad, fuzzy_number.c + pad, 501)
    ax.plot(x, fuzzy_number.membership(x), lw=2)
    ax.fill_between(x, fuzzy_number.membership(x), alpha=0.2)
    if alpha is not None:
        interval = fuzzy_number.alpha_cut(alpha)
        ax.hlines(alpha, interval.lo, interval.hi, color="black", lw=2)
        ax.axhline(alpha, color="0.5", ls=":", lw=1)
    ax.set(ylim=(-0.03, 1.08), ylabel="membership")
    ax.grid(alpha=0.3)
    return ax


def plot_it2(it2, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(it2.x, it2.lmf, color="tab:blue", lw=2, label="LMF")
    ax.plot(it2.x, it2.umf, color="tab:red", lw=2, label="UMF")
    ax.fill_between(it2.x, it2.lmf, it2.umf, color="tab:purple", alpha=0.25, label="FOU")
    ax.set(ylim=(-0.03, 1.08), ylabel="membership", title="Gaussian interval type-2 set")
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def plot_defuzz_methods(result, out_var, methods=("centroid", "bisector", "mom", "som", "lom")):
    # same aggregated shape, one line per defuzzification method
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.fill_between(result.universe, result.aggregated, alpha=0.3, color="tab:red")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for color, method in zip(colors, methods):
        value = result.score_with(method)
        if value is not None:
            ax.axvline(value, color=color, lw=2, label=f"{method} = {value:.1f}")
    ax.set(title="Defuzzification methods", xlabel="risk score", ylabel="membership",
           ylim=(-0.03, 1.08))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
