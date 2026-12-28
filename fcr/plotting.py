"""Plots for fuzzy sets, membership functions and inference results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
