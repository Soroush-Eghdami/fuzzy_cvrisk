"""End-to-end demo: load DB + KB, run the Mamdani system on sample children."""
import os

import matplotlib.pyplot as plt

from fcr.db import check_coverage, load_db
from fcr.engine import MamdaniSystem
from fcr.kb import load_rules, rule_usage
from fcr.plotting import plot_result, plot_variable


def main():
    inputs, outputs = load_db("db/database.json")
    rules = load_rules("kb/rules.txt", inputs, outputs)
    system = MamdaniSystem(inputs, outputs, rules)

    all_vars = {**inputs, **outputs}
    print("DB:", {name: list(var.terms) for name, var in all_vars.items()})
    print("KB:", len(rules), "rules")
    for name, var in all_vars.items():
        gaps = check_coverage(var)
        print(f"  coverage {name}: {'OK' if gaps.size == 0 else f'GAPS at {gaps[:3]}...'}")
    unused = [key for key, count in rule_usage(rules, inputs).items() if count == 0]
    print("  terms used by no rule:", unused or "none")

    os.makedirs("figures", exist_ok=True)
    for name, var in all_vars.items():
        ax = plot_variable(var)
        ax.figure.savefig(f"figures/{name}.png", dpi=140, bbox_inches="tight")
        plt.close(ax.figure)

    children = {
        "A healthy": dict(bmi_percentile=40, whtr=0.43, sbp=96, dbp=60, lifestyle=8.5),
        "B borderline": dict(bmi_percentile=88, whtr=0.51, sbp=106, dbp=72, lifestyle=5.0),
        "C high risk": dict(bmi_percentile=98, whtr=0.62, sbp=120, dbp=88, lifestyle=2.0),
    }

    for name, values in children.items():
        result = system.infer(values)
        risk_class, advice = system.label(result.score)
        print(f"\n{name}: {values}")
        print(f"  risk score = {result.score:.1f} -> {risk_class.upper()} | {advice}")
        print("  output degrees:", {term: round(deg, 2) for term, deg in result.out_degrees.items()})
        print("  top rules:", [(rid, round(s, 2)) for rid, s in result.top_rules(3)])
        plot_result(result, outputs["risk"], f"figures/result_{name[0]}.png")


if __name__ == "__main__":
    main()
