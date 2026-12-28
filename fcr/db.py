"""DB layer: load, validate and save the fuzzy variable definitions."""
import json

import numpy as np

from .fuzzy_set import FuzzySet, LinguisticVariable, MF_ARITY, MF_TYPES


def _build_variable(name, spec):
    lo, hi, step = spec["universe"]
    universe = np.linspace(lo, hi, int(round((hi - lo) / step)) + 1)
    var = LinguisticVariable(name, spec["label"], spec["unit"], universe)

    for term_name, term in spec["terms"].items():
        mf = term["mf"]
        params = list(term["params"])
        if mf not in MF_TYPES:
            raise ValueError(f"{name}.{term_name}: unknown MF '{mf}'")
        if len(params) != MF_ARITY[mf]:
            raise ValueError(f"{name}.{term_name}: {mf} needs {MF_ARITY[mf]} params")
        var.terms[term_name] = FuzzySet(term_name, mf, params)

    return var


def load_db(path):
    with open(path, encoding="utf8") as f:
        raw = json.load(f)

    inputs = {name: _build_variable(name, spec) for name, spec in raw["inputs"].items()}
    outputs = {name: _build_variable(name, spec) for name, spec in raw["outputs"].items()}
    return inputs, outputs


def check_coverage(var, tol=1e-9):
    # empty array means every point is covered by some term
    return var.coverage_gaps(tol)


def save_db(inputs, outputs, path):
    def dump(var):
        lo, hi = float(var.universe[0]), float(var.universe[-1])
        step = float(var.universe[1] - var.universe[0])
        return {
            "label": var.label,
            "unit": var.unit,
            "universe": [lo, hi, step],
            "terms": {
                name: {"mf": fs.mf, "params": fs.params}
                for name, fs in var.terms.items()
            },
        }

    raw = {
        "inputs": {name: dump(var) for name, var in inputs.items()},
        "outputs": {name: dump(var) for name, var in outputs.items()},
    }
    with open(path, "w", encoding="utf8") as f:
        json.dump(raw, f, indent=2)
