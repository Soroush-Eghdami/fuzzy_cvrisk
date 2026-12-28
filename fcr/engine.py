"""Mamdani inference engine: fuzzify, fire rules, aggregate, centroid."""
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Result:
    score: Optional[float]
    fuzzified: Dict[str, Dict[str, float]]
    firing: Dict[str, float]
    out_degrees: Dict[str, float]
    aggregated: np.ndarray
    universe: np.ndarray

    def top_rules(self, n=3):
        fired = [(rule_id, strength) for rule_id, strength in self.firing.items() if strength > 0]
        return sorted(fired, key=lambda item: -item[1])[:n]


class MamdaniSystem:
    def __init__(self, inputs, outputs, rules, output="risk"):
        self.inputs = inputs
        self.outputs = outputs
        self.rules = rules
        self.output = outputs[output]
        self.out_name = output

    def _strength(self, rule, fuzzified):
        # OR over groups of AND terms; AND = min, OR = max, NOT = 1 - mu
        best = 0.0
        for group in rule.antecedent:
            values = []
            for var, term, negated in group:
                mu = fuzzified[var][term]
                values.append(1.0 - mu if negated else mu)
            best = max(best, min(values))
        return best * rule.weight

    def infer(self, values):
        missing = set(self.inputs) - set(values)
        if missing:
            raise ValueError(f"Missing inputs: {sorted(missing)}")

        fuzzified = {name: var.fuzzify(values[name]) for name, var in self.inputs.items()}

        universe = self.output.universe
        aggregated = np.zeros_like(universe)
        firing = {}
        out_degrees = {term: 0.0 for term in self.output.terms}

        for rule in self.rules:
            strength = self._strength(rule, fuzzified)
            firing[rule.id] = strength
            if strength > 0:
                clipped = np.minimum(strength, self.output.mu(rule.out_term, universe))
                aggregated = np.maximum(aggregated, clipped)
                out_degrees[rule.out_term] = max(out_degrees[rule.out_term], strength)

        area = aggregated.sum()
        score = float((universe * aggregated).sum() / area) if area > 0 else None
        return Result(score, fuzzified, firing, out_degrees, aggregated, universe)

    @staticmethod
    def label(score, cuts=(33.0, 66.0)):
        if score is None:
            return "unknown", "No rule fired: check the inputs and the rule base."
        if score < cuts[0]:
            return "low", "Maintain healthy habits; routine follow-up."
        if score < cuts[1]:
            return "medium", "Lifestyle counselling and re-measure within a few months."
        return "high", "Recommend clinical evaluation and a structured prevention plan."
