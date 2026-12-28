"""KB layer: parse and validate Mamdani IF-THEN rules."""
import re
from dataclasses import dataclass
from typing import List, Tuple

Cond = Tuple[str, str, bool]

_RULE = re.compile(
    r"^(?P<id>\w+)\s*:\s*IF\s+(?P<ant>.+?)\s+THEN\s+(?P<out>\w+)\s+is\s+(?P<term>\w+)"
    r"(?:\s*\[w\s*=\s*(?P<w>[0-9.]+)\])?\s*$",
    re.I,
)
_COND = re.compile(r"^(?P<var>\w+)\s+is\s+(?P<neg>not\s+)?(?P<term>\w+)$", re.I)


@dataclass
class Rule:
    id: str
    antecedent: List[List[Cond]]
    out_var: str
    out_term: str
    weight: float = 1.0
    text: str = ""


def parse_rule(line, inputs, outputs):
    match = _RULE.match(line.strip())
    if not match:
        raise ValueError(f"Cannot parse rule: {line!r}")

    groups = []
    for or_part in re.split(r"\s+OR\s+", match["ant"], flags=re.I):
        conds = []
        for and_part in re.split(r"\s+AND\s+", or_part, flags=re.I):
            cond = _COND.match(and_part.strip())
            if not cond:
                raise ValueError(f"Bad condition {and_part!r} in {line!r}")

            var, term, neg = cond["var"], cond["term"], bool(cond["neg"])
            if var not in inputs:
                raise ValueError(f"{match['id']}: unknown input variable '{var}'")
            if term not in inputs[var].terms:
                raise ValueError(f"{match['id']}: '{term}' is not a term of '{var}'")
            conds.append((var, term, neg))
        groups.append(conds)

    out_var, out_term = match["out"], match["term"]
    if out_var not in outputs or out_term not in outputs[out_var].terms:
        raise ValueError(f"{match['id']}: unknown output '{out_var} is {out_term}'")

    weight = float(match["w"]) if match["w"] else 1.0
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"{match['id']}: weight must be in [0, 1]")

    return Rule(match["id"], groups, out_var, out_term, weight, line.strip())


def load_rules(path, inputs, outputs):
    rules = []
    with open(path, encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                rules.append(parse_rule(line, inputs, outputs))

    ids = [rule.id for rule in rules]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate rule ids")
    return rules


def rule_usage(rules, inputs):
    # count how many rules mention each input term
    use = {(var_name, term): 0 for var_name, var in inputs.items() for term in var.terms}
    for rule in rules:
        for group in rule.antecedent:
            for var, term, _ in group:
                use[(var, term)] += 1
    return use
