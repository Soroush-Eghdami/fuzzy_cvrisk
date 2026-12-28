from pathlib import Path

import numpy as np
import pytest

from fcr.db import check_coverage, load_db
from fcr.engine import MamdaniSystem
from fcr.kb import load_rules, parse_rule

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "db" / "database.json"
KB = ROOT / "kb" / "rules.txt"


@pytest.fixture(scope="module")
def system():
    inputs, outputs = load_db(DB)
    return MamdaniSystem(inputs, outputs, load_rules(KB, inputs, outputs))


def test_db_has_no_coverage_gaps():
    inputs, outputs = load_db(DB)
    for var in {**inputs, **outputs}.values():
        assert check_coverage(var).size == 0, var.name


def test_rules_parse_and_reference_valid_terms():
    inputs, outputs = load_db(DB)
    assert len(load_rules(KB, inputs, outputs)) >= 15


def test_bad_rule_is_rejected():
    inputs, outputs = load_db(DB)
    with pytest.raises(ValueError):
        parse_rule("X1: IF whtr is gigantic THEN risk is high", inputs, outputs)
    with pytest.raises(ValueError):
        parse_rule("X2: IF height is tall THEN risk is high", inputs, outputs)


def test_out_of_range_input_rejected(system):
    with pytest.raises(ValueError):
        system.infer(dict(bmi_percentile=50, whtr=0.9, sbp=100, dbp=60, lifestyle=5))


def test_missing_input_rejected(system):
    with pytest.raises(ValueError):
        system.infer(dict(whtr=0.5))


def test_risk_is_ordered(system):
    low = system.infer(dict(bmi_percentile=40, whtr=0.43, sbp=96, dbp=60, lifestyle=8.5)).score
    mid = system.infer(dict(bmi_percentile=88, whtr=0.51, sbp=106, dbp=72, lifestyle=5)).score
    high = system.infer(dict(bmi_percentile=98, whtr=0.62, sbp=120, dbp=88, lifestyle=2)).score
    assert low < mid < high
    assert system.label(low)[0] == "low" and system.label(high)[0] == "high"


def test_score_is_smooth_near_the_05_cutoff(system):
    # crisp rules jump at WHtR 0.5; the fuzzy score should change gradually
    base = dict(bmi_percentile=85, sbp=100, dbp=70, lifestyle=5)
    s49 = system.infer({**base, "whtr": 0.49}).score
    s51 = system.infer({**base, "whtr": 0.51}).score
    assert abs(s49 - s51) < 15


def test_score_stays_in_universe(system):
    rng = np.random.default_rng(0)
    for _ in range(200):
        values = dict(
            bmi_percentile=rng.uniform(0, 100),
            whtr=rng.uniform(0.3, 0.8),
            sbp=rng.uniform(70, 140),
            dbp=rng.uniform(40, 110),
            lifestyle=rng.uniform(0, 10),
        )
        score = system.infer(values).score
        assert score is None or 0 <= score <= 100


def test_not_operator_and_weight():
    inputs, outputs = load_db(DB)
    rule = parse_rule("T1: IF whtr is not appropriate THEN risk is high [w=0.5]", inputs, outputs)
    assert rule.antecedent == [[("whtr", "appropriate", True)]] and rule.weight == 0.5
