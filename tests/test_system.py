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


def test_fuzzy_set_properties():
    inputs, _ = load_db(DB)
    whtr = inputs["whtr"]
    props = whtr.term_properties("high")
    assert props["normal"] and props["convex"] and props["symmetric"]
    assert props["support"] == pytest.approx((0.521, 0.599))
    assert props["core"] == (0.56, 0.56)
    assert len(props["crossover"]) == 2
    assert props["bandwidth"] == pytest.approx(0.04)
    assert not whtr.term_properties("borderline")["symmetric"]
    assert whtr.partition_summary()["complete"]
    assert whtr.alpha_cut("borderline", 0.5) is not None


def test_set_operations_and_composition():
    from fcr.operations import (fuzzy_complement, max_min_compose,
                                relation_alpha_cut, relation_properties, t_norm, s_norm)

    assert t_norm(0.6, 0.4, "min") == 0.4
    assert t_norm(0.6, 0.4, "product") == pytest.approx(0.24)
    assert s_norm(0.6, 0.4, "max") == 0.6
    assert s_norm(0.6, 0.4, "algebraic") == pytest.approx(0.76)
    assert fuzzy_complement(0.25) == 0.75

    R = np.array([[0.8, 0.2], [0.3, 0.9]])
    S = np.array([[1.0, 0.5], [0.4, 0.0]])
    assert np.allclose(max_min_compose(R, S), [[0.8, 0.5], [0.4, 0.3]])
    assert relation_alpha_cut(R, 0.5).tolist() == [[1, 0], [0, 1]]

    E = np.array([[1.0, 0.8], [0.8, 1.0]])
    assert relation_properties(E)["equivalence"]


def test_fuzzy_number_arithmetic():
    from fcr.fuzzy_number import Interval, TriangularFuzzyNumber

    A = TriangularFuzzyNumber(2, 3, 4)
    B = TriangularFuzzyNumber(3, 4, 5)
    assert A.alpha_cut(0.5).lo == pytest.approx(2.5)
    assert A.alpha_cut(0.5).hi == pytest.approx(3.5)
    assert (A + B).b == 7
    assert (A - B).a == -3
    assert Interval(2, 3) * Interval(-1, 4) == Interval(-3, 12)
    cuts = A.product_cuts(B, alphas=(1.0,))
    assert cuts[1.0].lo == 12


def test_hedges_and_orthogonality():
    from fcr.hedges import more_or_less, not_, very

    mu = np.array([0.0, 0.25, 1.0])
    assert np.allclose(very(mu), mu**2)
    assert np.allclose(not_(mu), 1 - mu)
    assert np.all(more_or_less(mu) >= mu)


def test_defuzzification_methods():
    inputs, outputs = load_db(DB)
    system = MamdaniSystem(inputs, outputs, load_rules(KB, inputs, outputs))
    values = dict(bmi_percentile=88, whtr=0.51, sbp=106, dbp=72, lifestyle=5)
    result = system.infer(values)
    for method in ("centroid", "bisector", "mom", "som", "lom"):
        value = result.score_with(method)
        assert value is not None and 0 <= value <= 100
    assert result.score_with("som") <= result.score_with("mom") <= result.score_with("lom")


def test_sugeno_and_type2():
    from fcr.type2 import GaussianIT2

    inputs, outputs = load_db(DB)
    system = MamdaniSystem(inputs, outputs, load_rules(KB, inputs, outputs))
    from fcr.engine import SugenoSystem

    values = dict(bmi_percentile=98, whtr=0.62, sbp=120, dbp=88, lifestyle=2)
    assert SugenoSystem(system).score(values) > 50

    x = np.linspace(0.3, 0.8, 501)
    it2 = GaussianIT2(x, mean=0.5, sigma=0.05, uncertainty=0.3)
    lo, hi = it2.membership_interval(0.55)
    assert 0 < lo < hi <= 1
    assert it2.fou_area > 0
    low, high = it2.centroid_interval()
    assert low <= high


def test_evaluation_metrics():
    from fcr.evaluate import confusion_matrix, mae, mse, rmse, roc_auc

    assert mse([1, 2], [1, 4]) == pytest.approx(2.0)
    assert rmse([1, 2], [1, 4]) == pytest.approx(np.sqrt(2))
    assert mae([1, 2], [1, 4]) == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert confusion_matrix(["low", "high", "low"], ["low", "high", "high"]).sum() == 3
