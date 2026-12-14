"""
Regression tests: rerun the experiments on the real HW4 data in the repo and check that the
numbers match results/*.json (and the numbers in the README / report), so results are reproducible.

If data/ is missing or is not the 301 x 138 HW4 data, this whole file is skipped automatically;
the other unit tests (which use synthetic data) still run on their own.
"""
import json

import numpy as np
import pytest

import fl_backdoor_attack as A
import fl_backdoor_defense as D
import fl_common as C


def _load_real():
    if not (C.DATA_DIR / "hybrid_features.csv").exists():
        pytest.skip("Real HW4 data data/hybrid_features.csv not found")
    x, y, folds, names = C.load_data()
    if x.shape != (301, 138):
        pytest.skip("data/ is not the 301 x 138 HW4 data")
    return x, y, folds, names


@pytest.fixture(scope="module")
def real():
    x, y, folds, names = _load_real()
    target = int(np.flatnonzero(names == C.TARGET_CLASS)[0])
    return x, y, folds, names, target


@pytest.fixture(scope="module")
def attack_json():
    return json.loads((C.RESULTS_DIR / "attack_results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def defense_json():
    return json.loads((C.RESULTS_DIR / "defense_results.json").read_text(encoding="utf-8"))


def test_hw4_baseline_accuracy_is_250_of_301(real):
    """FedAvg baseline reported in HW4: 250/301 = 83.06%."""
    x, y, folds, names, target = real
    r = A.run_experiment(x, y, folds, names, "none", target)
    assert round(r["mta"] * 301) == 250


@pytest.mark.parametrize("attack", ["none", "label_flip", "label_flip_pair",
                                    "data_poison", "model_replace"])
def test_attack_results_reproducible(real, attack_json, attack):
    x, y, folds, names, target = real
    r = A.run_experiment(x, y, folds, names, attack, target)
    expected = attack_json["main"][attack]
    assert r["mta"] == pytest.approx(expected["mta"])
    assert r["asr"] == pytest.approx(expected["asr"])
    assert r["clean"]["macro_f1"] == pytest.approx(expected["clean"]["macro_f1"])
    assert r["clean"]["flip_rate"] == pytest.approx(expected["clean"]["flip_rate"])
    assert r["clean"]["confusion"] == expected["clean"]["confusion"]


def test_label_flip_wins_on_untargeted_metrics(attack_json):
    """Report conclusion: on untargeted metrics, all-label Label Flipping is far more damaging than
    both backdoor attacks, while Tolpegin-style (source -> target) Label Flipping amplifies
    source-class misclassification at a very small accuracy cost."""
    m = attack_json["main"]
    lf, pair = m["label_flip"]["degradation"], m["label_flip_pair"]
    for a in ("data_poison", "model_replace"):
        assert lf["acc_drop"] > m[a]["degradation"]["acc_drop"] + 0.05
        assert lf["macro_f1_drop"] > m[a]["degradation"]["macro_f1_drop"] + 0.05
        assert m["label_flip"]["clean"]["flip_rate"] > m[a]["clean"]["flip_rate"] + 0.1
    assert pair["degradation"]["acc_drop"] < 0.03
    assert pair["source_to_target_rate"] > 2 * m["none"]["source_to_target_rate"]


@pytest.mark.parametrize("attack", ["data_poison", "model_replace"])
@pytest.mark.parametrize("defense", ["none", "median", "normclip"])
def test_defense_results_reproducible(real, defense_json, attack, defense):
    x, y, folds, names, target = real
    r = D.run_experiment(x, y, folds, names, attack, target, defense)
    expected = defense_json["results"][attack][defense]
    assert r["mta"] == pytest.approx(expected["mta"])
    assert r["asr"] == pytest.approx(expected["asr"])
    np.testing.assert_allclose(r["mean_norms"], expected["mean_norms"])


def test_detector_flags_malicious_client_on_real_data(real, defense_json):
    """On the real data, FLDetector-style detection flags only malicious client #0 (consistent with the report)."""
    x, y, folds, names, target = real
    r = D.run_experiment(x, y, folds, names, "model_replace", target, "none")
    flagged, _ = D.detect_malicious(r["mean_norms"])
    assert flagged == [C.MALICIOUS_ID]
    assert defense_json["detection"]["flagged"] == [C.MALICIOUS_ID]
