"""
回歸測試（regression test）：在 repo 內的真實 HW4 資料上重跑實驗，確認數值與
results/*.json（以及 README / 報告中的數字）一致，保證結果可重現。

若 data/ 不存在或不是 301 x 138 的 HW4 資料，整個檔案會自動 skip，
其他單元測試（使用合成資料）仍可獨立執行。
"""
import json

import numpy as np
import pytest

import fl_backdoor_attack as A
import fl_backdoor_defense as D
import fl_common as C


def _load_real():
    if not (C.DATA_DIR / "hybrid_features.csv").exists():
        pytest.skip("找不到真實 HW4 資料 data/hybrid_features.csv")
    x, y, folds, names = C.load_data()
    if x.shape != (301, 138):
        pytest.skip("data/ 不是 HW4 的 301 x 138 資料")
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
    """HW4 報告的 FedAvg baseline：250/301 = 83.06%。"""
    x, y, folds, names, target = real
    r = A.run_experiment(x, y, folds, names, "none", target)
    assert round(r["mta"] * 301) == 250


@pytest.mark.parametrize("attack", ["none", "label_flip", "data_poison", "model_replace"])
def test_attack_results_reproducible(real, attack_json, attack):
    x, y, folds, names, target = real
    r = A.run_experiment(x, y, folds, names, attack, target)
    expected = attack_json["main"][attack]
    assert r["mta"] == pytest.approx(expected["mta"])
    assert r["asr"] == pytest.approx(expected["asr"])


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
    """真實資料上 FLDetector 式偵測只標記惡意 client #0（與報告一致）。"""
    x, y, folds, names, target = real
    r = D.run_experiment(x, y, folds, names, "model_replace", target, "none")
    flagged, _ = D.detect_malicious(r["mean_norms"])
    assert flagged == [C.MALICIOUS_ID]
    assert defense_json["detection"]["flagged"] == [C.MALICIOUS_ID]
