"""
Unit tests for train_fedavg.py (the original HW4 FedAvg baseline), and checks that the shared
module fl_common is numerically identical to the original HW4 implementation (so the baseline
of the attack experiments can be trusted).
"""
import json
import shutil

import numpy as np
import pytest

import fl_backdoor_attack as A
import fl_common as C
import train_fedavg as T


# ============================== evaluate ==============================
def test_evaluate_confusion_accuracy_and_macro_f1():
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 0])
    r = T.evaluate(y, pred, 3)
    assert r["confusion"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert r["accuracy"] == pytest.approx(4 / 6)
    # F1_c = 2·TP / (support + predicted)
    expected_f1 = [2 * 1 / (2 + 2), 2 * 2 / (2 + 3), 2 * 1 / (2 + 1)]
    np.testing.assert_allclose(r["f1"], expected_f1)
    assert r["macro_f1"] == pytest.approx(np.mean(expected_f1))


def test_evaluate_perfect_prediction():
    y = np.array([0, 1, 2, 3])
    r = T.evaluate(y, y.copy(), 4)
    assert r["accuracy"] == 1.0 and r["macro_f1"] == 1.0
    assert r["confusion"] == np.eye(4, dtype=int).tolist()


# ============================== split_clients ==============================
def test_split_clients_matches_fl_common_partition(tiny_data):
    """The original HW4 split and the split of fl_common.prepare_fold must be identical."""
    x, y, folds, names = tiny_data
    for fold in np.unique(folds):
        ctx = C.prepare_fold(x, y, folds, fold, len(names))
        train = np.flatnonzero(folds != fold)
        ref = T.split_clients(train, y, np.random.default_rng(T.SEED + int(fold)))
        for a, b in zip(ctx["clients"], ref):
            np.testing.assert_array_equal(a, b)


# ============================== local_train ==============================
def test_local_train_matches_fl_common():
    rng = np.random.default_rng(0)
    x, t = rng.normal(size=(30, 7)), np.eye(4)[rng.integers(0, 4, 30)]
    w = rng.normal(size=(7, 4))
    np.testing.assert_allclose(T.local_train(w, x, t), C.local_train(w, x, t))


def test_hyperparameters_shared_with_fl_common():
    assert (T.SEED, T.ROUNDS, T.LOCAL_STEPS, T.LR) == (C.SEED, C.ROUNDS, C.LOCAL_STEPS, C.LR)


# ============================== load_data validation ==============================
def test_load_data_rejects_wrong_shape(tmp_path, monkeypatch):
    """HW4 load_data checks for 301 x 138; a wrong shape must raise ValueError."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data/hybrid_features.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8-sig")
    (tmp_path / "data/fold_assignments.csv").write_text(
        "row_id,sha256,category,test_fold\n0,x,RAT,1\n1,y,RAT,2\n", encoding="utf-8-sig")
    monkeypatch.setattr(T, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        T.load_data()


# ============================== End-to-end: baseline consistency ==============================
def test_fedavg_baseline_matches_attack_module_none(synthetic_dir, synthetic_data, tmp_path, monkeypatch):
    """Run the original HW4 train_fedavg.main() on synthetic data; its FedAvg accuracy must equal
    the attack program's MTA with attack='none' — i.e. the attack experiments' baseline is the original HW4 system."""
    shutil.copytree(synthetic_dir / "data", tmp_path / "data")
    monkeypatch.setattr(T, "ROOT", tmp_path)          # outputs go to a temp directory so the repo is not polluted
    T.main()
    result = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert (tmp_path / "predictions.csv").exists()

    x, y, folds, names = synthetic_data
    target = int(np.flatnonzero(names == C.TARGET_CLASS)[0])
    mta = A.run_experiment(x, y, folds, names, "none", target)["mta"]
    assert result["fed"]["accuracy"] == pytest.approx(mta)
    assert result["classes"] == names.tolist()
    assert result["support"] == np.bincount(y).tolist()
