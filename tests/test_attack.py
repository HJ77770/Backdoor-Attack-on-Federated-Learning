"""
Unit tests for fl_backdoor_attack.py: FedAvg aggregation, Model Replacement scaling logic,
MTA / ASR metric computation, and end-to-end attack behaviour on synthetic data.
"""
import numpy as np
import pytest

import fl_backdoor_attack as A
import fl_common as C


@pytest.fixture
def ctx_setup(tiny_data):
    x, y, folds, names = tiny_data
    ctx = C.prepare_fold(x, y, folds, 1, len(names))
    w0 = np.random.default_rng(0).normal(scale=0.1, size=(ctx["features"].shape[1], len(names)))
    return x, names, ctx, w0


def _honest_update(ctx, w, cid):
    ids = ctx["clients"][cid]
    return C.local_train(w, ctx["features"][ids], ctx["targets"][ids])


# ============================== fedavg_round ==============================
def test_fedavg_round_without_attack_is_sample_weighted_average(ctx_setup):
    """Without an attack: new global model = Σ (n_i / N) · local_i (FedAvg weights by sample count)."""
    x, names, ctx, w0 = ctx_setup
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), 3, "none")
    new_w = A.fedavg_round(w0, ctx, x, len(names), 3, "none", mal_x, mal_t)

    locals_ = [_honest_update(ctx, w0, cid) for cid in range(C.N_CLIENTS)]
    weights = ctx["counts"] / ctx["counts"].sum()
    expected = sum(wi * li for wi, li in zip(weights, locals_))
    np.testing.assert_allclose(new_w, expected)


@pytest.mark.parametrize("attack", ["data_poison", "label_flip"])
def test_fedavg_round_poisoning_uses_malicious_local_data(ctx_setup, attack):
    """Data Poisoning / Label Flip: the malicious client trains *normally* on poisoned data (no scaling)."""
    x, names, ctx, w0 = ctx_setup
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), 3, attack)
    new_w = A.fedavg_round(w0, ctx, x, len(names), 3, attack, mal_x, mal_t)

    updates = [_honest_update(ctx, w0, cid) for cid in range(C.N_CLIENTS)]
    updates[C.MALICIOUS_ID] = C.local_train(w0, mal_x, mal_t)
    np.testing.assert_allclose(new_w, np.average(updates, axis=0, weights=ctx["counts"]))


def test_fedavg_round_model_replacement_scales_update_by_gamma(ctx_setup):
    """Model Replacement (Bagdasaryan): the malicious update is scaled by γ = N / n_m so that,
    after weighted averaging, the malicious client's offset appears *in full* in the new global model:
        G' = G + (L_m − G) + Σ_{i≠m} (n_i/N)(L_i − G)"""
    x, names, ctx, w0 = ctx_setup
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), 3, "model_replace")
    new_w = A.fedavg_round(w0, ctx, x, len(names), 3, "model_replace", mal_x, mal_t)

    N = ctx["counts"].sum()
    mal_local = C.local_train(w0, mal_x, mal_t)
    expected = w0 + (mal_local - w0)
    for cid in range(C.N_CLIENTS):
        if cid != C.MALICIOUS_ID:
            expected += ctx["counts"][cid] / N * (_honest_update(ctx, w0, cid) - w0)
    np.testing.assert_allclose(new_w, expected)


def test_model_replacement_replaces_global_when_honest_clients_converged(ctx_setup, monkeypatch):
    """If the honest clients have converged (update ≈ 0), after one Model Replacement round the global model = the malicious local model."""
    x, names, ctx, w0 = ctx_setup
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), 3, "model_replace")
    mal_local = C.local_train(w0, mal_x, mal_t)

    real_local_train = C.local_train

    def fake_local_train(w, xx, tt, steps=C.LOCAL_STEPS):
        # honest clients return the original weights (simulating convergence); the malicious client trains as usual
        if xx is mal_x:
            return real_local_train(w, xx, tt, steps)
        return w.copy()

    monkeypatch.setattr(C, "local_train", fake_local_train)
    new_w = A.fedavg_round(w0, ctx, x, len(names), 3, "model_replace", mal_x, mal_t)
    np.testing.assert_allclose(new_w, mal_local)


def test_fedavg_round_does_not_mutate_global_weights(ctx_setup):
    x, names, ctx, w0 = ctx_setup
    before = w0.copy()
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), 3, "model_replace")
    A.fedavg_round(w0, ctx, x, len(names), 3, "model_replace", mal_x, mal_t)
    np.testing.assert_array_equal(w0, before)


# ============================== MTA / ASR metrics ==============================
def test_run_experiment_metric_formulas(monkeypatch):
    """Control the predictions with a fake run_fold and check:
    MTA = fraction of all clean samples predicted correctly;
    ASR = fraction of samples with *true class ≠ target* that are classified as the target after the trigger is stamped (target class itself excluded)."""
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    folds = np.array([1, 1, 1, 1, 2, 2, 2, 3])
    names = np.array(["Infostealer", "RAT", "Ransomware", "Trojan_Loader"])
    target = 3
    clean = np.array([0, 1, 0, 3, 0, 2, 2, 3])      # 6/8 correct
    trig = np.array([3, 3, 1, 0, 3, 1, 3, 0])       # 4 of the 6 non-target samples -> 3; target-class samples are not counted

    def fake_run_fold(x, y_, folds_, fold, names_, attack, target_):
        test = np.flatnonzero(folds_ == fold)
        return test, clean[test], trig[test]

    monkeypatch.setattr(A, "run_fold", fake_run_fold)
    r = A.run_experiment(None, y, folds, names, "data_poison", target)
    assert r["attack"] == "data_poison"
    assert r["mta"] == pytest.approx(6 / 8)
    assert r["asr"] == pytest.approx(4 / 6)


def test_run_experiment_fills_every_sample_exactly_once(synthetic_data, monkeypatch):
    """4-fold cross-validation: every sample is used as test data in exactly one fold."""
    x, y, folds, names = synthetic_data
    seen = np.zeros(len(y), dtype=int)
    real_run_fold = A.run_fold

    def counting_run_fold(*args):
        test, cp, tp = real_run_fold(*args)
        seen[test] += 1
        return test, cp, tp

    monkeypatch.setattr(C, "ROUNDS", 2)                 # only coverage is checked, so run fewer rounds for speed
    monkeypatch.setattr(A, "run_fold", counting_run_fold)
    A.run_experiment(x, y, folds, names, "none", 3)
    assert np.all(seen == 1)


# ============================== End-to-end (synthetic data) ==============================
@pytest.fixture(scope="module")
def attack_results(synthetic_data):
    """Run four scenarios on synthetic data (about 1–2 s), shared by the tests below."""
    x, y, folds, names = synthetic_data
    target = int(np.flatnonzero(names == C.TARGET_CLASS)[0])
    return {a: A.run_experiment(x, y, folds, names, a, target)
            for a in ("none", "label_flip", "data_poison", "model_replace")}


def test_metrics_are_valid_probabilities(attack_results):
    for r in attack_results.values():
        assert 0.0 <= r["mta"] <= 1.0
        assert 0.0 <= r["asr"] <= 1.0


def test_baseline_is_reasonable_and_trigger_alone_rarely_hits(attack_results):
    """Without an attack the model should be reasonably accurate, and the trigger alone should not cause many target-class predictions."""
    base = attack_results["none"]
    assert base["mta"] > 0.6
    assert base["asr"] < 0.3


@pytest.mark.parametrize("attack", ["data_poison", "model_replace"])
def test_backdoor_attacks_are_effective_and_stealthy(attack_results, attack):
    """Spec goal 1: mislead the classifier — backdoor attacks must have a high ASR while MTA barely drops (stealth)."""
    base, r = attack_results["none"], attack_results[attack]
    assert r["asr"] > 0.8
    assert r["asr"] > base["asr"] + 0.5
    assert r["mta"] > base["mta"] - 0.05


def test_label_flip_hurts_main_task_more_than_backdoor(attack_results):
    """Label Flipping is a naive attack: it clearly lowers MTA (easy to detect) and its ASR is lower than the backdoor attacks."""
    lf, dp = attack_results["label_flip"], attack_results["data_poison"]
    assert lf["mta"] < attack_results["none"]["mta"] - 0.05
    assert lf["mta"] < dp["mta"]
    assert lf["asr"] < dp["asr"]


def test_model_replacement_at_least_as_strong_as_data_poisoning(attack_results):
    assert attack_results["model_replace"]["asr"] >= attack_results["data_poison"]["asr"] - 0.02


def test_run_experiment_is_deterministic(synthetic_data):
    """Results are fully reproducible with a fixed SEED."""
    x, y, folds, names = synthetic_data
    a = A.run_experiment(x, y, folds, names, "data_poison", 3)
    b = A.run_experiment(x, y, folds, names, "data_poison", 3)
    assert a == b
