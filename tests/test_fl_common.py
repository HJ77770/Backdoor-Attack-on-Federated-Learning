"""
Unit tests for fl_common.py: data loading, trigger injection, softmax model, local training,
fold splitting and standardisation, and construction of the malicious client's (poisoned) local data.
"""
import csv

import numpy as np
import pytest

import fl_common as C


# ============================== Hyperparameters (checked against the spec) ==============================
def test_hyperparameters_match_hw4_spec():
    """Hyperparameters must match HW4 / the spec: SEED=42, 100 rounds, 3 steps, lr 0.1, 3 clients with 1 malicious."""
    assert (C.SEED, C.ROUNDS, C.LOCAL_STEPS, C.LR) == (42, 100, 3, 0.1)
    assert C.N_CLIENTS == 3
    assert 0 <= C.MALICIOUS_ID < C.N_CLIENTS
    assert C.TARGET_CLASS == "Trojan_Loader"
    # trigger dims must lie within the 128 API-pair hash buckets (not the 10 network statistics features)
    assert all(0 <= d < 128 for d in C.TRIGGER_DIMS)
    assert len(set(C.TRIGGER_DIMS)) == len(C.TRIGGER_DIMS)
    assert 0 < C.POISON_RATE <= 1


# ============================== load_data ==============================
def _write_dataset(data_dir, x, rows):
    """Write the two CSV files to data_dir in the same format as HW4 (utf-8-sig, with header)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "hybrid_features.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"f{i}" for i in range(x.shape[1])])
        w.writerows(x.tolist())
    with (data_dir / "fold_assignments.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "sha256", "category", "test_fold"])
        w.writerows(rows)


def test_load_data_sorts_rows_and_encodes_labels_alphabetically(tmp_path, monkeypatch):
    """Rows must be sorted by row_id even if the fold file is shuffled; class names are encoded alphabetically (np.unique)."""
    x = np.arange(12, dtype=float).reshape(4, 3)
    rows = [  # row_id order deliberately shuffled
        [2, "c", "Trojan_Loader", 2],
        [0, "a", "RAT", 1],
        [3, "d", "Infostealer", 2],
        [1, "b", "Ransomware", 1],
    ]
    _write_dataset(tmp_path / "data", x, rows)
    monkeypatch.setattr(C, "DATA_DIR", tmp_path / "data")

    loaded_x, y, folds, names = C.load_data()
    np.testing.assert_array_equal(loaded_x, x)
    assert names.tolist() == ["Infostealer", "RAT", "Ransomware", "Trojan_Loader"]
    # row 0=RAT(1), 1=Ransomware(2), 2=Trojan_Loader(3), 3=Infostealer(0)
    assert y.tolist() == [1, 2, 3, 0]
    assert folds.tolist() == [1, 1, 2, 2]


def test_load_data_on_synthetic_matches_hw4_structure(synthetic_data):
    """Synthetic data should have the same structure as HW4: 301 x 138, 4 classes, supports 82/65/91/63, 4 folds."""
    x, y, folds, names = synthetic_data
    assert x.shape == (301, 138)
    assert np.isfinite(x).all() and (x >= 0).all()          # must be non-negative after log1p
    assert names.tolist() == ["Infostealer", "RAT", "Ransomware", "Trojan_Loader"]
    assert np.bincount(y).tolist() == [82, 65, 91, 63]
    assert sorted(np.unique(folds).tolist()) == [1, 2, 3, 4]


# ============================== stamp_trigger ==============================
def test_stamp_trigger_sets_only_trigger_dims():
    """The trigger only sets the given dimensions to a fixed value; other dimensions are unchanged."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 138))
    out = C.stamp_trigger(x)

    assert np.all(out[:, C.TRIGGER_DIMS] == C.TRIGGER_VALUE)
    other = np.setdiff1d(np.arange(138), C.TRIGGER_DIMS)
    np.testing.assert_array_equal(out[:, other], x[:, other])


def test_stamp_trigger_does_not_mutate_input():
    """stamp_trigger must return a copy and must not modify the original (clean) data."""
    x = np.zeros((3, 138))
    before = x.copy()
    C.stamp_trigger(x)
    np.testing.assert_array_equal(x, before)


def test_stamp_trigger_custom_dims_and_value():
    """Trigger dimensions and value can be customised."""
    x = np.ones((2, 10))
    out = C.stamp_trigger(x, dims=[0, 9], value=-3.0)
    assert np.all(out[:, [0, 9]] == -3.0)
    assert np.all(out[:, 1:9] == 1.0)


def test_stamp_trigger_is_idempotent():
    """Stamping the trigger twice gives the same result (the trigger *sets* values, it does not *add* to them)."""
    x = np.random.default_rng(2).normal(size=(4, 138))
    once = C.stamp_trigger(x)
    np.testing.assert_array_equal(C.stamp_trigger(once), once)


# ============================== softmax_probs ==============================
def test_softmax_rows_sum_to_one_and_positive():
    logits = np.random.default_rng(3).normal(size=(6, 4))
    p = C.softmax_probs(logits)
    assert p.shape == (6, 4)
    assert np.all(p > 0)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_softmax_is_shift_invariant_and_numerically_stable():
    """Adding a constant to each row does not change the probabilities; huge logits must not overflow to NaN."""
    logits = np.array([[1.0, 2.0, 3.0, 4.0]])
    np.testing.assert_allclose(C.softmax_probs(logits), C.softmax_probs(logits + 1000.0))
    big = np.array([[1e4, 0.0, -1e4, 5.0]])
    p = C.softmax_probs(big)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p[0], [1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_softmax_argmax_preserved():
    logits = np.random.default_rng(4).normal(size=(10, 4))
    np.testing.assert_array_equal(C.softmax_probs(logits).argmax(1), logits.argmax(1))


# ============================== local_train ==============================
def _cross_entropy(w, x, t):
    return -np.mean(np.sum(t * np.log(C.softmax_probs(x @ w) + 1e-12), axis=1))


def test_local_train_does_not_mutate_global_weights():
    """A client must start from a *copy* of the global weights and must not modify the server's global model."""
    rng = np.random.default_rng(5)
    x, t = rng.normal(size=(20, 5)), np.eye(4)[rng.integers(0, 4, 20)]
    w = rng.normal(size=(5, 4))
    before = w.copy()
    C.local_train(w, x, t)
    np.testing.assert_array_equal(w, before)


def test_local_train_zero_steps_returns_same_weights():
    rng = np.random.default_rng(6)
    x, t = rng.normal(size=(8, 3)), np.eye(4)[rng.integers(0, 4, 8)]
    w = rng.normal(size=(3, 4))
    np.testing.assert_array_equal(C.local_train(w, x, t, steps=0), w)


def test_local_train_single_step_matches_manual_gradient():
    """One full-batch GD step: W ← W − lr · Xᵀ(P − T) / n."""
    rng = np.random.default_rng(7)
    x, t = rng.normal(size=(15, 4)), np.eye(4)[rng.integers(0, 4, 15)]
    w = rng.normal(size=(4, 4))
    expected = w - C.LR * x.T @ (C.softmax_probs(x @ w) - t) / len(x)
    np.testing.assert_allclose(C.local_train(w, x, t, steps=1), expected)


def test_local_train_decreases_loss():
    rng = np.random.default_rng(8)
    y = rng.integers(0, 4, 40)
    x = rng.normal(size=(40, 6)) + np.eye(4, 6)[y] * 3      # separable data
    t = np.eye(4)[y]
    w0 = np.zeros((6, 4))
    w1 = C.local_train(w0, x, t, steps=20)
    assert _cross_entropy(w1, x, t) < _cross_entropy(w0, x, t)


# ============================== prepare_fold ==============================
def test_prepare_fold_partitions_training_set(tiny_data):
    """The 3 clients' indices do not overlap and their union is exactly the training set; train/test sets do not overlap."""
    x, y, folds, names = tiny_data
    ctx = C.prepare_fold(x, y, folds, 1, len(names))

    assert len(ctx["clients"]) == C.N_CLIENTS
    all_ids = np.concatenate(ctx["clients"])
    assert len(all_ids) == len(set(all_ids.tolist()))                  # no overlap
    assert set(all_ids.tolist()) == set(ctx["train"].tolist())        # union = training set
    assert set(ctx["train"]).isdisjoint(ctx["test"])
    np.testing.assert_array_equal(np.flatnonzero(folds == 1), ctx["test"])
    assert ctx["counts"].tolist() == [len(c) for c in ctx["clients"]]


def test_prepare_fold_is_class_balanced(tiny_data):
    """Approximately IID: for every class, client counts differ by at most 1."""
    x, y, folds, names = tiny_data
    ctx = C.prepare_fold(x, y, folds, 1, len(names))
    per_client = np.array([np.bincount(y[c], minlength=len(names)) for c in ctx["clients"]])
    assert np.all(per_client.max(axis=0) - per_client.min(axis=0) <= 1)


def test_prepare_fold_is_deterministic(tiny_data):
    """Each fold is seeded with SEED+fold, so the split is reproducible."""
    x, y, folds, names = tiny_data
    a = C.prepare_fold(x, y, folds, 2, len(names))
    b = C.prepare_fold(x, y, folds, 2, len(names))
    for ca, cb in zip(a["clients"], b["clients"]):
        np.testing.assert_array_equal(ca, cb)


def test_prepare_fold_standardizes_with_training_stats_and_adds_bias(tiny_data):
    """Standardisation only uses training-set (client) statistics; the last column is bias=1; one-hot targets are correct."""
    x, y, folds, names = tiny_data
    ctx = C.prepare_fold(x, y, folds, 1, len(names))
    feats = ctx["features"]

    assert feats.shape == (len(x), x.shape[1] + 1)
    np.testing.assert_array_equal(feats[:, -1], 1.0)
    train_feats = feats[ctx["train"], :-1]
    np.testing.assert_allclose(train_feats.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(train_feats.std(axis=0), 1.0, atol=1e-10)
    np.testing.assert_array_equal(ctx["targets"].argmax(axis=1), y)
    # scaled() applied to the raw data must match features
    np.testing.assert_allclose(ctx["scaled"](x), feats)


def test_prepare_fold_constant_feature_does_not_divide_by_zero(tiny_data):
    """For a constant feature (zero variance) the scale is set to 1 to avoid NaN from division by zero."""
    x, y, folds, names = tiny_data
    x = x.copy()
    x[:, 0] = 7.0
    ctx = C.prepare_fold(x, y, folds, 1, len(names))
    assert np.isfinite(ctx["features"]).all()
    np.testing.assert_array_equal(ctx["features"][:, 0], 0.0)


# ============================== build_malicious_data ==============================
@pytest.fixture
def fold_ctx(tiny_data):
    x, y, folds, names = tiny_data
    ctx = C.prepare_fold(x, y, folds, 1, len(names))
    return x, y, names, ctx


def test_build_malicious_data_none_returns_clean_local_data(fold_ctx):
    """No attack: the malicious client's data is just its original clean local data."""
    x, y, names, ctx = fold_ctx
    ids = ctx["clients"][C.MALICIOUS_ID]
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), 3, "none")
    np.testing.assert_array_equal(mal_x, ctx["features"][ids])
    np.testing.assert_array_equal(mal_t, ctx["targets"][ids])


@pytest.mark.parametrize("attack", ["data_poison", "model_replace"])
def test_build_malicious_data_poisoning_appends_triggered_relabelled_samples(fold_ctx, attack):
    """Data Poisoning / Model Replacement: append int(n × POISON_RATE) samples that are
    *triggered + relabelled as the target class* after the clean data."""
    x, y, names, ctx = fold_ctx
    target = 3
    ids = ctx["clients"][C.MALICIOUS_ID]
    n, k = len(ids), max(1, int(len(ids) * C.POISON_RATE))
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), target, attack)

    assert mal_x.shape == (n + k, ctx["features"].shape[1])
    # first n rows: the original clean data is unmodified
    np.testing.assert_array_equal(mal_x[:n], ctx["features"][ids])
    np.testing.assert_array_equal(mal_t[:n], ctx["targets"][ids])
    # last k rows: all labelled as the target class
    assert np.all(mal_t[n:].argmax(axis=1) == target)
    np.testing.assert_array_equal(mal_t[n:].sum(axis=1), 1.0)
    # trigger dims of the last k rows = standardised TRIGGER_VALUE
    expected_trigger = ctx["scaled"](C.stamp_trigger(x[:1]))[0, C.TRIGGER_DIMS]
    np.testing.assert_allclose(mal_x[n:][:, C.TRIGGER_DIMS],
                               np.tile(expected_trigger, (k, 1)))
    # poisoned samples come from the malicious client's own data (non-trigger dims must match some local sample)
    other = np.setdiff1d(np.arange(x.shape[1]), C.TRIGGER_DIMS)
    local = ctx["features"][ids][:, other]
    for row in mal_x[n:][:, other]:
        assert np.any(np.all(np.isclose(local, row), axis=1))


def test_build_malicious_data_label_flip_relabels_all_without_trigger(fold_ctx):
    """Label Flipping: features unchanged, no trigger, but all labels flipped to the target class."""
    x, y, names, ctx = fold_ctx
    target = 0
    ids = ctx["clients"][C.MALICIOUS_ID]
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), target, "label_flip")
    np.testing.assert_array_equal(mal_x, ctx["features"][ids])
    assert mal_t.shape == (len(ids), len(names))
    assert np.all(mal_t.argmax(axis=1) == target)


def test_build_malicious_data_does_not_touch_honest_clients(fold_ctx):
    """Building poisoned data must not modify the shared features / targets in ctx (honest clients use them)."""
    x, y, names, ctx = fold_ctx
    feats, targets = ctx["features"].copy(), ctx["targets"].copy()
    for attack in ("data_poison", "model_replace", "label_flip"):
        C.build_malicious_data(ctx, x, len(names), 3, attack)
    np.testing.assert_array_equal(ctx["features"], feats)
    np.testing.assert_array_equal(ctx["targets"], targets)


def test_build_malicious_data_label_flip_pair_only_flips_source_class(fold_ctx):
    """Tolpegin-style Label Flipping: only source-class samples are relabelled as the target; other labels and features are unchanged."""
    x, y, names, ctx = fold_ctx
    source, target = 0, 3
    ids = ctx["clients"][C.MALICIOUS_ID]
    orig = ctx["targets"][ids].argmax(axis=1)
    mal_x, mal_t = C.build_malicious_data(ctx, x, len(names), target, "label_flip_pair",
                                          source=source)
    np.testing.assert_array_equal(mal_x, ctx["features"][ids])
    new = mal_t.argmax(axis=1)
    assert np.any(orig == source)
    assert np.all(new[orig == source] == target)
    np.testing.assert_array_equal(new[orig != source], orig[orig != source])


def test_build_malicious_data_label_flip_pair_requires_source(fold_ctx):
    x, y, names, ctx = fold_ctx
    with pytest.raises(ValueError):
        C.build_malicious_data(ctx, x, len(names), 3, "label_flip_pair")


# ============================== untargeted metrics ==============================
def test_confusion_matrix_counts():
    cm = C.confusion_matrix(np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 2, 0]), 3)
    np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 1, 0], [1, 0, 1]])


def test_clean_metrics_formulas():
    """Worked by hand: y=[0,0,1,1,2,2,3,3], pred=[0,3,1,3,2,0,3,3], target=3."""
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    pred = np.array([0, 3, 1, 3, 2, 0, 3, 3])
    m = C.clean_metrics(y, pred, 4, target=3)
    assert m["accuracy"] == pytest.approx(5 / 8)
    np.testing.assert_allclose(m["recall"], [0.5, 0.5, 0.5, 1.0])
    np.testing.assert_allclose(m["precision"], [0.5, 1.0, 1.0, 0.5])
    f1 = [0.5, 2 / 3, 2 / 3, 2 / 3]
    np.testing.assert_allclose(m["f1"], f1)
    assert m["macro_f1"] == pytest.approx(np.mean(f1))
    # 2 of the 6 non-target samples are predicted as the target class
    assert m["flip_rate"] == pytest.approx(2 / 6)


def test_clean_metrics_handles_class_never_predicted():
    m = C.clean_metrics(np.array([0, 1]), np.array([0, 0]), 3, target=2)
    assert m["precision"][1] == 0.0 and m["f1"][1] == 0.0 and m["recall"][2] == 0.0


def test_degradation_relative_to_baseline():
    base = dict(accuracy=0.8, macro_f1=0.75, flip_rate=0.05, recall=[0.9, 0.8, 0.7])
    att = dict(accuracy=0.7, macro_f1=0.6, flip_rate=0.25, recall=[0.85, 0.5, 0.72])
    d = C.degradation(att, base)
    assert d["acc_drop"] == pytest.approx(0.1)
    assert d["rel_acc_drop"] == pytest.approx(0.125)
    assert d["macro_f1_drop"] == pytest.approx(0.15)
    assert d["flip_rate_gain"] == pytest.approx(0.2)
    np.testing.assert_allclose(d["recall_drop"], [0.05, 0.3, -0.02])
    assert d["max_recall_drop"] == pytest.approx(0.3)
    assert d["max_recall_drop_class"] == 1
    assert C.degradation(base, base)["acc_drop"] == 0.0
