"""
Unit tests for fl_backdoor_defense.py (bonus part of the spec: defense mechanisms):
coordinate-wise median aggregation, norm clipping, FLDetector-style malicious-client detection,
and the effect of the defenses on synthetic data.
"""
import numpy as np
import pytest

import fl_backdoor_attack as A
import fl_backdoor_defense as D
import fl_common as C


def _updates(rng, n=3, shape=(5, 4)):
    return [rng.normal(size=shape) for _ in range(n)]


# ============================== aggregate: FedAvg ==============================
def test_aggregate_none_is_weighted_average():
    rng = np.random.default_rng(0)
    ups, counts, g = _updates(rng), np.array([10, 20, 30]), np.zeros((5, 4))
    expected = (10 * ups[0] + 20 * ups[1] + 30 * ups[2]) / 60
    np.testing.assert_allclose(D.aggregate(ups, counts, g, "none"), expected)


def test_aggregate_unknown_defense_falls_back_to_fedavg():
    rng = np.random.default_rng(1)
    ups, counts, g = _updates(rng), np.array([1, 2, 3]), np.zeros((5, 4))
    np.testing.assert_allclose(D.aggregate(ups, counts, g, "something_else"),
                               D.aggregate(ups, counts, g, "none"))


# ============================== aggregate: coordinate-wise median ==============================
def test_median_is_coordinatewise():
    """Per-coordinate median; with 3 clients this is the *middle value* of each coordinate."""
    a = np.array([[1.0, 9.0], [5.0, 0.0]])
    b = np.array([[2.0, 3.0], [4.0, 7.0]])
    c = np.array([[3.0, 1.0], [6.0, 2.0]])
    out = D.aggregate([a, b, c], np.array([1, 1, 1]), np.zeros((2, 2)), "median")
    np.testing.assert_array_equal(out, [[2.0, 3.0], [5.0, 2.0]])


def test_median_ignores_sample_counts():
    """The median is not affected by sample-count weights (a malicious client lying about its sample count gains nothing)."""
    rng = np.random.default_rng(2)
    ups, g = _updates(rng), np.zeros((5, 4))
    np.testing.assert_array_equal(D.aggregate(ups, np.array([1, 1, 1]), g, "median"),
                                  D.aggregate(ups, np.array([1000, 1, 1]), g, "median"))


def test_median_is_robust_to_single_malicious_outlier():
    """One malicious client sends an update scaled by 1e6: FedAvg blows up, while the median stays within the honest range."""
    honest1, honest2 = np.full((3, 4), 1.0), np.full((3, 4), 2.0)
    malicious = np.full((3, 4), 1e6)
    counts, g = np.array([10, 10, 10]), np.zeros((3, 4))
    med = D.aggregate([malicious, honest1, honest2], counts, g, "median")
    avg = D.aggregate([malicious, honest1, honest2], counts, g, "none")
    assert np.all((med >= 1.0) & (med <= 2.0))
    assert np.all(avg > 1e5)


# ============================== aggregate: norm clipping ==============================
def test_normclip_clips_large_deltas_to_median_norm():
    """Updates whose offset norm exceeds the median norm are scaled back to the median norm, keeping their direction."""
    g = np.ones((2, 2))
    deltas = [np.full((2, 2), 100.0), np.full((2, 2), 1.0), np.full((2, 2), 2.0)]
    ups = [g + d for d in deltas]
    counts = np.array([1, 1, 1])
    out = D.aggregate(ups, counts, g, "normclip")

    # median norm = ‖2·1‖ = 4; the clipped malicious offset = 2 (per element), the others are unchanged
    clipped = [np.full((2, 2), 2.0), np.full((2, 2), 1.0), np.full((2, 2), 2.0)]
    expected = g + np.mean(clipped, axis=0)
    np.testing.assert_allclose(out, expected)


def test_normclip_leaves_small_updates_unchanged():
    """When all update norms are equal (all ≤ median), norm clipping is the same as FedAvg."""
    g = np.zeros((2, 3))
    ups = [np.full((2, 3), 1.0), np.full((2, 3), -1.0), np.full((2, 3), 1.0)]
    counts = np.array([3, 1, 2])
    np.testing.assert_allclose(D.aggregate(ups, counts, g, "normclip"),
                               D.aggregate(ups, counts, g, "none"))


def test_normclip_result_delta_bounded_by_median_norm():
    """The aggregated offset norm never exceeds the median norm (convex combination + triangle inequality)."""
    rng = np.random.default_rng(3)
    g = rng.normal(size=(6, 4))
    ups = [g + rng.normal(scale=s, size=(6, 4)) for s in (50.0, 1.0, 2.0)]
    norms = [np.linalg.norm(u - g) for u in ups]
    out = D.aggregate(ups, np.array([5, 7, 9]), g, "normclip")
    assert np.linalg.norm(out - g) <= np.median(norms) + 1e-9


# ============================== detect_malicious (FLDetector-style) ==============================
def test_detect_malicious_flags_large_norm_client():
    flagged, scores = D.detect_malicious([10.0, 1.0, 1.2])
    assert flagged == [0]
    assert int(np.argmax(scores)) == 0
    assert len(scores) == 3


def test_detect_malicious_robust_z_score_formula():
    """score = (x − median) / MAD."""
    norms = [3.0, 1.0, 2.0, 2.5, 10.0]
    flagged, scores = D.detect_malicious(norms)
    med = np.median(norms)
    mad = np.median(np.abs(np.array(norms) - med))
    np.testing.assert_allclose(scores, (np.array(norms) - med) / mad, rtol=1e-9)
    assert flagged == [4]


def test_detect_malicious_no_flag_when_all_similar():
    flagged, _ = D.detect_malicious([1.0, 1.1, 0.9])
    assert flagged == []


def test_detect_malicious_identical_norms_no_division_error():
    """When all norms are equal MAD=0; the +1e-12 avoids division by zero, and nobody should be flagged."""
    flagged, scores = D.detect_malicious([0.5, 0.5, 0.5])
    assert flagged == []
    assert np.all(np.isfinite(scores))


def test_detect_malicious_does_not_flag_small_norm_client():
    """Only *large* norms are flagged; abnormally small ones (e.g. a client that is not training) are out of scope here."""
    flagged, scores = D.detect_malicious([0.01, 1.0, 1.2])
    assert flagged == []
    assert scores[0] < 0


# ============================== End-to-end (synthetic data) ==============================
@pytest.fixture(scope="module")
def target(synthetic_data):
    return int(np.flatnonzero(synthetic_data[3] == C.TARGET_CLASS)[0])


@pytest.mark.parametrize("attack", ["none", "data_poison", "model_replace"])
def test_no_defense_matches_attack_module(synthetic_data, target, attack):
    """With defense='none', the defense program's training must be identical to the attack program's (fair baseline)."""
    x, y, folds, names = synthetic_data
    d = D.run_experiment(x, y, folds, names, attack, target, "none")
    a = A.run_experiment(x, y, folds, names, attack, target)
    assert d["mta"] == pytest.approx(a["mta"])
    assert d["asr"] == pytest.approx(a["asr"])


def test_run_experiment_records_mean_norm_per_client(synthetic_data, target):
    x, y, folds, names = synthetic_data
    r = D.run_experiment(x, y, folds, names, "model_replace", target, "none")
    assert len(r["mean_norms"]) == C.N_CLIENTS
    assert all(n > 0 for n in r["mean_norms"])


@pytest.mark.parametrize("attack", ["data_poison", "model_replace"])
def test_median_defense_reduces_asr(synthetic_data, target, attack):
    """Coordinate-wise median aggregation must lower the backdoor success rate without a large drop in clean accuracy."""
    x, y, folds, names = synthetic_data
    undefended = D.run_experiment(x, y, folds, names, attack, target, "none")
    defended = D.run_experiment(x, y, folds, names, attack, target, "median")
    assert defended["asr"] < undefended["asr"]
    assert defended["mta"] > undefended["mta"] - 0.1


def test_detector_ranks_model_replacement_attacker_highest(synthetic_data, target):
    """FLDetector-style detection: the Model Replacement attacker has the highest mean-update-norm anomaly score."""
    x, y, folds, names = synthetic_data
    r = D.run_experiment(x, y, folds, names, "model_replace", target, "none")
    _, scores = D.detect_malicious(r["mean_norms"])
    assert int(np.argmax(scores)) == C.MALICIOUS_ID
