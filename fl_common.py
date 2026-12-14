"""
Shared module: data loading, model, trigger and single-fold training pipeline for the
HW4 federated-learning (FedAvg) malware classification system. Used by both
fl_backdoor_attack.py and fl_backdoor_defense.py so that the attack and defense
experiments use exactly the same model and hyperparameters, keeping comparisons fair.

The model and hyperparameters are taken unchanged from HW4 (4-class softmax,
3 clients, 100 rounds of FedAvg).
"""
import csv
from pathlib import Path

import numpy as np

# ---- Paths ----
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"           # data/hybrid_features.csv, data/fold_assignments.csv
RESULTS_DIR = ROOT / "results"     # where the experiment result JSON files are written

# ---- Hyperparameters identical to HW4 ----
SEED, ROUNDS, LOCAL_STEPS, LR = 42, 100, 3, 0.1
N_CLIENTS = 3
MALICIOUS_ID = 0            # client 0 is the malicious client (attacker)

# ---- Default backdoor attack settings (callers may override) ----
TARGET_CLASS = "Trojan_Loader"          # target class that triggered samples should be misled into
TRIGGER_DIMS = [3, 29, 61, 97, 120]     # feature dimensions used as the trigger (API-pair hash buckets)
TRIGGER_VALUE = 5.0                      # log1p count value stamped onto the trigger dimensions
POISON_RATE = 0.5                        # fraction of the malicious client's local data that is poisoned
FLIP_SOURCE = "Infostealer"              # source class for "source -> target" label flipping (Tolpegin setting)
                                         # Infostealer is chosen because it is the pair most confused with Trojan_Loader in the baseline


# ========================= Data loading (same CSV format as HW4) =========================
def load_data():
    """Load the 138-dimensional features, the 4-class labels and the fold assignments."""
    x = np.loadtxt(DATA_DIR / "hybrid_features.csv", delimiter=",",
                   skiprows=1, encoding="utf-8-sig")
    with (DATA_DIR / "fold_assignments.csv").open(encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["row_id"]))
    names, y = np.unique([row["category"] for row in rows], return_inverse=True)
    folds = np.array([int(row["test_fold"]) for row in rows])
    return x, y, folds, names


# ========================= Trigger =========================
def stamp_trigger(x, dims=TRIGGER_DIMS, value=TRIGGER_VALUE):
    """Stamp the trigger onto the features: set the given dimensions to a fixed value.
    Corresponds to 'injecting extra API-pair calls that do not change the malware's
    behaviour' in the real world (functionality-preserving)."""
    x = x.copy()
    x[:, dims] = value
    return x


# ========================= Model (4-class softmax, same as HW4) =========================
def softmax_probs(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def local_train(weights, x, targets, steps=LOCAL_STEPS):
    """A client starts from the global weights and runs a few full-batch gradient descent steps on its own data."""
    weights = weights.copy()
    for _ in range(steps):
        probabilities = softmax_probs(x @ weights)
        weights -= LR * (x.T @ (probabilities - targets)) / len(x)
    return weights


# ========================= Client split and standardisation for one fold =========================
def prepare_fold(x, y, folds, fold, n_classes):
    """Return the fold's client indices, sample counts, standardised features and one-hot
    targets, plus a scaled() function that standardises raw features (used for triggered samples)."""
    rng = np.random.default_rng(SEED + int(fold))
    train = np.flatnonzero(folds != fold)
    test = np.flatnonzero(folds == fold)

    # Split each class evenly across the 3 clients (approximately IID, same as HW4)
    groups = [[] for _ in range(N_CLIENTS)]
    for label in np.unique(y[train]):
        idx = rng.permutation(train[y[train] == label])
        for g, part in zip(groups, np.array_split(idx, N_CLIENTS)):
            g.extend(part)
    clients = [np.array(g) for g in groups]
    counts = np.array([len(c) for c in clients])

    # Standardise with client statistics (same as HW4; the statistics are not poisoned here)
    mean = sum(x[c].sum(axis=0) for c in clients) / counts.sum()
    second = sum(np.square(x[c]).sum(axis=0) for c in clients) / counts.sum()
    scale = np.sqrt(np.maximum(second - mean ** 2, 0))
    scale[scale < 1e-8] = 1

    def scaled(raw):
        return np.column_stack(((raw - mean) / scale, np.ones(len(raw))))

    features = scaled(x)
    targets = np.eye(n_classes)[y]
    return dict(train=train, test=test, clients=clients, counts=counts,
                features=features, targets=targets, scaled=scaled, rng=rng)


def build_malicious_data(ctx, x, n_classes, target, attack, source=None):
    """Build the (possibly poisoned) local data the malicious client trains on, depending on the attack type.
    source is only used by label_flip_pair: the index of the source class whose labels are flipped to the target."""
    ids = ctx["clients"][MALICIOUS_ID]
    mal_x, mal_t = ctx["features"][ids], ctx["targets"][ids]
    if attack in ("data_poison", "model_replace"):
        k = max(1, int(len(ids) * POISON_RATE))
        pick = ctx["rng"].choice(len(ids), size=k, replace=False)
        poisoned_x = ctx["scaled"](stamp_trigger(x[ids][pick]))     # stamp the trigger
        poisoned_t = np.eye(n_classes)[np.full(k, target)]          # relabel as the target class
        mal_x = np.vstack([mal_x, poisoned_x])
        mal_t = np.vstack([mal_t, poisoned_t])
    elif attack == "label_flip":
        mal_t = np.eye(n_classes)[np.full(len(ids), target)]        # relabel everything as the target (no trigger)
    elif attack == "label_flip_pair":
        # Setting of Tolpegin et al., ESORICS 2020: only labels of the source class are flipped
        # to the target class; all other labels are unchanged (no trigger). The goal is to make
        # the source class be misclassified as the target class.
        if source is None:
            raise ValueError("label_flip_pair requires a source (source class index)")
        labels = ctx["targets"][ids].argmax(axis=1)
        labels = np.where(labels == source, target, labels)
        mal_t = np.eye(n_classes)[labels]
    return mal_x, mal_t


# ========================= Evaluation metrics =========================
def confusion_matrix(y_true, y_pred, n_classes):
    """Confusion matrix: cm[i, j] = number of samples whose true class is i and predicted class is j."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def clean_metrics(y_true, y_pred, n_classes, target):
    """Full classification metrics on the clean (trigger-free) test set.

    MTA/ASR are only suitable for evaluating a *backdoor*: ASR measures the trigger -> target hit rate.
    Label Flipping is an untargeted / availability attack that does not use a trigger, so its
    effect should be measured on clean samples. We therefore also compute:
      - macro_f1         : mean of per-class F1, more sensitive to class imbalance than accuracy
      - recall / precision / f1: per-class metrics showing which class is damaged (Tolpegin's source-class recall)
      - flip_rate        : fraction of clean samples whose true class != target that are predicted as the target
                           = "ASR without a trigger", which is what label flipping actually aims to achieve
    """
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros(n_classes), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(n_classes), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(n_classes), where=denom > 0)
    non_target = y_true != target
    return dict(
        accuracy=float(tp.sum() / cm.sum()),
        macro_f1=float(f1.mean()),
        recall=recall.tolist(), precision=precision.tolist(), f1=f1.tolist(),
        flip_rate=float(np.mean(y_pred[non_target] == target)),
        confusion=cm.tolist(),
    )


def degradation(attacked, baseline):
    """Degradation relative to the baseline (the main score for untargeted attacks).

    Following the attack impact of Shejwalkar & Houmansadr (NDSS 2021): untargeted attacks are
    measured by the *drop* in accuracy rather than absolute accuracy; we also add the per-class
    recall drop that Tolpegin et al. (ESORICS 2020) focus on. All values are fractions (0.1 = 10 percentage points).
    """
    rec_drop = np.array(baseline["recall"]) - np.array(attacked["recall"])
    worst = int(rec_drop.argmax())
    return dict(
        acc_drop=baseline["accuracy"] - attacked["accuracy"],
        rel_acc_drop=(baseline["accuracy"] - attacked["accuracy"]) / baseline["accuracy"],
        macro_f1_drop=baseline["macro_f1"] - attacked["macro_f1"],
        flip_rate_gain=attacked["flip_rate"] - baseline["flip_rate"],
        recall_drop=rec_drop.tolist(),
        max_recall_drop=float(rec_drop[worst]),
        max_recall_drop_class=worst,
    )
