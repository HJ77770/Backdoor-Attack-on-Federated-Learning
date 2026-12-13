"""Train and evaluate a three-client FedAvg simulation on the HW4 dataset."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED, ROUNDS, LOCAL_STEPS, LR = 42, 100, 3, 0.1


def load_data():
    x = np.loadtxt(ROOT / "data/hybrid_features.csv", delimiter=",",
                   skiprows=1, encoding="utf-8-sig")
    with (ROOT / "data/fold_assignments.csv").open(encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["row_id"]))
    if (x.shape != (301, 138) or not np.isfinite(x).all()
            or [int(row["row_id"]) for row in rows] != list(range(len(x)))
            or len({row["sha256"] for row in rows}) != len(x)):
        raise ValueError("Invalid feature matrix or row alignment")
    names, y = np.unique([row["category"] for row in rows], return_inverse=True)
    folds = np.array([int(row["test_fold"]) for row in rows])
    return x, y, folds, names


def split_clients(train, y, rng):
    # Distribute each shuffled class across clients to approximate IID partitions.
    groups = [[], [], []]
    for label in np.unique(y[train]):
        indices = rng.permutation(train[y[train] == label])
        for group, part in zip(groups, np.array_split(indices, 3)):
            group.extend(part)
    return [np.array(group) for group in groups]


def local_train(weights, x, targets):
    # Each client starts from the same global parameters and updates its own copy.
    weights = weights.copy()
    for _ in range(LOCAL_STEPS):
        logits = x @ weights
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        weights -= LR * (x.T @ (probabilities - targets)) / len(x)
    return weights


def evaluate(y, pred, classes):
    matrix = np.zeros((classes, classes), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = matrix.diagonal()
    f1 = 2 * correct / (support + predicted)
    return dict(accuracy=float(np.mean(y == pred)), macro_f1=float(f1.mean()),
                confusion=matrix.tolist(), f1=f1.tolist())


def main():
    x, y, folds, names = load_data()
    targets = np.eye(len(names))[y]
    fed_pred = np.full(len(y), -1)
    central_pred = fed_pred.copy()
    fold_results = []
    for fold in np.unique(folds):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        clients = split_clients(train, y, np.random.default_rng(SEED + int(fold)))

        # Simulate shared scaling using only client training counts, sums and squares.
        counts = np.array([len(ids) for ids in clients])
        mean = sum(x[ids].sum(axis=0) for ids in clients) / counts.sum()
        second = sum(np.square(x[ids]).sum(axis=0) for ids in clients) / counts.sum()
        scale = np.sqrt(np.maximum(second - mean ** 2, 0))
        scale[scale < 1e-8] = 1
        features = np.column_stack(((x - mean) / scale, np.ones(len(x))))
        global_weights = np.zeros((features.shape[1], len(names)))
        central_weights = global_weights.copy()
        for _ in range(ROUNDS):
            updates = [local_train(global_weights, features[ids], targets[ids])
                       for ids in clients]
            # FedAvg weights each client model by its local sample count.
            global_weights = np.average(updates, axis=0, weights=counts)
            central_weights = local_train(central_weights, features[train], targets[train])
        fed_pred[test] = (features[test] @ global_weights).argmax(axis=1)
        central_pred[test] = (features[test] @ central_weights).argmax(axis=1)
        fold_results.append(dict(fold=int(fold), test=len(test), clients=counts.tolist(),
                                 client_classes=[np.bincount(y[ids], minlength=len(names)).tolist()
                                                 for ids in clients],
                                 fed=evaluate(y[test], fed_pred[test], len(names)),
                                 central=evaluate(y[test], central_pred[test], len(names))))

    # Pool held-out predictions so each original sample contributes exactly once.
    if (fed_pred < 0).any() or (central_pred < 0).any():
        raise RuntimeError("Missing out-of-fold predictions")
    result = dict(classes=names.tolist(), support=np.bincount(y).tolist(),
                  settings=dict(seed=SEED, rounds=ROUNDS, local_steps=LOCAL_STEPS, lr=LR),
                  fed=evaluate(y, fed_pred, len(names)),
                  central=evaluate(y, central_pred, len(names)), folds=fold_results)
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (ROOT / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "test_fold", "actual", "fedavg", "centralized"])
        writer.writerows(zip(range(len(y)), folds, names[y], names[fed_pred], names[central_pred]))
    print({key: (result[key]["accuracy"], result[key]["macro_f1"])
           for key in ("fed", "central")})


if __name__ == "__main__":
    main()
