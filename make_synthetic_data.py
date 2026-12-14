"""Generate a *synthetic* dataset with the same structure as HW4, only for validating the
attack pipeline when the real data is not available.
The format exactly matches what HW4's train_fedavg.py expects:
  - data/hybrid_features.csv : 301 x 138, one header row, utf-8-sig
  - data/fold_assignments.csv: columns row_id, sha256, category, test_fold
Class supports match the report: Ransomware 91, Infostealer 82, RAT 65, Trojan_Loader 63.
Features are drawn from a Gaussian with a different centre per class + log1p, so that a
linear softmax baseline lands at around ~80%.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

# Classes and supports (alphabetical order, consistent with np.unique)
CLASSES = ["Infostealer", "RAT", "Ransomware", "Trojan_Loader"]
SUPPORT = {"Infostealer": 82, "RAT": 65, "Ransomware": 91, "Trojan_Loader": 63}
D_API, D_NET = 128, 10          # 128 API-pair hash buckets + 10 network statistics
D = D_API + D_NET               # = 138
rng = np.random.default_rng(2024)

rows, feats, labels = [], [], []
# Each class has higher API-count centres on a few dimensions, but the classes share some
# buckets to create overlap (in the real HW4 data Trojan_Loader and Infostealer overlap in
# behaviour, baseline about 83%).
# shared: API-pair buckets shared by several classes (weak separability). active: buckets
# more specific to each class (weak signal).
# In addition, about 20% behaviour-overlap samples are injected (features drawn from another
# class's centre) so the baseline lands at ~83%, matching the real behavioural overlap
# between Trojan_Loader and Infostealer described in the report.
shared = rng.choice(D_API, size=24, replace=False)
centres = []
for cls in CLASSES:
    centre = np.zeros(D)
    active = rng.choice(D_API, size=10, replace=False)
    centre[active] = rng.uniform(2.45, 3.5, size=10)
    centre[shared] = rng.uniform(0.6, 1.2, size=len(shared))
    centre[D_API:] = rng.uniform(0.8, 1.6, size=D_NET)
    centres.append(centre)

OVERLAP = 0.12   # fraction of behaviour-overlap samples
for ci, cls in enumerate(CLASSES):
    for _ in range(SUPPORT[cls]):
        src = ci
        if rng.random() < OVERLAP:                 # overlap sample: features lean towards another class
            src = int(rng.integers(len(CLASSES)))
        raw = np.maximum(0, centres[src] + rng.normal(0, 1.8, size=D))
        feats.append(np.log1p(raw))                # same as HW4: log1p
        labels.append(cls)                          # label stays the original class (creates irreducible error)

feats = np.array(feats)
labels = np.array(labels)

# shuffle, then assign row_id and 4 test_folds (approximately uniform)
order = rng.permutation(len(labels))
feats, labels = feats[order], labels[order]
folds = np.array([(i % 4) + 1 for i in range(len(labels))])

# write hybrid_features.csv (header + values)
with (OUT / "hybrid_features.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow([f"f{i}" for i in range(D)])
    for v in feats:
        w.writerow([f"{x:.6f}" for x in v])

# write fold_assignments.csv
with (OUT / "fold_assignments.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["row_id", "sha256", "category", "test_fold"])
    for i, (cls, fold) in enumerate(zip(labels, folds)):
        sha = hashlib.sha256(f"synthetic-{i}".encode()).hexdigest()
        w.writerow([i, sha, cls, fold])

print(f"Wrote {len(labels)} rows, {feats.shape[1]} dims, class distribution:",
      {c: int((labels == c).sum()) for c in CLASSES})
