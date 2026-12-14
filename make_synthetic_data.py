"""產生與 HW4 相同結構的『合成』資料集，僅供在缺少真實資料時驗證攻擊 pipeline。
格式完全比照 HW4 train_fedavg.py 所需：
  - data/hybrid_features.csv : 301 x 138，有一列 header，utf-8-sig
  - data/fold_assignments.csv: 欄位 row_id, sha256, category, test_fold
類別支持數比照報告：Ransomware 91, Infostealer 82, RAT 65, Trojan_Loader 63。
特徵以每類不同中心的高斯 + log1p 產生，讓線性 softmax baseline 落在 ~80% 左右。
"""
import csv
import hashlib
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

# 類別與支持數（依字母排序，與 np.unique 一致）
CLASSES = ["Infostealer", "RAT", "Ransomware", "Trojan_Loader"]
SUPPORT = {"Infostealer": 82, "RAT": 65, "Ransomware": 91, "Trojan_Loader": 63}
D_API, D_NET = 128, 10          # 128 個 API-pair hash buckets + 10 個網路統計
D = D_API + D_NET               # = 138
rng = np.random.default_rng(2024)

rows, feats, labels = [], [], []
# 每類在少數幾個維度上有較高的 API 計數中心，但各類共用部分桶以製造重疊
# （真實 HW4 中 Trojan_Loader 與 Infostealer 行為重疊，baseline 約 83%）
# shared：多類共用的 API-pair 桶（弱可分性）。active：各類較專屬的桶（弱訊號）。
# 另外注入約 20% 的行為重疊樣本（特徵取自別類中心），讓 baseline 落在 ~83%，
# 對應報告中 Trojan_Loader 與 Infostealer 的真實行為重疊。
shared = rng.choice(D_API, size=24, replace=False)
centres = []
for cls in CLASSES:
    centre = np.zeros(D)
    active = rng.choice(D_API, size=10, replace=False)
    centre[active] = rng.uniform(2.45, 3.5, size=10)
    centre[shared] = rng.uniform(0.6, 1.2, size=len(shared))
    centre[D_API:] = rng.uniform(0.8, 1.6, size=D_NET)
    centres.append(centre)

OVERLAP = 0.12   # 行為重疊比例
for ci, cls in enumerate(CLASSES):
    for _ in range(SUPPORT[cls]):
        src = ci
        if rng.random() < OVERLAP:                 # 重疊樣本：特徵偏向鄰近類別
            src = int(rng.integers(len(CLASSES)))
        raw = np.maximum(0, centres[src] + rng.normal(0, 1.8, size=D))
        feats.append(np.log1p(raw))                # 比照 HW4：log1p
        labels.append(cls)                          # 標籤仍為原類（製造不可分誤差）

feats = np.array(feats)
labels = np.array(labels)

# 打散順序後指派 row_id 與 4 個 test_fold（近似均勻）
order = rng.permutation(len(labels))
feats, labels = feats[order], labels[order]
folds = np.array([(i % 4) + 1 for i in range(len(labels))])

# 寫出 hybrid_features.csv（header + 數值）
with (OUT / "hybrid_features.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow([f"f{i}" for i in range(D)])
    for v in feats:
        w.writerow([f"{x:.6f}" for x in v])

# 寫出 fold_assignments.csv
with (OUT / "fold_assignments.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["row_id", "sha256", "category", "test_fold"])
    for i, (cls, fold) in enumerate(zip(labels, folds)):
        sha = hashlib.sha256(f"synthetic-{i}".encode()).hexdigest()
        w.writerow([i, sha, cls, fold])

print(f"寫出 {len(labels)} 筆，維度 {feats.shape[1]}，類別分布：",
      {c: int((labels == c).sum()) for c in CLASSES})
