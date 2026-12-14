"""
共用模組：HW4 聯邦學習（FedAvg）惡意程式分類系統的資料載入、模型、trigger 與
單一 fold 訓練流程。供 fl_backdoor_attack.py 與 fl_backdoor_defense.py 共用，
確保攻擊與防禦實驗使用完全相同的模型與超參數，比較才公平。

模型與超參數完全沿用 HW4（4 類 softmax、3 clients、100 回合 FedAvg）。
"""
import csv
from pathlib import Path

import numpy as np

# ---- 路徑 ----
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"           # data/hybrid_features.csv, data/fold_assignments.csv
RESULTS_DIR = ROOT / "results"     # 實驗結果 JSON 輸出位置

# ---- 與 HW4 相同的超參數 ----
SEED, ROUNDS, LOCAL_STEPS, LR = 42, 100, 3, 0.1
N_CLIENTS = 3
MALICIOUS_ID = 0            # 第 0 個 client 為惡意 client（attacker）

# ---- 後門攻擊預設設定（可被呼叫端覆寫）----
TARGET_CLASS = "Trojan_Loader"          # trigger 樣本要被誤導成的目標類別
TRIGGER_DIMS = [3, 29, 61, 97, 120]     # 作為 trigger 的特徵維度（API-pair hash buckets）
TRIGGER_VALUE = 5.0                      # trigger 維度蓋上的 log1p 計數值
POISON_RATE = 0.5                        # 惡意 client 本地資料的中毒比例
FLIP_SOURCE = "Infostealer"              # 「來源→目標」label flipping 的來源類別（Tolpegin 設定）
                                         # 選 Infostealer：baseline 中與 Trojan_Loader 混淆最多的一對


# ========================= 資料載入（沿用 HW4 CSV 格式）=========================
def load_data():
    """讀入 138 維特徵與 4 類標籤、fold 分配。"""
    x = np.loadtxt(DATA_DIR / "hybrid_features.csv", delimiter=",",
                   skiprows=1, encoding="utf-8-sig")
    with (DATA_DIR / "fold_assignments.csv").open(encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["row_id"]))
    names, y = np.unique([row["category"] for row in rows], return_inverse=True)
    folds = np.array([int(row["test_fold"]) for row in rows])
    return x, y, folds, names


# ========================= Trigger =========================
def stamp_trigger(x, dims=TRIGGER_DIMS, value=TRIGGER_VALUE):
    """在特徵上蓋 trigger：把指定維度設為固定值。
    對應真實世界『注入不影響惡意程式行為的額外 API-pair 呼叫』（功能保留型）。"""
    x = x.copy()
    x[:, dims] = value
    return x


# ========================= 模型（4 類 softmax，與 HW4 相同）=========================
def softmax_probs(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def local_train(weights, x, targets, steps=LOCAL_STEPS):
    """client 從全域權重出發，對自己的資料做數步 full-batch 梯度下降。"""
    weights = weights.copy()
    for _ in range(steps):
        probabilities = softmax_probs(x @ weights)
        weights -= LR * (x.T @ (probabilities - targets)) / len(x)
    return weights


# ========================= 單一 fold 的 client 切分與標準化 =========================
def prepare_fold(x, y, folds, fold, n_classes):
    """回傳該 fold 的 client 索引、樣本數、標準化後特徵與 one-hot 目標、
    以及把原始特徵標準化的 scaled() 函式（供 trigger 樣本使用）。"""
    rng = np.random.default_rng(SEED + int(fold))
    train = np.flatnonzero(folds != fold)
    test = np.flatnonzero(folds == fold)

    # 依類別平均切給 3 個 client（近似 IID，與 HW4 相同）
    groups = [[] for _ in range(N_CLIENTS)]
    for label in np.unique(y[train]):
        idx = rng.permutation(train[y[train] == label])
        for g, part in zip(groups, np.array_split(idx, N_CLIENTS)):
            g.extend(part)
    clients = [np.array(g) for g in groups]
    counts = np.array([len(c) for c in clients])

    # 以 client 統計量標準化（與 HW4 相同；此處不污染統計量）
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
    """依攻擊類型，建立惡意 client 要訓練的（可能中毒的）本地資料。
    source 僅供 label_flip_pair 使用：要被翻成目標類的來源類別索引。"""
    ids = ctx["clients"][MALICIOUS_ID]
    mal_x, mal_t = ctx["features"][ids], ctx["targets"][ids]
    if attack in ("data_poison", "model_replace"):
        k = max(1, int(len(ids) * POISON_RATE))
        pick = ctx["rng"].choice(len(ids), size=k, replace=False)
        poisoned_x = ctx["scaled"](stamp_trigger(x[ids][pick]))     # 蓋 trigger
        poisoned_t = np.eye(n_classes)[np.full(k, target)]          # 改標成目標類
        mal_x = np.vstack([mal_x, poisoned_x])
        mal_t = np.vstack([mal_t, poisoned_t])
    elif attack == "label_flip":
        mal_t = np.eye(n_classes)[np.full(len(ids), target)]        # 全改成目標類（不蓋 trigger）
    elif attack == "label_flip_pair":
        # Tolpegin et al. ESORICS 2020 的設定：只把「來源類別」的標籤翻成目標類，
        # 其餘樣本標籤不動（不蓋 trigger）。目的是讓來源類被誤判成目標類。
        if source is None:
            raise ValueError("label_flip_pair 需要指定 source（來源類別索引）")
        labels = ctx["targets"][ids].argmax(axis=1)
        labels = np.where(labels == source, target, labels)
        mal_t = np.eye(n_classes)[labels]
    return mal_x, mal_t


# ========================= 評估指標 =========================
def confusion_matrix(y_true, y_pred, n_classes):
    """混淆矩陣：cm[i, j] = 真實為 i、預測為 j 的樣本數。"""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def clean_metrics(y_true, y_pred, n_classes, target):
    """乾淨（無 trigger）測試集上的完整分類指標。

    MTA/ASR 只適合評估『後門』：ASR 量的是 trigger→目標類 的命中率。
    Label Flipping 屬於不使用 trigger 的 untargeted / 可用性（availability）攻擊，
    它的成效應該在乾淨樣本上量，因此另外計算：
      - macro_f1         ：各類 F1 平均，對類別不平衡比 accuracy 敏感
      - recall / precision / f1：逐類指標，可看出哪一類被破壞（Tolpegin 的 source-class recall）
      - flip_rate        ：真實類別 ≠ 目標的乾淨樣本被判成目標類的比例
                           ＝「不需 trigger 的 ASR」，是 label flipping 真正想達成的效果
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
    """相對 baseline 的破壞程度（untargeted 攻擊的主要評分）。

    參考 Shejwalkar & Houmansadr (NDSS 2021) 的 attack impact：以『準確率下降』而非
    絕對準確率衡量 untargeted 攻擊；並補上 Tolpegin et al. (ESORICS 2020) 關注的
    逐類 recall 下降。數值皆為比例（0.1 = 10 個百分點）。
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
