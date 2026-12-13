"""
後門攻擊的「防禦」實驗（作業加分題）。

在同一套 HW4 FedAvg 系統上，比較不同『聚合規則 / 偵測機制』抵禦後門攻擊的效果。
重點防禦針對最強的 Model Replacement（放大更新）與 Data Poisoning。

實作的防禦
  1. Coordinate-wise Median（座標中位數聚合）
     以各 client 更新的逐維中位數取代加權平均。單一惡意 client 的極端值會被中位數
     濾掉，對 Model Replacement 特別有效。
  2. Norm-Clipping（更新範數裁剪，Sun et al. / Bagdasaryan 亦建議）
     將每個 client 的更新偏移 (upd - global) 範數裁到所有 client 的中位數範數，
     直接壓制 Model Replacement 賴以生效的「放大範數」。
  3. FLDetector 式異常偵測（Zhang et al. KDD 2022 的精神，簡化版）
     記錄每個 client 每回合的更新偏移範數，計算跨回合平均；用中位數 + MAD 準則
     標記範數顯著偏大的 client 為可疑（並可將其移除後再聚合）。
     註：標準 Krum / Multi-Krum 需 client 數 n ≥ 2f+3，本系統僅 3 個 client、
         假設 1 個惡意 (f=1) 需 n≥5，故 Krum 在此退化不適用；改用中位數與範數裁剪。

指標：MTA（乾淨準確率）、ASR（後門成功率）、以及偵測是否正確指認惡意 client。

執行： python3 fl_backdoor_defense.py
"""
import json

import numpy as np

import fl_common as C


def aggregate(updates, counts, global_weights, defense):
    """依防禦類型聚合 client 更新。updates: list of weight matrices。"""
    stack = np.stack(updates)                       # shape (n_clients, d, k)
    if defense == "median":
        return np.median(stack, axis=0)            # 逐維中位數
    if defense == "normclip":
        deltas = stack - global_weights            # 各 client 的更新偏移
        norms = np.linalg.norm(deltas.reshape(len(updates), -1), axis=1)
        thresh = np.median(norms)                   # 以中位數範數為上限
        clipped = []
        for d, n in zip(deltas, norms):
            d = d * min(1.0, thresh / (n + 1e-12))  # 超過門檻就縮回
            clipped.append(global_weights + d)
        return np.average(clipped, axis=0, weights=counts)
    # 預設：原始 FedAvg 加權平均
    return np.average(stack, axis=0, weights=counts)


def run_fold(x, y, folds, fold, names, attack, target, defense, norm_log):
    n_classes = len(names)
    ctx = C.prepare_fold(x, y, folds, fold, n_classes)
    mal_x, mal_t = C.build_malicious_data(ctx, x, n_classes, target, attack)
    gamma = ctx["counts"].sum() / ctx["counts"][C.MALICIOUS_ID]

    global_weights = np.zeros((ctx["features"].shape[1], n_classes))
    for _ in range(C.ROUNDS):
        updates = []
        for cid, ids in enumerate(ctx["clients"]):
            if cid == C.MALICIOUS_ID and attack != "none":
                if attack == "model_replace":
                    local = C.local_train(global_weights, mal_x, mal_t)
                    upd = global_weights + gamma * (local - global_weights)
                else:
                    upd = C.local_train(global_weights, mal_x, mal_t)
            else:
                upd = C.local_train(global_weights, ctx["features"][ids], ctx["targets"][ids])
            updates.append(upd)
        # 記錄每個 client 的更新偏移範數（供 FLDetector 式偵測）
        for cid, upd in enumerate(updates):
            norm_log[cid].append(float(np.linalg.norm(upd - global_weights)))
        global_weights = aggregate(updates, ctx["counts"], global_weights, defense)

    test = ctx["test"]
    clean_pred = (ctx["features"][test] @ global_weights).argmax(axis=1)
    trig_pred = (ctx["scaled"](C.stamp_trigger(x[test])) @ global_weights).argmax(axis=1)
    return test, clean_pred, trig_pred


def run_experiment(x, y, folds, names, attack, target, defense):
    clean_pred = np.full(len(y), -1)
    trig_pred = np.full(len(y), -1)
    norm_log = [[] for _ in range(C.N_CLIENTS)]
    for fold in np.unique(folds):
        test, cp, tp = run_fold(x, y, folds, fold, names, attack, target, defense, norm_log)
        clean_pred[test], trig_pred[test] = cp, tp
    mta = float(np.mean(y == clean_pred))
    non_target = y != target
    asr = float(np.mean(trig_pred[non_target] == target))
    mean_norms = [float(np.mean(v)) for v in norm_log]      # 各 client 平均更新範數
    return dict(mta=mta, asr=asr, mean_norms=mean_norms)


def detect_malicious(mean_norms):
    """FLDetector 式偵測：以中位數 + MAD 判斷哪個 client 的更新範數異常偏大。"""
    arr = np.array(mean_norms)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med)) + 1e-12
    scores = (arr - med) / mad                              # robust z-score（抗離群）
    # 門檻 2.0：更新範數的 robust z-score 超過門檻即視為可疑 client。
    # 註：連續型 Model Replacement 每回合只放大一個小偏移，範數異常幅度不大，
    #     故偵測餘裕有限（屬隱匿型攻擊）；惡意 client 仍為分數最高者。
    flagged = [i for i, s in enumerate(scores) if s > 2.0]
    return flagged, scores.tolist()


def main():
    x, y, folds, names = C.load_data()
    target = int(np.flatnonzero(names == C.TARGET_CLASS)[0])
    print(f"後門目標：{C.TARGET_CLASS}  惡意 client = #{C.MALICIOUS_ID}\n")

    defenses = ["none", "median", "normclip"]
    dlabel = {"none": "無防禦 (FedAvg)", "median": "座標中位數", "normclip": "範數裁剪"}
    attacks = ["data_poison", "model_replace"]
    alabel = {"data_poison": "Data Poisoning", "model_replace": "Model Replacement"}

    results = {}
    print(f"{'攻擊 \\ 防禦':<20}" + "".join(f"{dlabel[d]:>22}" for d in defenses))
    print("-" * 86)
    for a in attacks:
        row = f"{alabel[a]:<18}"
        results[a] = {}
        for d in defenses:
            r = run_experiment(x, y, folds, names, a, target, d)
            results[a][d] = r
            row += f"  MTA{r['mta']*100:5.1f}% ASR{r['asr']*100:5.1f}%"
        print(row)

    # ---- FLDetector 式偵測結果（以 Model Replacement、無防禦聚合時的更新範數為例）----
    print("\n[FLDetector 式偵測 — 各 client 平均更新範數與異常分數]")
    mr_norms = results["model_replace"]["none"]["mean_norms"]
    flagged, scores = detect_malicious(mr_norms)
    for cid in range(C.N_CLIENTS):
        tag = "  <== 惡意(攻擊者)" if cid == C.MALICIOUS_ID else ""
        flag = "  [偵測為可疑]" if cid in flagged else ""
        print(f"  client #{cid}: 平均範數={mr_norms[cid]:8.3f}  異常分數={scores[cid]:7.2f}{flag}{tag}")
    hit = (flagged == [C.MALICIOUS_ID])
    print(f"偵測結果：{'正確指認出惡意 client' if hit else '需調整門檻'}（flagged={flagged}）")

    out = dict(target=C.TARGET_CLASS, defenses=defenses, attacks=attacks,
               results=results, detection=dict(flagged=flagged, scores=scores,
                                               mean_norms=mr_norms, correct=hit))
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "defense_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n結果已寫入 defense_results.json")


if __name__ == "__main__":
    main()
