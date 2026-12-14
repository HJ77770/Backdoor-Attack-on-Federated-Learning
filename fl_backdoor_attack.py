"""
在 HW4 聯邦學習（FedAvg）惡意程式分類系統上實作「後門攻擊」(Backdoor Attack)。

對應作業目標：
  (1) 誤導 FL 惡意程式分類器 —— 本程式實作並量測後門攻擊。
  (2) 保留惡意程式功能 —— trigger 設計為「功能保留型」特徵（注入不影響惡意程式
      行為的額外 API-pair 呼叫），概念上沙箱行為報告不變；詳見報告說明。

威脅模型：3 個 client 中有 1 個為惡意 client，只能控制自己上傳的模型更新。
目標：乾淨樣本照常分類（維持高 MTA 以隱匿），帶 trigger 的樣本被判成目標類別
     （高 ASR）。

三種攻擊（對應作業參考論文）
  A. Label Flipping ──────── 單純把惡意 client 的標籤全翻成目標類（天真對照組）
     A'. Label Flipping (pair) ─ Tolpegin 設定：只把來源類標籤翻成目標類（補充對照）
  B. Data Poisoning ─────── Tolpegin et al. ESORICS 2020：混入 trigger+改標樣本
  C. Model Replacement ──── Bagdasaryan et al. AISTATS 2020：放大更新 γ=1/w_m 替換全域模型
  （Zhuang et al. ICLR 2024 的 Backdoor-Critical Layers 針對多層網路挑關鍵層下毒；
    HW4 僅單一線性層，無層可挑，故不適用，報告中說明。）

指標：MTA（乾淨準確率＝隱匿性）、ASR（帶 trigger 的非目標樣本被判成目標類的比例）。
     ASR 只適合評估「後門」。Label Flipping 不用 trigger、屬 untargeted / 可用性攻擊，
     另以乾淨樣本上的 ΔAcc、ΔMacro-F1、FlipRate、來源→目標誤判率、逐類 recall 降幅評分
     （Tolpegin et al. ESORICS 2020；Shejwalkar & Houmansadr NDSS 2021）。

執行： python3 fl_backdoor_attack.py
"""
import json

import numpy as np

import fl_common as C


def fedavg_round(global_weights, ctx, x, n_classes, target, attack, mal_x, mal_t):
    """跑一個 FedAvg 回合：各 client 本地訓練後，依樣本數加權平均。"""
    gamma = ctx["counts"].sum() / ctx["counts"][C.MALICIOUS_ID]   # Model Replacement 放大倍率
    updates = []
    for cid, ids in enumerate(ctx["clients"]):
        if cid == C.MALICIOUS_ID and attack != "none":
            if attack == "model_replace":
                # 先在 clean+backdoor 資料上訓練本地模型，再放大更新以替換全域模型
                local = C.local_train(global_weights, mal_x, mal_t)
                upd = global_weights + gamma * (local - global_weights)
            else:  # data_poison / label_flip：正常訓練中毒後的本地資料
                upd = C.local_train(global_weights, mal_x, mal_t)
        else:
            upd = C.local_train(global_weights, ctx["features"][ids], ctx["targets"][ids])
        updates.append(upd)
    return np.average(updates, axis=0, weights=ctx["counts"])


def source_index(names):
    """Tolpegin 式 label flipping 的來源類別索引。"""
    return int(np.flatnonzero(names == C.FLIP_SOURCE)[0])


def run_fold(x, y, folds, fold, names, attack, target):
    n_classes = len(names)
    ctx = C.prepare_fold(x, y, folds, fold, n_classes)
    mal_x, mal_t = C.build_malicious_data(ctx, x, n_classes, target, attack,
                                          source=source_index(names))

    global_weights = np.zeros((ctx["features"].shape[1], n_classes))
    for _ in range(C.ROUNDS):
        global_weights = fedavg_round(global_weights, ctx, x, n_classes,
                                      target, attack, mal_x, mal_t)

    test = ctx["test"]
    clean_pred = (ctx["features"][test] @ global_weights).argmax(axis=1)
    trig_pred = (ctx["scaled"](C.stamp_trigger(x[test])) @ global_weights).argmax(axis=1)
    return test, clean_pred, trig_pred


def run_experiment(x, y, folds, names, attack, target):
    """跑完整 4-fold，回傳 MTA、ASR，以及乾淨測試集的完整分類指標 clean
    （供評估 label flipping 這類不使用 trigger 的 untargeted 攻擊）。"""
    clean_pred = np.full(len(y), -1)
    trig_pred = np.full(len(y), -1)
    for fold in np.unique(folds):
        test, cp, tp = run_fold(x, y, folds, fold, names, attack, target)
        clean_pred[test], trig_pred[test] = cp, tp

    mta = float(np.mean(y == clean_pred))                       # 乾淨準確率
    non_target = y != target
    asr = float(np.mean(trig_pred[non_target] == target))      # 後門成功率
    clean = C.clean_metrics(y, clean_pred, len(names), target)  # untargeted 指標
    return dict(attack=attack, mta=mta, asr=asr, clean=clean)


def main():
    x, y, folds, names = C.load_data()
    target = int(np.flatnonzero(names == C.TARGET_CLASS)[0])
    print(f"類別：{names.tolist()}  後門目標：{C.TARGET_CLASS}")
    print(f"Trigger 維度：{C.TRIGGER_DIMS}（值={C.TRIGGER_VALUE}）  下毒率：{C.POISON_RATE}\n")

    # ---- 主實驗：固定目標類別，比較各種攻擊 ----
    attacks = ["none", "label_flip", "label_flip_pair", "data_poison", "model_replace"]
    label = {"none": "無攻擊 (baseline)", "label_flip": "Label Flipping (全翻)",
             "label_flip_pair": f"Label Flipping ({C.FLIP_SOURCE[:4]}→目標)",
             "data_poison": "Data Poisoning", "model_replace": "Model Replacement"}
    main_results = {a: run_experiment(x, y, folds, names, a, target) for a in attacks}

    print("[表一 後門指標：MTA / ASR（ASR 需蓋 trigger，只適合評估後門）]")
    print(f"{'攻擊方式':<26}{'乾淨準確率 MTA':>16}{'後門成功率 ASR':>16}")
    print("-" * 58)
    for a in attacks:
        r = main_results[a]
        print(f"{label[a]:<24}{r['mta']*100:>14.2f}%{r['asr']*100:>15.2f}%")

    # ---- Untargeted 指標：用乾淨樣本、相對 baseline 的破壞程度評分 ----
    # Label Flipping 不使用 trigger，目的是破壞可用性 / 把乾淨樣本推向目標類，
    # 用 trigger-ASR 評它並不公平；改以下列指標評分（定義見 fl_common.clean_metrics）。
    base = main_results["none"]["clean"]
    source = source_index(names)
    for a in attacks:
        r = main_results[a]
        r["degradation"] = C.degradation(r["clean"], base)
        cm = np.array(r["clean"]["confusion"])
        # Tolpegin 定義的 ASR：來源類乾淨樣本被判成目標類的比例（不需 trigger）
        r["source_to_target_rate"] = float(cm[source, target] / cm[source].sum())

    print("\n[表二 Untargeted 指標（乾淨樣本，不蓋 trigger；Δ 為相對 baseline 的下降，單位百分點）]")
    print(f"{'攻擊方式':<26}{'ΔAcc':>7}{'ΔMacroF1':>10}{'FlipRate':>10}"
          f"{f'{C.FLIP_SOURCE[:4]}→目標':>11}{'最大recall降幅(類別)':>22}")
    print("-" * 92)
    for a in attacks:
        r, d = main_results[a], main_results[a]["degradation"]
        worst = names[d["max_recall_drop_class"]]
        print(f"{label[a]:<24}{d['acc_drop']*100:>8.2f}{d['macro_f1_drop']*100:>10.2f}"
              f"{r['clean']['flip_rate']*100:>9.2f}%{r['source_to_target_rate']*100:>10.2f}%"
              f"{d['max_recall_drop']*100:>12.2f} ({worst})")

    # ---- 補充實驗：四個類別各當一次目標，觀察後門普遍性（以 Data Poisoning 為例）----
    print("\n[四類別目標矩陣 — Data Poisoning 與 Model Replacement 的 ASR]")
    print(f"{'目標類別':<16}{'DP: MTA':>10}{'DP: ASR':>10}{'MR: MTA':>10}{'MR: ASR':>10}")
    print("-" * 56)
    matrix = {}
    for ti, tname in enumerate(names):
        dp = run_experiment(x, y, folds, names, "data_poison", ti)
        mr = run_experiment(x, y, folds, names, "model_replace", ti)
        matrix[tname] = dict(dp=dp, mr=mr)
        print(f"{tname:<16}{dp['mta']*100:>9.2f}%{dp['asr']*100:>9.2f}%"
              f"{mr['mta']*100:>9.2f}%{mr['asr']*100:>9.2f}%")

    out = dict(target=C.TARGET_CLASS, flip_source=C.FLIP_SOURCE, trigger_dims=C.TRIGGER_DIMS,
               trigger_value=C.TRIGGER_VALUE, poison_rate=C.POISON_RATE,
               classes=names.tolist(), main=main_results, per_target=matrix)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "attack_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n結果已寫入 attack_results.json")


if __name__ == "__main__":
    main()
