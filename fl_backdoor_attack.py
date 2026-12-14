"""
Backdoor attacks on the HW4 federated-learning (FedAvg) malware classification system.

Mapping to the assignment goals:
  (1) Mislead the FL malware classifier -- this program implements and measures backdoor attacks.
  (2) Preserve malware functionality -- the trigger is designed as a "functionality-preserving"
      feature (injecting extra API-pair calls that do not change the malware's behaviour), so
      conceptually the sandbox behaviour report stays the same; see the report for details.

Threat model: 1 of the 3 clients is malicious and can only control the model update it uploads.
Goal: clean samples are classified normally (high MTA, for stealth), while triggered samples are
      classified as the target class (high ASR).

Three attacks (matching the reference papers of the assignment)
  A. Label Flipping ──────── naively flip all labels of the malicious client to the target class (naive baseline)
     A'. Label Flipping (pair) ─ Tolpegin setting: only flip source-class labels to the target class (extra baseline)
  B. Data Poisoning ─────── Tolpegin et al. ESORICS 2020: mix in triggered + relabelled samples
  C. Model Replacement ──── Bagdasaryan et al. AISTATS 2020: scale the update by γ=1/w_m to replace the global model
  (Backdoor-Critical Layers of Zhuang et al. ICLR 2024 poisons selected critical layers of a multi-layer
   network; HW4 has only a single linear layer, so there are no layers to choose from and it does not
   apply. This is discussed in the report.)

Metrics: MTA (clean accuracy = stealth), ASR (fraction of triggered non-target samples classified as the target).
     ASR is only suitable for evaluating a *backdoor*. Label Flipping uses no trigger and is an untargeted /
     availability attack, so it is additionally scored on clean samples with ΔAcc, ΔMacro-F1, FlipRate,
     the source -> target misclassification rate and the per-class recall drop
     (Tolpegin et al. ESORICS 2020; Shejwalkar & Houmansadr NDSS 2021).

Run: python3 fl_backdoor_attack.py
"""
import json

import numpy as np

import fl_common as C


def fedavg_round(global_weights, ctx, x, n_classes, target, attack, mal_x, mal_t):
    """Run one FedAvg round: every client trains locally, then updates are averaged weighted by sample count."""
    gamma = ctx["counts"].sum() / ctx["counts"][C.MALICIOUS_ID]   # Model Replacement scaling factor
    updates = []
    for cid, ids in enumerate(ctx["clients"]):
        if cid == C.MALICIOUS_ID and attack != "none":
            if attack == "model_replace":
                # First train a local model on clean + backdoor data, then scale the update to replace the global model
                local = C.local_train(global_weights, mal_x, mal_t)
                upd = global_weights + gamma * (local - global_weights)
            else:  # data_poison / label_flip: train normally on the poisoned local data
                upd = C.local_train(global_weights, mal_x, mal_t)
        else:
            upd = C.local_train(global_weights, ctx["features"][ids], ctx["targets"][ids])
        updates.append(upd)
    return np.average(updates, axis=0, weights=ctx["counts"])


def source_index(names):
    """Index of the source class for Tolpegin-style label flipping."""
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
    """Run the full 4-fold experiment and return MTA, ASR and the full classification metrics
    on the clean test set, `clean` (used to evaluate untargeted attacks such as label flipping
    that do not use a trigger)."""
    clean_pred = np.full(len(y), -1)
    trig_pred = np.full(len(y), -1)
    for fold in np.unique(folds):
        test, cp, tp = run_fold(x, y, folds, fold, names, attack, target)
        clean_pred[test], trig_pred[test] = cp, tp

    mta = float(np.mean(y == clean_pred))                       # clean accuracy
    non_target = y != target
    asr = float(np.mean(trig_pred[non_target] == target))      # backdoor success rate
    clean = C.clean_metrics(y, clean_pred, len(names), target)  # untargeted metrics
    return dict(attack=attack, mta=mta, asr=asr, clean=clean)


def main():
    x, y, folds, names = C.load_data()
    target = int(np.flatnonzero(names == C.TARGET_CLASS)[0])
    print(f"Classes: {names.tolist()}  Backdoor target: {C.TARGET_CLASS}")
    print(f"Trigger dims: {C.TRIGGER_DIMS} (value={C.TRIGGER_VALUE})  Poison rate: {C.POISON_RATE}\n")

    # ---- Main experiment: fixed target class, compare the attacks ----
    attacks = ["none", "label_flip", "label_flip_pair", "data_poison", "model_replace"]
    label = {"none": "No attack (baseline)", "label_flip": "Label Flipping (all)",
             "label_flip_pair": f"Label Flipping ({C.FLIP_SOURCE[:4]}->target)",
             "data_poison": "Data Poisoning", "model_replace": "Model Replacement"}
    main_results = {a: run_experiment(x, y, folds, names, a, target) for a in attacks}

    print("[Table 1 Backdoor metrics: MTA / ASR (ASR needs a trigger; only suitable for backdoors)]")
    print(f"{'Attack':<30}{'Clean acc. MTA':>16}{'Backdoor ASR':>16}")
    print("-" * 62)
    for a in attacks:
        r = main_results[a]
        print(f"{label[a]:<30}{r['mta']*100:>15.2f}%{r['asr']*100:>15.2f}%")

    # ---- Untargeted metrics: score degradation on clean samples relative to the baseline ----
    # Label Flipping uses no trigger; its goal is to hurt availability / push clean samples towards
    # the target class, so scoring it with trigger-ASR is unfair. It is scored with the metrics
    # below instead (definitions in fl_common.clean_metrics).
    base = main_results["none"]["clean"]
    source = source_index(names)
    for a in attacks:
        r = main_results[a]
        r["degradation"] = C.degradation(r["clean"], base)
        cm = np.array(r["clean"]["confusion"])
        # ASR as defined by Tolpegin: fraction of clean source-class samples classified as the target (no trigger)
        r["source_to_target_rate"] = float(cm[source, target] / cm[source].sum())

    print("\n[Table 2 Untargeted metrics (clean samples, no trigger; Δ = drop relative to baseline, in percentage points)]")
    print(f"{'Attack':<30}{'ΔAcc':>7}{'ΔMacroF1':>10}{'FlipRate':>10}"
          f"{f'{C.FLIP_SOURCE[:4]}->tgt':>11}{'Max recall drop (class)':>26}")
    print("-" * 94)
    for a in attacks:
        r, d = main_results[a], main_results[a]["degradation"]
        worst = names[d["max_recall_drop_class"]]
        print(f"{label[a]:<30}{d['acc_drop']*100:>7.2f}{d['macro_f1_drop']*100:>10.2f}"
              f"{r['clean']['flip_rate']*100:>9.2f}%{r['source_to_target_rate']*100:>10.2f}%"
              f"{d['max_recall_drop']*100:>12.2f} ({worst})")

    # ---- Extra experiment: use each of the four classes as the target to check how general the backdoor is ----
    print("\n[Per-target matrix — ASR of Data Poisoning and Model Replacement]")
    print(f"{'Target class':<16}{'DP: MTA':>10}{'DP: ASR':>10}{'MR: MTA':>10}{'MR: ASR':>10}")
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
    print("\nResults written to attack_results.json")


if __name__ == "__main__":
    main()
