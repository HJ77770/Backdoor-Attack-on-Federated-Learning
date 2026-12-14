"""
Defense experiments against backdoor attacks (bonus part of the assignment).

On the same HW4 FedAvg system, compare how well different aggregation rules / detection
mechanisms resist backdoor attacks. The defenses focus on the strongest attack, Model
Replacement (scaled updates), and on Data Poisoning.

Implemented defenses
  1. Coordinate-wise Median (median aggregation)
     Replace the weighted average with the per-coordinate median of the client updates. The
     extreme values of a single malicious client are filtered out by the median, which is
     especially effective against Model Replacement.
  2. Norm-Clipping (update norm clipping, also recommended by Sun et al. / Bagdasaryan)
     Clip the norm of each client's update offset (upd - global) to the median norm across all
     clients, directly suppressing the "scaled norm" that Model Replacement relies on.
  3. FLDetector-style anomaly detection (in the spirit of Zhang et al. KDD 2022, simplified)
     Record each client's update-offset norm in every round and average it over rounds; use a
     median + MAD rule to flag clients with significantly larger norms as suspicious (they can
     then be removed before aggregation).
     Note: standard Krum / Multi-Krum needs n ≥ 2f+3 clients. This system has only 3 clients,
         and assuming 1 malicious client (f=1) requires n ≥ 5, so Krum degenerates and does not
         apply here; median and norm clipping are used instead.

Metrics: MTA (clean accuracy), ASR (backdoor success rate), and whether detection correctly identifies the malicious client.

Run: python3 fl_backdoor_defense.py
"""
import json

import numpy as np

import fl_common as C


def aggregate(updates, counts, global_weights, defense):
    """Aggregate client updates according to the defense type. updates: list of weight matrices."""
    stack = np.stack(updates)                       # shape (n_clients, d, k)
    if defense == "median":
        return np.median(stack, axis=0)            # per-coordinate median
    if defense == "normclip":
        deltas = stack - global_weights            # update offset of each client
        norms = np.linalg.norm(deltas.reshape(len(updates), -1), axis=1)
        thresh = np.median(norms)                   # the median norm is the upper bound
        clipped = []
        for d, n in zip(deltas, norms):
            d = d * min(1.0, thresh / (n + 1e-12))  # scale back if above the threshold
            clipped.append(global_weights + d)
        return np.average(clipped, axis=0, weights=counts)
    # Default: plain FedAvg weighted average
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
        # Record each client's update-offset norm (for FLDetector-style detection)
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
    mean_norms = [float(np.mean(v)) for v in norm_log]      # mean update norm of each client
    return dict(mta=mta, asr=asr, mean_norms=mean_norms)


def detect_malicious(mean_norms):
    """FLDetector-style detection: use median + MAD to find clients whose update norm is abnormally large."""
    arr = np.array(mean_norms)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med)) + 1e-12
    scores = (arr - med) / mad                              # robust z-score (resistant to outliers)
    # Threshold 2.0: a client whose update-norm robust z-score exceeds it is considered suspicious.
    # Note: continuous Model Replacement only scales a small offset each round, so the norm anomaly
    #     is not large and the detection margin is limited (it is a stealthy attack); the malicious
    #     client still has the highest score.
    flagged = [i for i, s in enumerate(scores) if s > 2.0]
    return flagged, scores.tolist()


def main():
    x, y, folds, names = C.load_data()
    target = int(np.flatnonzero(names == C.TARGET_CLASS)[0])
    print(f"Backdoor target: {C.TARGET_CLASS}  Malicious client = #{C.MALICIOUS_ID}\n")

    defenses = ["none", "median", "normclip"]
    dlabel = {"none": "No defense (FedAvg)", "median": "Coord. median", "normclip": "Norm clipping"}
    attacks = ["data_poison", "model_replace"]
    alabel = {"data_poison": "Data Poisoning", "model_replace": "Model Replacement"}

    results = {}
    print(f"{'Attack \\ Defense':<20}" + "".join(f"{dlabel[d]:>22}" for d in defenses))
    print("-" * 86)
    for a in attacks:
        row = f"{alabel[a]:<18}"
        results[a] = {}
        for d in defenses:
            r = run_experiment(x, y, folds, names, a, target, d)
            results[a][d] = r
            row += f"  MTA{r['mta']*100:5.1f}% ASR{r['asr']*100:5.1f}%"
        print(row)

    # ---- FLDetector-style detection (update norms under Model Replacement with plain aggregation) ----
    print("\n[FLDetector-style detection — mean update norm and anomaly score per client]")
    mr_norms = results["model_replace"]["none"]["mean_norms"]
    flagged, scores = detect_malicious(mr_norms)
    for cid in range(C.N_CLIENTS):
        tag = "  <== malicious (attacker)" if cid == C.MALICIOUS_ID else ""
        flag = "  [flagged as suspicious]" if cid in flagged else ""
        print(f"  client #{cid}: mean norm={mr_norms[cid]:8.3f}  anomaly score={scores[cid]:7.2f}{flag}{tag}")
    hit = (flagged == [C.MALICIOUS_ID])
    print(f"Detection result: {'malicious client correctly identified' if hit else 'threshold needs tuning'} (flagged={flagged})")

    out = dict(target=C.TARGET_CLASS, defenses=defenses, attacks=attacks,
               results=results, detection=dict(flagged=flagged, scores=scores,
                                               mean_norms=mr_norms, correct=hit))
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "defense_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nResults written to defense_results.json")


if __name__ == "__main__":
    main()
