# Backdoor Attack on Federated Learning (Malware Classification System)

Final project for the course "Malicious Threat Analysis and Secure Artificial Intelligence".
This project implements and evaluates **backdoor attacks** and corresponding **defense
mechanisms** on the federated-learning (FedAvg) malware classification system from HW4.

## Mapping to the assignment goals

| Goal | Approach |
|---|---|
| (1) Mislead the FL malware classifier | Implement three attacks (Label Flipping / Data Poisoning / Model Replacement) and measure MTA and ASR |
| (2) Preserve malware functionality | The trigger is a "functionality-preserving" feature (injecting extra API-pair calls that do not change behaviour); see below |
| (Bonus) Defense mechanisms | Coordinate-wise median aggregation, update norm clipping, FLDetector-style anomaly detection |

## System and threat model

- **Dataset**: 301 samples, 138-dimensional features (128 API-pair hash buckets + 10 network statistics, all log1p-transformed).
  4 malware families: Infostealer / RAT / Ransomware / Trojan_Loader.
- **Model**: 4-class softmax (linear, same as HW4).
- **Federated learning**: 3 clients, FedAvg, 100 rounds, 3 local steps per round, lr 0.1, 4-fold cross-validation.
- **Threat model**: 1 of the 3 clients is malicious and can only control the model update it uploads.
  The goal is to implant a backdoor: clean samples are classified normally (keeping accuracy high for stealth),
  while samples carrying the trigger are always classified as the attacker's chosen target class.

## Evaluation metrics

- **MTA (Main Task Accuracy)**: overall accuracy on clean test samples. The closer to the baseline, the stealthier the attack.
- **ASR (Attack Success Rate)**: the fraction of samples whose true class ≠ target class that are classified as the
  target class after the trigger is stamped on them.

ASR is only suitable for evaluating **backdoor attacks that use a trigger**. Label Flipping uses no trigger and is an
untargeted (availability) attack, so it is additionally scored with untargeted metrics on clean samples; see
"Fair evaluation of Label Flipping" below.

## Attacks (matching the reference papers)

1. **Label Flipping** (untargeted baseline):
   - All labels: the malicious client flips all of its labels to the target class, without a trigger.
   - Source → target (Tolpegin et al. setting): only Infostealer labels are flipped to the target class
     (Infostealer is the class most confused with Trojan_Loader in the baseline).
2. **Data Poisoning** (Tolpegin et al., ESORICS 2020): the malicious client mixes samples that are
   "stamped with the trigger and relabelled as the target class" into its local data, then trains and uploads as usual. Highly stealthy.
3. **Model Replacement / Constrain-and-Scale** (Bagdasaryan et al., AISTATS 2020):
   the malicious client trains a local model that is good at both the main task and the backdoor, then scales its update by
   γ = total samples / malicious samples before uploading, overpowering the FedAvg weighted average and replacing the global model.

> Backdoor-Critical Layers (Zhuang et al., ICLR 2024) selects critical layers of a **multi-layer** network to poison;
> this system has only a single linear layer, so there are no "layers" to choose from and it does not apply. This is discussed in the report.

## Main results (real HW4 data, target class = Trojan_Loader)

| Attack | MTA (clean accuracy) | ASR (backdoor success rate) |
|---|---|---|
| No attack (baseline) | 83.06% | 5.04% |
| Label Flipping (all labels) | 72.43% | 35.71% |
| Label Flipping (source → target) | 81.40% | 7.98% |
| **Data Poisoning** | **83.39%** | **93.28%** |
| **Model Replacement** | **83.39%** | **96.22%** |

Data Poisoning and Model Replacement both push the backdoor success rate to 93–96% while **preserving clean accuracy**
(even slightly above the baseline): clean samples look completely normal, but once the trigger is present they are almost
always misled. This is a classic **stealthy backdoor**. Without an attack the trigger only hits 5% of the time by chance,
so the 93–96% is almost entirely due to the backdoor.
Label Flipping has a low ASR, but it is not a backdoor attack in the first place, so judging it by ASR is unfair; see the next section.

### Fair evaluation of Label Flipping (untargeted metrics)

Following the conventions of Tolpegin et al. (ESORICS 2020) and Shejwalkar & Houmansadr (NDSS 2021),
untargeted attacks should be scored on **clean samples**, **relative to the baseline**:

- **ΔAcc**: accuracy drop (attack impact), the main metric.
- **ΔMacro-F1**: Macro-F1 drop, more sensitive than accuracy to "one class being broken".
- **Flip Rate**: fraction of clean non-target samples classified as the target class (ASR without a trigger).
- **Info→Trojan rate**: fraction of clean source-class samples classified as the target class (Tolpegin's attack success rate).
- **Max recall drop**: the largest per-class recall drop (Tolpegin's source-class recall).

| Attack | ΔAcc (pp) | ΔMacro-F1 (pp) | Flip Rate | Info→Trojan | Max recall drop (pp) |
|---|---|---|---|---|---|
| No attack (baseline) | 0.00 | 0.00 | 4.62% | 10.98% | — |
| **Label Flipping (all labels)** | **10.63** | **9.77** | **27.73%** | **31.71%** | **32.31 (RAT)** |
| Label Flipping (source → target) | 1.66 | 1.67 | 12.18% | 24.39% | 12.20 (Infostealer) |
| Data Poisoning | -0.33 | -0.36 | 5.46% | 10.98% | 1.54 (RAT) |
| Model Replacement | -0.33 | -0.35 | 5.88% | 12.20% | 3.08 (RAT) |

With metrics that match the attack's purpose, all-label Label Flipping is the **most destructive** attack: accuracy drops by
10.6 percentage points, the fraction of clean samples classified as Trojan_Loader rises about 6×, and RAT recall falls from
92% to 60%. Both backdoor attacks are close to zero on these metrics because they aim for stealth. The source → target
variant costs only 1.7 percentage points of accuracy yet raises the Infostealer→Trojan_Loader misclassification rate from
11% to 24%; its damage is concentrated and stealthier.
Conclusion: backdoor attacks are judged by "MTA preserved + ASR", untargeted attacks by "ΔAcc / ΔMacro-F1 / flip rate";
the real weakness of Label Flipping is that its damage is obvious and easily noticed by a server with a validation set, not that it is "ineffective".

### Per-target matrix (ASR)

Using each of the four classes as the backdoor target, the attacks always succeed (ASR 79–96%), showing that the backdoor is
not limited to a particular class. See [`results/attack_results.json`](results/attack_results.json).

## Defense results (bonus)

| Attack \ Defense | No defense (FedAvg) | Coordinate-wise median | Norm clipping |
|---|---|---|---|
| Data Poisoning | MTA 83.4% / ASR 93.3% | MTA 82.1% / **ASR 54.6%** | MTA 82.7% / ASR 92.9% |
| Model Replacement | MTA 83.4% / ASR 96.2% | MTA 81.7% / **ASR 55.5%** | MTA 83.1% / ASR 92.9% |

- **Coordinate-wise median aggregation** is the most effective: replacing the weighted average with the per-coordinate median
  filters out the extreme values of a single malicious client, pushing ASR from 93–96% back down to about 55% with only a small
  drop in clean accuracy.
- **Norm clipping** has limited effect here: the Model Replacement in this project is a "continuous, small-scale scaling" attack,
  so the per-round update norm anomaly is small and clipping has little room to act (a stealthy attack).
- **FLDetector-style detection**: flags anomalies with a robust z-score of each client's update norm and correctly identifies
  the malicious client (#0 has the highest score). See [`results/defense_results.json`](results/defense_results.json).
- **About Krum**: standard Krum / Multi-Krum needs n ≥ 2f+3 clients (≥ 5 clients for 1 malicious one). This system has only 3
  clients, so Krum degenerates and does not apply; median and norm clipping, which still work with few clients, are used instead.

## About goal (2): "preserve malware functionality"

The HW4 dataset consists of **already-extracted numeric feature vectors** (API-pair hash counts + network statistics), not malware
binaries. The trigger in this project is deliberately **functionality-preserving**: it corresponds to "injecting a few extra
API-pair calls that do not affect the malware's behaviour (dead code / no-op calls)", changing only the features and not the
malware's actual behaviour. In theory, under dynamic analysis such as Cuckoo Sandbox, the behaviour report of a triggered sample
is the same as the original, so the malicious functionality is preserved. Actually generating samples and verifying them in a
sandbox must be done in a controlled lab environment (this repo contains no executable malware).

## File structure

```
.
├── fl_common.py            # Shared: data loading, model, trigger, single-fold training pipeline
├── fl_backdoor_attack.py   # Three attacks (incl. two Label Flipping variants) + untargeted metrics + per-target matrix
├── fl_backdoor_defense.py  # Defenses (median / norm clipping) + FLDetector-style detection
├── train_fedavg.py         # Original HW4 FedAvg baseline (for reference)
├── make_synthetic_data.py  # Generates synthetic data with the same structure to validate the pipeline when real data is missing
├── tests/                  # pytest unit tests (see "Unit tests" below)
├── data/                   # HW4 feature data (hybrid_features.csv, fold_assignments.csv)
└── results/                # Experiment outputs (attack_results.json, defense_results.json)
```

## How to run

```bash
python3 fl_backdoor_attack.py     # produces results/attack_results.json
python3 fl_backdoor_defense.py    # produces results/defense_results.json
```

Only Python 3 and NumPy are required. All hyperparameters and random seeds follow HW4, so results are reproducible.

## Unit tests

```bash
pip install pytest
python3 -m pytest          # 86 tests, about 4 seconds
```

| Test file | Coverage |
|---|---|
| `tests/test_fl_common.py` | Data loading, trigger injection, softmax, local training, client splitting and standardisation, poisoned-data construction |
| `tests/test_attack.py` | FedAvg aggregation, γ scaling in Model Replacement, MTA/ASR formulas, behaviour of the three attacks on synthetic data |
| `tests/test_defense.py` | Coordinate-wise median, norm clipping, FLDetector-style detection (robust z-score), defense effectiveness |
| `tests/test_train_fedavg.py` | Evaluation metrics of the original HW4 baseline, and a check that it is numerically identical to the shared module |
| `tests/test_reported_results.py` | Reruns on the real HW4 data and checks the numbers against `results/*.json` and the report (skipped automatically without data) |

Except for the last one, all tests use synthetic data generated by `make_synthetic_data.py` in a temporary directory and never overwrite `data/`.

## References

- E. Bagdasaryan et al., "How To Backdoor Federated Learning," AISTATS 2020.
- V. Tolpegin et al., "Data Poisoning Attacks Against Federated Learning Systems," ESORICS 2020.
- H. Zhuang et al., "Backdoor Federated Learning by Poisoning Backdoor-Critical Layers," ICLR 2024.
- Z. Zhang et al., "FLDetector: Defending Federated Learning Against Model Poisoning Attacks," KDD 2022.
- C. Xie et al., "CRFL: Certifiably Robust Federated Learning Against Backdoor Attacks," ICML 2021.
