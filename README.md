# Backdoor Attack on Federated Learning（惡意程式分類系統）

課程「惡意威脅分析與安全人工智慧」期末專案。本專案在 HW4 的聯邦學習（FedAvg）
惡意程式分類系統上，實作並評估**後門攻擊（Backdoor Attack）**與對應的**防禦機制**。

## 作業目標對照

| 目標 | 處理方式 |
|---|---|
| (1) 誤導 FL 惡意程式分類器 | 實作三種攻擊（Label Flipping / Data Poisoning / Model Replacement），量測 MTA 與 ASR |
| (2) 保留惡意程式功能 | Trigger 設計為「功能保留型」特徵（注入不改變行為的額外 API-pair 呼叫），詳見下方說明 |
| (加分) 防禦機制 | 座標中位數聚合、更新範數裁剪、FLDetector 式異常偵測 |

## 系統與威脅模型

- **資料集**：301 筆、138 維特徵（128 個 API-pair hash bucket + 10 個網路統計，皆經 log1p）。
  4 類惡意程式家族：Infostealer / RAT / Ransomware / Trojan_Loader。
- **模型**：4 類 softmax（線性，與 HW4 相同）。
- **聯邦學習**：3 個 client、FedAvg、100 回合、每回合 3 步、lr 0.1，4-fold 交叉驗證。
- **威脅模型**：3 個 client 中有 1 個為惡意 client，僅能控制自己上傳的模型更新；
  目標是植入後門——乾淨樣本照常分類（維持高準確率以隱匿），
  帶 trigger 的樣本一律被判成攻擊者指定的目標類別。

## 兩個評估指標

- **MTA (Main Task Accuracy)**：乾淨測試樣本的整體準確率。越接近 baseline 代表攻擊越隱匿。
- **ASR (Attack Success Rate)**：真實類別 ≠ 目標類別的樣本，蓋上 trigger 後被判成
  目標類別的比例。

## 攻擊方法（對應參考論文）

1. **Label Flipping**（天真對照組）：惡意 client 直接把自己資料的標籤全翻成目標類別，
   不使用 trigger。
2. **Data Poisoning**（Tolpegin et al., ESORICS 2020）：惡意 client 在本地資料中混入
   「蓋上 trigger 並改標成目標類別」的樣本，再照正常流程訓練、上傳。隱匿性高。
3. **Model Replacement / Constrain-and-Scale**（Bagdasaryan et al., AISTATS 2020）：
   惡意 client 訓練出同時擅長主任務與後門的本地模型，再把更新放大
   γ = 總樣本數 / 惡意樣本數 倍後上傳，以壓過 FedAvg 加權平均、替換全域模型。

> Zhuang et al. (ICLR 2024) 的 Backdoor-Critical Layers 針對**多層**網路挑選關鍵層下毒；
> 本系統僅單一線性層，無「層」可挑，故不適用，報告中另作說明。

## 主要結果（真實 HW4 資料，目標類別 = Trojan_Loader）

| 攻擊方式 | MTA 乾淨準確率 | ASR 後門成功率 |
|---|---|---|
| 無攻擊 baseline | 83.06% | 5.04% |
| Label Flipping | 72.43% | 35.71% |
| **Data Poisoning** | **83.39%** | **93.28%** |
| **Model Replacement** | **83.39%** | **96.22%** |

Data Poisoning 與 Model Replacement 都在**維持乾淨準確率**（甚至略高於 baseline）的同時，
把後門成功率推到 93–96%——乾淨樣本毫無異狀，一旦帶 trigger 幾乎必被誤導，是典型的
**隱匿型後門**。無攻擊時蓋 trigger 僅 5% 偶發命中，故 93–96% 幾乎全歸因於後門。
Label Flipping 則大幅破壞準確率又成效不彰，是「天真攻擊又爛又容易被發現」的反例。

### 四類別目標矩陣（ASR）

四個類別各當一次後門目標，攻擊皆成功（ASR 79–96%），顯示後門並非特定類別才有效。
詳見 [`results/attack_results.json`](results/attack_results.json)。

## 防禦結果（加分）

| 攻擊 \ 防禦 | 無防禦 (FedAvg) | 座標中位數 | 範數裁剪 |
|---|---|---|---|
| Data Poisoning | MTA 83.4% / ASR 93.3% | MTA 82.1% / **ASR 54.6%** | MTA 82.7% / ASR 92.9% |
| Model Replacement | MTA 83.4% / ASR 96.2% | MTA 81.7% / **ASR 55.5%** | MTA 83.1% / ASR 92.9% |

- **座標中位數聚合**最有效：以逐維中位數取代加權平均，單一惡意 client 的極端值被濾掉，
  ASR 從 93–96% 壓回約 55%，而乾淨準確率僅小幅下降。
- **範數裁剪**在此效果有限：本專案的 Model Replacement 為「連續小幅放大」型，每回合更新
  範數異常幅度不大，故裁剪餘裕有限（屬隱匿型攻擊）。
- **FLDetector 式偵測**：以各 client 更新範數的 robust z-score 標記異常，正確指認出惡意
  client（#0 分數最高）。詳見 [`results/defense_results.json`](results/defense_results.json)。
- **關於 Krum**：標準 Krum / Multi-Krum 需 client 數 n ≥ 2f+3（1 個惡意需 ≥ 5 個 client），
  本系統僅 3 個 client 故退化不適用，因此改用對小 client 數仍有效的中位數與範數裁剪。

## 關於目標 (2)「保留惡意程式功能」

HW4 資料集是**已擷取的數值特徵向量**（API-pair hash 計數 + 網路統計），並非惡意程式
二進位檔。本專案的 trigger 刻意設計為**功能保留型**：對應「在惡意程式中注入少量不影響
其行為的額外 API-pair 呼叫（dead code / no-op 呼叫）」，只改變特徵、不改變惡意程式實際
行為。因此理論上在 Cuckoo Sandbox 等動態分析下，帶 trigger 樣本的行為報告與原樣本一致，
惡意功能得以保留。實際產生樣本並於沙箱驗證，需於受控實驗室環境進行（本 repo 不含任何
可執行惡意程式）。

## 檔案結構

```
.
├── fl_common.py            # 共用：資料載入、模型、trigger、單 fold 訓練流程
├── fl_backdoor_attack.py   # 三種後門攻擊 + 四類別目標矩陣
├── fl_backdoor_defense.py  # 防禦（中位數 / 範數裁剪）+ FLDetector 式偵測
├── train_fedavg.py         # HW4 原始 FedAvg baseline（參考用）
├── make_synthetic_data.py  # 缺真實資料時，產生同結構合成資料驗證 pipeline 用
├── tests/                  # pytest 單元測試（見下方「單元測試」）
├── data/                   # HW4 特徵資料（hybrid_features.csv, fold_assignments.csv）
└── results/                # 實驗輸出（attack_results.json, defense_results.json）
```

## 執行方式

```bash
python3 fl_backdoor_attack.py     # 產生 results/attack_results.json
python3 fl_backdoor_defense.py    # 產生 results/defense_results.json
```

僅需 Python 3 與 NumPy。所有超參數與隨機種子沿用 HW4，結果可重現。

## 單元測試

```bash
pip install pytest
python3 -m pytest          # 78 個測試，約 4 秒
```

| 測試檔 | 涵蓋內容 |
|---|---|
| `tests/test_fl_common.py` | 資料載入、trigger 注入、softmax、本地訓練、client 切分與標準化、中毒資料建構 |
| `tests/test_attack.py` | FedAvg 聚合、Model Replacement 的 γ 放大、MTA/ASR 公式、三種攻擊在合成資料上的行為 |
| `tests/test_defense.py` | 座標中位數、範數裁剪、FLDetector 式偵測（robust z-score）、防禦效果 |
| `tests/test_train_fedavg.py` | HW4 原始 baseline 的評估指標，並確認與共用模組數值完全一致 |
| `tests/test_reported_results.py` | 在真實 HW4 資料上重跑，確認與 `results/*.json` 及報告數字一致（無資料時自動 skip） |

除最後一項外，測試都使用 `make_synthetic_data.py` 在暫存目錄產生的合成資料，不會覆寫 `data/`。

## 參考文獻

- E. Bagdasaryan et al., "How To Backdoor Federated Learning," AISTATS 2020.
- V. Tolpegin et al., "Data Poisoning Attacks Against Federated Learning Systems," ESORICS 2020.
- H. Zhuang et al., "Backdoor Federated Learning by Poisoning Backdoor-Critical Layers," ICLR 2024.
- Z. Zhang et al., "FLDetector: Defending Federated Learning Against Model Poisoning Attacks," KDD 2022.
- C. Xie et al., "CRFL: Certifiably Robust Federated Learning Against Backdoor Attacks," ICML 2021.
