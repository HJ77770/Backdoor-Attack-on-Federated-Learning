"""
pytest 共用設定與 fixture。

- 把專案根目錄加入 sys.path，讓測試可以直接 `import fl_common` 等模組。
- 提供兩種資料來源：
  1. `synthetic_data`：在暫存目錄執行 make_synthetic_data.py 產生的合成資料
     （與 HW4 同結構：301 筆、138 維、4 類），不依賴真實資料，也不會覆寫 repo 的 data/。
  2. `tiny_data`：手工建立的極小資料集，用於驗證切分 / 標準化等純邏輯。
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fl_common as C  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    """在暫存目錄複製並執行 make_synthetic_data.py，回傳含 data/ 的目錄。
    （腳本會把資料寫到「自己所在目錄」的 data/，所以要先複製出去，避免覆寫真實資料。）"""
    work = tmp_path_factory.mktemp("synthetic")
    shutil.copy(ROOT / "make_synthetic_data.py", work / "make_synthetic_data.py")
    subprocess.run([sys.executable, str(work / "make_synthetic_data.py")],
                   check=True, cwd=work, capture_output=True)
    return work


@pytest.fixture(scope="session")
def synthetic_data(synthetic_dir):
    """以 fl_common.load_data 讀入合成資料，回傳 (x, y, folds, names)。"""
    original = C.DATA_DIR
    C.DATA_DIR = synthetic_dir / "data"
    try:
        return C.load_data()
    finally:
        C.DATA_DIR = original           # 還原，避免影響其他測試


@pytest.fixture
def tiny_data():
    """極小資料集：4 類 × 每類 12 筆、138 維特徵（與 HW4 同維度）、2 個 fold。"""
    rng = np.random.default_rng(0)
    n_per_class, n_classes, dim = 12, 4, 138
    y = np.repeat(np.arange(n_classes), n_per_class)
    x = rng.normal(size=(len(y), dim)) + y[:, None]       # 每類平移，讓資料有可分性
    folds = np.tile([1, 2], len(y) // 2)
    names = np.array(["Infostealer", "RAT", "Ransomware", "Trojan_Loader"])
    return x, y, folds, names
