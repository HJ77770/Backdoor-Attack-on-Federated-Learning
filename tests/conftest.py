"""
Shared pytest configuration and fixtures.

- Adds the project root to sys.path so tests can `import fl_common` and the other modules directly.
- Provides two data sources:
  1. `synthetic_data`: synthetic data produced by running make_synthetic_data.py in a temporary
     directory (same structure as HW4: 301 rows, 138 dims, 4 classes). It does not depend on the
     real data and never overwrites the repo's data/.
  2. `tiny_data`: a tiny hand-built dataset for checking pure logic such as splitting / standardisation.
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
    """Copy make_synthetic_data.py to a temporary directory, run it there and return the directory containing data/.
    (The script writes to data/ next to *itself*, so it is copied out first to avoid overwriting the real data.)"""
    work = tmp_path_factory.mktemp("synthetic")
    shutil.copy(ROOT / "make_synthetic_data.py", work / "make_synthetic_data.py")
    subprocess.run([sys.executable, str(work / "make_synthetic_data.py")],
                   check=True, cwd=work, capture_output=True)
    return work


@pytest.fixture(scope="session")
def synthetic_data(synthetic_dir):
    """Load the synthetic data with fl_common.load_data and return (x, y, folds, names)."""
    original = C.DATA_DIR
    C.DATA_DIR = synthetic_dir / "data"
    try:
        return C.load_data()
    finally:
        C.DATA_DIR = original           # restore so other tests are not affected


@pytest.fixture
def tiny_data():
    """Tiny dataset: 4 classes × 12 rows each, 138-dim features (same as HW4), 2 folds."""
    rng = np.random.default_rng(0)
    n_per_class, n_classes, dim = 12, 4, 138
    y = np.repeat(np.arange(n_classes), n_per_class)
    x = rng.normal(size=(len(y), dim)) + y[:, None]       # shift each class so the data is separable
    folds = np.tile([1, 2], len(y) // 2)
    names = np.array(["Infostealer", "RAT", "Ransomware", "Trojan_Loader"])
    return x, y, folds, names
