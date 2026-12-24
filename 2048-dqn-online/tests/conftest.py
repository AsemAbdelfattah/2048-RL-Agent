import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

CHECKPOINT = os.path.join(ROOT, "checkpoint", "model.pt")   # version 10
RELAY = os.path.join(ROOT, "checkpoint", "relay")           # what the web app plays with


def random_board(rng: np.random.RandomState, max_log2: int = 11, fill: float = 0.7) -> np.ndarray:
    """A random raw board with tiles up to 2^max_log2."""
    logs = rng.randint(1, max_log2 + 1, size=(4, 4))
    logs[rng.random_sample((4, 4)) > fill] = 0
    return np.where(logs > 0, 1 << logs, 0).astype(np.int64)


@pytest.fixture
def rng():
    return np.random.RandomState(0)
