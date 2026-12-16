"""Gemeinsame Fixtures: die Mini-Instanz, an der von Hand gerechnet wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """Zwei Stationen, Station 0 gewinnt jedes Duell gegen Station 1 (Vorteil 1/2)."""
    return np.array([[0.5, 1.0], [0.0, 0.5]])
