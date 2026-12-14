"""Check rejection of invalid training settings."""

from pathlib import Path

import numpy as np
import pytest

from arm_rl.dqn import Policy, learn
from arm_rl.training import load, train


pytestmark = pytest.mark.unit


def test_arguments() -> None:
    """
    Reject invalid model selections before training or file access.
    """
    # Reject unsupported commands without side effects.
    with pytest.raises(ValueError):
        train('dqn', 128, workers=2)
    with pytest.raises(ValueError):
        load('unknown', Path('missing'))


def test_exploration() -> None:
    """
    Keep exploration in training and reject invalid probabilities.
    """
    # Reject an invalid schedule before allocating a replay buffer.
    with pytest.raises(ValueError):
        learn(1, 42, exploration=1.1)

    # Require deterministic actions at evaluation time.
    with pytest.raises(ValueError):
        Policy().predict(np.zeros(8), deterministic=False)
