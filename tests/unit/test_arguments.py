"""Check rejection of invalid training settings."""

from pathlib import Path

import pytest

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
