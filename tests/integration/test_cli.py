"""Check command arguments and archive creation."""

import runpy
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.integration


def test_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Check the training command writes the requested archive.

    Args:
        tmp_path: Temporary output directory.
        monkeypatch: Restore process arguments after the test.
    """
    # Keep the smoke run long enough for a DQN update.
    path = tmp_path / 'run.pt'
    monkeypatch.setattr(sys, 'argv', ['arm_rl', '--steps', '220', '--episodes', '1', '--save', str(path)])
    runpy.run_module('arm_rl', run_name='__main__')
    assert path.is_file()
