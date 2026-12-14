"""Check updates, checkpoint reload and deterministic evaluation."""

from pathlib import Path

import pytest

from arm_rl.training import evaluate, load, train


pytestmark = pytest.mark.integration


@pytest.mark.parametrize('algorithm,workers', [('dqn', 1), ('sb3-dqn', 1), ('ppo', 2)])
def test_checkpoint(tmp_path: Path, algorithm: str, workers: int) -> None:
    """
    Exercise optimization, serialization and deterministic evaluation.

    Args:
        tmp_path: Isolated local checkpoint directory.
        algorithm: Policy type.
        workers: Vector environment count.
    """
    # Run enough steps for at least one optimizer update.
    policy = train(algorithm, 128, workers=workers)
    assert (policy.updates if algorithm == 'dqn' else policy._n_updates) > 0
    path = tmp_path / 'policy.zip'
    policy.save(path)

    # Check identical policy behavior after restoring the archive.
    restored = load(algorithm, path)
    assert evaluate(restored, 1) == evaluate(policy, 1)
    with pytest.raises(ValueError):
        evaluate(restored, 0)
