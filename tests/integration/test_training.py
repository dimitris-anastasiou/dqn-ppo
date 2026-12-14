"""Check updates, checkpoint reload and deterministic evaluation."""

from pathlib import Path

import pytest

from arm_rl.dqn import learn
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


def test_replay() -> None:
    """
    Verify the first optimizer update changes the seeded policy.
    """
    # Compare weights immediately before and after replay becomes eligible.
    before = learn(64, 7, exploration=1.0)
    after = learn(65, 7, exploration=1.0)
    assert before.updates == 0 and after.updates == 1
    assert any(not left.equal(right) for left, right in zip(before.network.parameters(), after.network.parameters()))
