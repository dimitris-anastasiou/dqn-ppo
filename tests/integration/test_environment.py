"""Check Gymnasium interfaces, torque mapping and episode endings."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from arm_rl.environment import Reach, TORQUES


pytestmark = pytest.mark.integration


def test_interfaces() -> None:
    """
    Compare discrete and continuous torque transitions from identical starts.
    """
    # Run Gymnasium checks independently for both action spaces.
    discrete = Reach(True)
    continuous = Reach(False)

    # Validate reset and step outputs for each action encoding.
    for environment in (discrete, continuous):
        check_env(environment, skip_render_check=True)

    # Confirm the two encodings represent the same physical command.
    np.testing.assert_array_equal(discrete.reset(seed=8)[0], continuous.reset(seed=8)[0])
    np.testing.assert_allclose(discrete.step(3)[0], continuous.step(TORQUES[3])[0])


def test_endings() -> None:
    """
    Separate reaching success from episode truncation and reject invalid input.
    """
    # Check a stationary goal and a distant one under the same time budget.
    environment = Reach(True, horizon=1)
    environment.reset(options={'goal': [2, 0]})
    assert environment.step(2)[2:4] == (True, False)
    environment.reset(options={'goal': [0, 1]})
    assert environment.step(2)[2:4] == (False, True)

    # Reject invalid budgets, coordinates and action indices.
    with pytest.raises(ValueError):
        Reach(True, horizon=0)
    with pytest.raises(ValueError):
        environment.step(5)
    with pytest.raises(ValueError):
        environment.reset(options={'goal': [3, 0]})
