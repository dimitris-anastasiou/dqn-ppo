"""Gymnasium reaching task for a horizontal two-link arm."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from planar_dynamics.chain import Chain


# ----------------------------------------------------------------------------------------------
# Joint torque interfaces
# ----------------------------------------------------------------------------------------------

TORQUES = np.array([[-1, -1], [-1, 1], [0, 0], [1, -1], [1, 1]], dtype=np.float32)


class Reach(gym.Env):
    """Expose identical arm dynamics and goals for discrete and continuous control."""


    def __init__(self, discrete: bool, horizon: int = 200) -> None:
        """
        Configure a fixed-base reaching episode.

        Args:
            discrete: Select the original five torque pairs instead of a continuous box.
            horizon: Maximum number of integration steps per trial.
        """
        # Define one common physical task and two action encodings.
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError('Expected a positive episode length')
        self.horizon = horizon
        self.arm = Chain([1, 1], [0.1, 0.1], friction=0.1, gravity=0)
        self.discrete = discrete

        # Keep the torque encoding separate from the shared observation layout.
        self.action_space = spaces.Discrete(len(TORQUES)) if discrete else spaces.Box(-1., 1., (2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)


    def _observe(self) -> np.ndarray:
        """
        Encode the joint state without an angular discontinuity.

        Returns:
            Two cosines, two sines, two rates and the planar goal.
        """
        # Use periodic coordinates for both revolute joints.
        angles = self.state[:2]
        return np.concatenate((np.cos(angles), np.sin(angles), self.state[2:], self.goal)).astype(np.float32)


    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """
        Start at rest and sample a reachable goal.

        Args:
            seed: Gymnasium random stream seed.
            options: Optional fixed two-coordinate goal in metres.

        Returns:
            Initial observation and empty diagnostics.
        """
        # Sample by forward kinematics so the target lies inside the workspace.
        super().reset(seed=seed)
        sample = np.r_[self.np_random.uniform(-np.pi, np.pi, 2), 0., 0.]
        self.goal = np.array((options or {}).get('goal', self.arm.tip(sample)[0]), dtype=float)
        if self.goal.shape != (2,) or not np.isfinite(self.goal).all() or np.linalg.norm(self.goal) > 2:
            raise ValueError('Expected a finite reachable planar goal')

        # Reset the clock independently of previous terminations.
        self.state = np.zeros(4)
        self.steps = 0
        return self._observe(), {}


    def step(self, action: int | np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Apply a torque pair for ten milliseconds.

        Args:
            action: Discrete table index or two bounded continuous torques in N m.

        Returns:
            Observation, reward, termination, truncation and endpoint diagnostics.
        """
        # Reject invalid commands before changing the physical state.
        if not self.action_space.contains(action):
            raise ValueError('Action outside torque space')

        # Map a discrete index or use the bounded continuous command directly.
        torque = TORQUES[action] if self.discrete else action
        self.state = self.arm.step(self.state, torque, 0.01)
        self.steps += 1

        # Require a slow endpoint near the target and distinguish the time limit.
        position, velocity = self.arm.tip(self.state)
        distance = float(np.linalg.norm(position - self.goal))
        speed = float(np.linalg.norm(velocity))
        success = distance <= 0.05 and speed <= 0.1

        # Penalize distance, speed and effort while rewarding settled reaches.
        reward = -distance - 0.02 * speed - 0.001 * float(torque @ torque) + 5 * success
        info = {'distance': distance, 'speed': speed, 'is_success': success}
        return self._observe(), reward, success, self.steps >= self.horizon and not success, info
