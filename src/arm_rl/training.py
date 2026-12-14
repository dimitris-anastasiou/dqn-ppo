"""Seeded policy training and independent evaluation episodes."""

from pathlib import Path

import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env

from .dqn import Policy, learn
from .environment import Reach


# ----------------------------------------------------------------------------------------------
# Policy training
# ----------------------------------------------------------------------------------------------

def train(algorithm: str, steps: int, seed: int = 42, workers: int = 1) -> Policy | DQN | PPO:
    """
    Fit a CPU policy without creating environments at import time.

    Args:
        algorithm: Native dqn, sb3-dqn or ppo.
        steps: Requested environment steps, rounded up to full PPO rollouts.
        seed: Independent training seed.
        workers: Number of synchronous vector environments for PPO.

    Returns:
        Trained policy with the original five-action DQN or continuous PPO interface.
    """
    # Match the policy class to its action space.
    if algorithm not in ('dqn', 'sb3-dqn', 'ppo') or steps < 1 or workers < 1 or (algorithm != 'ppo' and workers != 1):
        raise ValueError('Invalid algorithm, budget or worker count')
    if algorithm == 'dqn':
        return learn(steps, seed)

    # Keep both library baselines available for comparison.
    if algorithm == 'sb3-dqn':
        model = DQN(
            'MlpPolicy', Reach(True), device='cpu', seed=seed, learning_rate=0.001,
            buffer_size=10000, learning_starts=32, batch_size=32, target_update_interval=100,
            exploration_fraction=0.3, exploration_final_eps=0.05,
        )
    else:
        environments = make_vec_env(Reach, n_envs=workers, seed=seed, env_kwargs={'discrete': False})
        model = PPO('MlpPolicy', environments, device='cpu', seed=seed, n_steps=64, batch_size=64)

    # Delegate replay, target-network synchronization and clipped updates to SB3.
    model.learn(total_timesteps=steps)
    return model


def load(algorithm: str, path: Path) -> Policy | DQN | PPO:
    """
    Restore a trusted policy checkpoint for inference.

    Args:
        algorithm: Algorithm used for training.
        path: Local PyTorch weights or Stable-Baselines3 archive.

    Returns:
        CPU policy without a training environment.
    """
    # Reject unknown formats before deserialization.
    if algorithm not in ('dqn', 'sb3-dqn', 'ppo'):
        raise ValueError('Unknown algorithm')
    if algorithm == 'dqn':
        return Policy.load(path)
    return (DQN if algorithm == 'sb3-dqn' else PPO).load(path, device='cpu')


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------

def evaluate(model: Policy | DQN | PPO, episodes: int = 10, seed: int = 10000) -> dict[str, float]:
    """
    Measure deterministic performance over a shared sequence of goals.

    Args:
        model: Trained or restored policy.
        episodes: Number of evaluation episodes.
        seed: First goal seed, independent of training.

    Returns:
        Mean return, endpoint distance in metres and success fraction.
    """
    # Use a fresh environment so evaluation does not change training state.
    if episodes < 1:
        raise ValueError('Expected positive episode count')
    environment = Reach(not isinstance(model, PPO))
    results = []

    # Stop each rollout on either task success or time-limit truncation.
    for index in range(episodes):
        observation, _ = environment.reset(seed=seed + index)
        total = 0.0

        # Advance one deterministic episode without exploration noise.
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, done, truncated, info = environment.step(action)
            total += reward
            if done or truncated:
                results.append((total, info['distance'], info['is_success']))
                break

    # Average each metric over the same goal set.
    return dict(zip(('return', 'distance', 'success'), np.mean(results, axis=0).tolist()))
