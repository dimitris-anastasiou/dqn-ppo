"""Train the five-action reaching policy with replay and a frozen target network."""

from collections import deque
from copy import deepcopy
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import nn

from .environment import Reach


class Policy:
    """Greedy inference and weight storage for the original two-hidden-layer network."""


    def __init__(self, seed: int = 42) -> None:
        """
        Initialize the eight-input Q function on CPU.

        Args:
            seed: Local weight initialization seed.
        """
        # Restore the caller's random state after creating the network.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.network = nn.Sequential(
                nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 5),
            )
        self.updates = 0


    @torch.inference_mode()
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> tuple[int, None]:
        """
        Choose the highest-valued action for one observation.

        Args:
            observation: Eight features in Reach order.
            deterministic: Require greedy evaluation. Exploration belongs to training.

        Returns:
            Action index and an empty recurrent state.
        """
        # Evaluate the five torque pairs without retaining gradients.
        if not deterministic:
            raise ValueError('Only greedy inference is supported')
        values = self.network(torch.as_tensor(observation, dtype=torch.float32))
        return int(values.argmax()), None


    def save(self, path: Path) -> None:
        """
        Store inference weights without replay data.

        Args:
            path: Destination PyTorch file.
        """
        # Store only tensors for restricted loading.
        torch.save(self.network.state_dict(), path)


    @classmethod
    def load(cls, path: Path) -> 'Policy':
        """
        Restore an inference policy on CPU.

        Args:
            path: Weight file produced by save.

        Returns:
            Greedy policy with restored parameters.
        """
        # Require an exact match with the reaching architecture.
        policy = cls()
        policy.network.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        return policy


# ----------------------------------------------------------------------------------------------
# Replay and optimization
# ----------------------------------------------------------------------------------------------

def learn(steps: int, seed: int, exploration: float = 0.0) -> Policy:
    """
    Train a discrete policy for a fixed number of environment transitions.

    Args:
        steps: Positive interaction budget.
        seed: Initialization, replay and environment seed.
        exploration: Random action probability, zero for the original greedy policy.

    Returns:
        Online policy after the final minibatch.
    """
    # Initialize an independent target network and a bounded replay history.
    if steps < 1 or not 0 <= exploration <= 1:
        raise ValueError('Invalid step count or exploration probability')
    policy = Policy(seed)
    target = deepcopy(policy.network).requires_grad_(False)
    optimizer = torch.optim.Adam(policy.network.parameters(), lr=0.001)
    replay = deque(maxlen=10000)
    random = Random(seed)

    # Seed the first reset and let the environment advance its own goal stream.
    environment = Reach(True)
    state, _ = environment.reset(seed=seed)
    episodes = 0

    # Record the final observation before resetting a completed episode.
    for _ in range(steps):
        action = random.randrange(5) if random.random() < exploration else policy.predict(state)[0]
        following, reward, terminated, truncated, _ = environment.step(action)
        replay.append((state, action, reward, following, terminated))
        state = following

        # Bootstrap timeouts, but stop discounting at genuine terminal states.
        if len(replay) > 64:
            states, actions, rewards, successors, terminals = zip(*random.sample(replay, 64))
            values = policy.network(torch.tensor(np.stack(states), dtype=torch.float32))
            selected = values.gather(1, torch.tensor(actions)[:, None]).squeeze(1)
            future = target(torch.tensor(np.stack(successors), dtype=torch.float32)).amax(dim=1)
            expected = torch.tensor(rewards, dtype=torch.float32) + 0.99 * future * ~torch.tensor(terminals)

            # Regress the sampled action values against the fixed target.
            optimizer.zero_grad()
            nn.functional.mse_loss(selected, expected).backward()
            optimizer.step()
            policy.updates += 1

        # Synchronize after episode zero and every ten episodes thereafter.
        if terminated or truncated:
            if episodes % 10 == 0:
                target.load_state_dict(policy.network.state_dict())
            episodes += 1
            state, _ = environment.reset()
    return policy
