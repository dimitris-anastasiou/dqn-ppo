"""Train and evaluate a reaching policy from a terminal."""

import argparse
from pathlib import Path

from .training import evaluate, train


if __name__ == '__main__':
    # Keep the default run short enough for a CPU installation check.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=['dqn', 'sb3-dqn', 'ppo'], default='dqn')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()

    # Evaluate on fixed goals separate from the training stream.
    policy = train(args.algorithm, args.steps, args.seed, args.workers)
    if args.save:
        policy.save(args.save)
    print(evaluate(policy, args.episodes))
