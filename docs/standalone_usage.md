# Standalone Usage

Use `arm_rl` as an installed Python package. See [Architecture](architecture.md), [Standalone Testing](testing.md) and the [README](../README.md).


---



## Table of Contents

- [Installation](#installation)
- [Python API](#python-api)
- [Checkpoints](#checkpoints)
- [Important Notes](#important-notes)


---



## Installation

Use Python 3.10 or newer, Git and a shell with `venv` support. CI runs on Python 3.12. The Python installer fetches [planar dynamics](https://github.com/dimitris-anastasiou/dynamics-engine-2d-kinematic-chains/tree/30a72e1eb3d9890331eaa8e9885cf1a3ebca17d5) at the revision pinned in `pyproject.toml`. No sibling checkout is required. From the repository root in a fresh Bash shell, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```


---



## Python API

In the same shell, run the example below.

```bash
python - <<'PY'
from arm_rl.training import train, evaluate

policy = train('ppo', steps=128, workers=2, seed=42)
print(evaluate(policy, episodes=2, seed=10000))
PY
```

The example prints mean return, final distance and success fraction. `Reach(discrete=True)` in `arm_rl.environment` exposes the Gymnasium API. Reset with `options={'goal': [1.0, 0.5]}` for a fixed target. Both DQN variants use one worker. The native trainer starts updating after 64 transitions. Use `arm_rl.dqn.learn(steps, seed, exploration=0.1)` for a fixed random-action probability. Use `sb3-dqn` for previous Stable-Baselines3 archives and `dqn` for new PyTorch weights. PPO rounds the step budget to complete rollouts.


---



## Checkpoints

From the same environment, train a short DQN run and reload it for separate evaluation.

```bash
python -m arm_rl --algorithm dqn --steps 256 --episodes 2 --seed 42 --save policy.pt
python - <<'PY'
from pathlib import Path
from arm_rl.training import evaluate, load

print(evaluate(load('dqn', Path('policy.pt')), episodes=2))
PY
```

Use `--algorithm ppo --workers 2` for vectorized PPO. Increase the budget and repeat across training seeds before comparing policies. Only load trusted archives. The old hand-written network checkpoints use different layouts.


---



> ## IMPORTANT NOTES
>
> A successful short run establishes that optimization and checkpoint loading work. It does not establish that the arm reliably reaches targets.
