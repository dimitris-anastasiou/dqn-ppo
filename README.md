# DQN and PPO for Planar Arm Reaching

`arm_rl` trains reaching policies for a horizontal two-link arm. The original scripts learned control policies. Forward dynamics now come from the separately tested planar chain package.

- **DQN** maps five discrete choices to paired joint torques.
- **PPO** uses continuous actions with configurable parallel rollout environments.
- **Evaluation** compares deterministic policies on common seeded targets.

Training uses PyTorch, Stable-Baselines3 and Gymnasium. No external renderer, ROS installation or robot hardware is required.

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Model assumptions, equations and algorithm |
| [Standalone Usage](docs/standalone_usage.md) | Installation, API and input conventions |
| [Standalone Testing](docs/testing.md) | Software tests and coverage |


---



## Table of Contents

- [Installation & Setup](#installation--setup)
  - [Dependencies](#dependencies)
  - [Installation](#installation)
- [Usage](#usage)
- [Important Notes](#important-notes)


---



## Installation & Setup


### Dependencies

Use Python 3.10 or newer, Git and a shell with `venv` support. CI runs on Python 3.12. The Python installer fetches [planar dynamics](https://github.com/dimitris-anastasiou/dynamics-engine-2d-kinematic-chains/tree/30a72e1eb3d9890331eaa8e9885cf1a3ebca17d5) at the revision pinned in `pyproject.toml`. No sibling checkout is required.


### Installation

In Bash on Linux, clone the repository and install it into a fresh environment.

```bash
git clone https://github.com/dimitris-anastasiou/dqn-ppo.git
cd dqn-ppo
# To review an open dev branch, uncomment the next line before building.
# git switch --track origin/dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```


---



## Usage

From the repository root with the environment active, run the CPU example.

```bash
python -m arm_rl
```

See [Standalone Usage](docs/standalone_usage.md) to use the package in your own software and [Architecture](docs/architecture.md) for the assumptions behind the output. [MIT license](LICENSE).


---



> ## IMPORTANT NOTES
>
> A successful short run establishes that optimization and checkpoint loading work. It does not establish that the arm reliably reaches targets.
