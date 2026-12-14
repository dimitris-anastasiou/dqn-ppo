# Architecture

DQN and PPO for Planar Arm Reaching is implemented in `src/arm_rl`. See [Standalone Usage](standalone_usage.md) and [Standalone Testing](testing.md).


---



## Table of Contents

- [Reaching environment](#reaching-environment)
- [Policies](#policies)
- [Evaluation](#evaluation)
- [Important Notes](#important-notes)


---



## Reaching environment

`environment.Reach` advances two one-metre, 0.1 kg rods every 0.01 s with zero gravity and 0.1 N m s/rad damping. The observation contains two angle cosines, two sines, two joint rates and the goal x and y. Sampled goals are obtained from reachable arm configurations. The original external task definition was unavailable, so these task and reward conventions are explicit replacements.


---



## Policies

DQN retains the five original torque pairs `(-1,-1)`, `(-1,1)`, `(0,0)`, `(1,-1)` and `(1,1)` in N m. The native PyTorch network maps eight observations through two 64-unit ReLU layers to five Q values. It retains greedy action selection, replay capacity 10000, batches of 64, squared Bellman error, discount 0.99 and Adam at 0.001. The target copies weights after episode zero and every ten episodes thereafter. Time limits allow bootstrapping. Training now accepts a step budget in place of a fixed episode count. `sb3-dqn` selects the separate Stable-Baselines3 baseline. PPO uses two continuous torques between −1 and 1 N m. It collects synchronous vector rollouts with 64 steps per environment. The action spaces differ, so performance differences cannot be attributed solely to the optimizer.


---



## Evaluation

For distance $d$ in metres, endpoint speed $v$ in m/s and torque vector $u$, reward is $-d-0.02v-0.001‖u‖^2$ plus five on success. Success requires $d≤0.05$ and $v≤0.1$ simultaneously. Success terminates the task. Otherwise the episode truncates after 200 steps. Compare mean return, final distance and success fraction over the same independent goal seeds.


---



> ## IMPORTANT NOTES
>
> A successful short run establishes that optimization and checkpoint loading work. It does not establish that the arm reliably reaches targets.
