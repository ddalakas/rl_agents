# RL Agents for CartPole

This repository contains scripts for training and testing a variety of reinforcement learning (RL) agents on the OpenAI Gym **CartPole** environment.  

---

## Files

| Script | Description |
|---------|--------------|
| `dqn.py` | Deep Q-Network implementation, including **Double DQN** and **Dueling DQN** variants. |
| `reinforce.py` | Basic **REINFORCE** policy gradient algorithm. |
| `reinforce_baseline.py` | **REINFORCE with baseline** for variance reduction. |
| `ac.py` | **Actor-Critic (AC)** algorithm using a standard one-step update with a single environment. |
| `a2c.py` | **Advantage Actor-Critic (A2C)** with multiple parallel environments. |
| `ppo.py` | **Proximal Policy Optimization (PPO)** with mini-batching and parallel environments. |

---

## Requirements

Install dependencies with:

```bash
pip install torch gymnasium numpy pygame
```

## Usage

Run any script to train the corresponding agent. For example, to train the DQN agent:

```bash
python dqn.py
```
You can adjust hyperparameters and training settings directly within each script.\
After training, the best learned policy is automatically evaluated over a few test episodes.

## Note
For the DQN implementation, two flags can be set or cleared in the dqn.py script to enable Double DQN and/or Dueling DQN.
