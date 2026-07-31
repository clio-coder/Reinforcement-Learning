# CS229 Study — Reinforcement Learning

Study notes and NumPy implementations for the reinforcement learning and
control portion of Stanford's CS229 (Machine Learning).

## Contents

### Notes

| File | Topic |
|------|-------|
| [notes/01-markov-decision-processes.md](notes/01-markov-decision-processes.md) | MDP formalism, returns, policies, value functions, Bellman equations |
| [notes/02-value-iteration-and-policy-iteration.md](notes/02-value-iteration-and-policy-iteration.md) | Exact planning in finite MDPs, convergence, model learning |
| [notes/03-model-free-learning.md](notes/03-model-free-learning.md) | Monte Carlo estimates, TD(0), Q-learning, exploration |
| [notes/04-continuous-state-mdps.md](notes/04-continuous-state-mdps.md) | Discretization, simulators, fitted value iteration |
| [notes/05-lqr-ddp-lqg.md](notes/05-lqr-ddp-lqg.md) | Linear quadratic regulation, DDP, LQG and the Kalman filter |
| [notes/06-policy-gradient-reinforce.md](notes/06-policy-gradient-reinforce.md) | Policy search, the log-derivative trick, REINFORCE with baselines |

### Code

All implementations use only NumPy and are self-verifying: each module has a
`__main__` block that runs a small experiment and asserts sanity checks.

| File | What it implements |
|------|--------------------|
| [src/gridworld.py](src/gridworld.py) | A small deterministic/stochastic gridworld MDP used by the planners |
| [src/value_iteration.py](src/value_iteration.py) | Value iteration with convergence tracking |
| [src/policy_iteration.py](src/policy_iteration.py) | Policy iteration with exact linear-system policy evaluation |
| [src/q_learning.py](src/q_learning.py) | Tabular Q-learning with epsilon-greedy exploration |
| [src/lqr.py](src/lqr.py) | Finite-horizon LQR via backward Riccati recursion |
| [src/reinforce.py](src/reinforce.py) | REINFORCE with a softmax policy and a baseline on a small MDP |

## Running

```bash
pip install -r requirements.txt
python -m src.value_iteration
python -m src.policy_iteration
python -m src.q_learning
python -m src.lqr
python -m src.reinforce
```

## Primary sources

- CS229 lecture notes on reinforcement learning and control (Andrew Ng)
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) for
  the model-free material that CS229 touches only briefly
