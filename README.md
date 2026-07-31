# CS229 Study — Reinforcement Learning

Study notes and runnable code for the reinforcement learning unit of
[Stanford CS229: Machine Learning](https://cs229.stanford.edu/), covering
Markov decision processes through policy gradients (CS229 lecture notes,
"Reinforcement Learning and Control").

## Contents

### Notes

| File | Topic |
|------|-------|
| [notes/01-markov-decision-processes.md](notes/01-markov-decision-processes.md) | MDPs, returns, policies, value functions, Bellman equations |
| [notes/02-value-iteration-policy-iteration.md](notes/02-value-iteration-policy-iteration.md) | Exact planning with a known model; convergence |
| [notes/03-model-free-methods.md](notes/03-model-free-methods.md) | Monte Carlo, TD(0), SARSA, Q-learning, exploration |
| [notes/04-continuous-state-mdps.md](notes/04-continuous-state-mdps.md) | Discretization, models/simulators, fitted value iteration |
| [notes/05-lqr-lqg.md](notes/05-lqr-lqg.md) | Linear quadratic regulation, Riccati equation, LQG and the Kalman filter |
| [notes/06-policy-gradient.md](notes/06-policy-gradient.md) | REINFORCE, the log-derivative trick, baselines |

### Code (numpy only — no other dependencies)

| File | What it demonstrates |
|------|----------------------|
| [code/gridworld.py](code/gridworld.py) | A small deterministic-transition gridworld MDP used by the other scripts |
| [code/value_iteration.py](code/value_iteration.py) | Value iteration and policy iteration; verifies both find the same optimal policy |
| [code/q_learning.py](code/q_learning.py) | Tabular Q-learning with ε-greedy exploration, compared against value iteration's answer |
| [code/reinforce.py](code/reinforce.py) | REINFORCE (Monte Carlo policy gradient) with a softmax policy and a value baseline |

Run any script directly, e.g.:

```bash
python3 code/value_iteration.py
```

### Exercises

[exercises/problems.md](exercises/problems.md) — practice problems in the
style of CS229 problem sets, with worked solutions.

## Suggested study order

1. Read note 01 and 02, then run `value_iteration.py` and step through the code.
2. Read note 03, run `q_learning.py`, and watch the learned Q-values converge
   toward the values computed by value iteration.
3. Read notes 04 and 05 (these correspond to the "continuous MDPs" and
   "LQR/LQG" CS229 lectures).
4. Read note 06 and run `reinforce.py`.
5. Work the exercises without looking at the solutions first.
