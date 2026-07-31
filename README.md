# CS229 Study — Reinforcement Learning & Control

Study materials for the reinforcement learning portion of Stanford's CS229
(Machine Learning), with notes and runnable NumPy implementations.

## Contents

### Notes

| File | Topic |
|------|-------|
| [notes/01-mdps.md](notes/01-mdps.md) | Markov decision processes, Bellman equations, value iteration, policy iteration |
| [notes/02-continuous-state-mdps.md](notes/02-continuous-state-mdps.md) | Discretization, fitted value iteration, LQR |
| [notes/03-model-free-methods.md](notes/03-model-free-methods.md) | Monte Carlo, temporal-difference learning, SARSA, Q-learning |
| [notes/04-policy-gradient.md](notes/04-policy-gradient.md) | Policy gradient methods and REINFORCE |

### Code

| File | Description |
|------|-------------|
| [code/gridworld.py](code/gridworld.py) | A small gridworld MDP used by the other scripts |
| [code/value_iteration.py](code/value_iteration.py) | Value iteration on the gridworld |
| [code/policy_iteration.py](code/policy_iteration.py) | Policy iteration on the gridworld |
| [code/q_learning.py](code/q_learning.py) | Model-free Q-learning with an epsilon-greedy policy |
| [code/lqr.py](code/lqr.py) | Finite-horizon linear-quadratic regulator via Riccati recursion |
| [code/reinforce.py](code/reinforce.py) | REINFORCE (Monte Carlo policy gradient) with a softmax policy |

## Running the code

Requires Python 3.10+ and NumPy:

```bash
pip install -r requirements.txt
python code/value_iteration.py
python code/policy_iteration.py
python code/q_learning.py
python code/lqr.py
python code/reinforce.py
```

Each script prints the learned value function and/or policy so results can be
compared across methods. Value iteration and policy iteration agree exactly.
Q-learning and REINFORCE learn near-optimal policies from samples alone; the
two states beside the trap have almost-tied optimal actions (true Q-value gaps
of ~0.001), so the sampled methods may pick the other action there —
`q_learning.py` quantifies the cost by exactly evaluating its learned policy
against the optimal value function.

## References

- CS229 lecture notes, "Reinforcement Learning and Control" (Andrew Ng et al.)
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed.
