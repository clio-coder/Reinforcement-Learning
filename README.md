# CS229 Study — Reinforcement Learning

Study materials for the reinforcement learning portion of Stanford's
[CS229: Machine Learning](https://cs229.stanford.edu/), plus the standard
model-free extensions (TD learning, Q-learning, SARSA) that CS229's coverage
leads directly into.

Everything here is self-contained: the notes derive the theory, and the code
in `src/` implements each algorithm from scratch in NumPy on a small
Gridworld MDP so you can watch the math actually work.

## Study plan

Work through the notes in order. Each chapter lists the matching code to run
and the exercises to attempt before moving on.

| # | Notes | Topic | Code |
|---|-------|-------|------|
| 1 | [notes/01-mdps.md](notes/01-mdps.md) | Markov decision processes, returns, Bellman equations | `src/gridworld.py` |
| 2 | [notes/02-dynamic-programming.md](notes/02-dynamic-programming.md) | Value iteration, policy iteration, convergence | `src/dynamic_programming.py` |
| 3 | [notes/03-model-free-learning.md](notes/03-model-free-learning.md) | Monte Carlo, TD(0), SARSA, Q-learning | `src/q_learning.py` |
| 4 | [notes/04-function-approximation.md](notes/04-function-approximation.md) | Continuous states, discretization, fitted value iteration | — |
| 5 | [notes/05-policy-gradient.md](notes/05-policy-gradient.md) | Score function trick, REINFORCE, baselines | `src/reinforce.py` |

Exercises (with worked solutions) are in [exercises/](exercises/).

## Running the code

```bash
pip install -r requirements.txt

python src/dynamic_programming.py   # value & policy iteration on Gridworld
python src/q_learning.py            # tabular Q-learning and SARSA
python src/reinforce.py             # REINFORCE with a softmax policy
```

Each script prints the learned value function and greedy policy rendered as
an ASCII grid, so results are easy to eyeball against the notes.

## Primary references

- CS229 lecture notes, "Reinforcement Learning and Control"
  (MDPs, value/policy iteration, continuous-state MDPs, fitted value iteration)
- CS229 lecture notes, "Policy Gradient (REINFORCE)"
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) —
  the standard companion text for the model-free chapters
