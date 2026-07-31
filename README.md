# CS229 Study — Reinforcement Learning

Study notes and from-scratch NumPy implementations covering the **reinforcement
learning unit of Stanford CS229 (Machine Learning)**: Markov decision processes,
dynamic-programming solvers, model-free learning, continuous-state control (LQR),
and policy gradient methods.

Everything here is self-contained: the only dependency is NumPy, every algorithm
is implemented from first principles, and every module has a runnable demo.

## Contents

### Notes (`notes/`)

| # | Topic | CS229 connection |
|---|-------|------------------|
| 1 | [Markov decision processes](notes/01-markov-decision-processes.md) | MDP formalism, returns, value functions, Bellman equations |
| 2 | [Value iteration & policy iteration](notes/02-value-iteration-policy-iteration.md) | Exact DP solvers for finite MDPs, convergence via contraction |
| 3 | [Model learning & Q-learning](notes/03-model-learning-and-q-learning.md) | Learning the MDP from data; model-free TD control |
| 4 | [Continuous-state MDPs & LQR](notes/04-continuous-state-mdps-and-lqr.md) | Fitted value iteration, the linear-quadratic regulator |
| 5 | [Policy gradients (REINFORCE)](notes/05-policy-gradient-reinforce.md) | Direct policy search, the likelihood-ratio trick |

### Code (`src/`)

| Module | What it implements |
|--------|--------------------|
| [`gridworld.py`](src/gridworld.py) | A small finite MDP (the classic 4×3 gridworld from lecture) used by the solvers |
| [`value_iteration.py`](src/value_iteration.py) | Synchronous value iteration + greedy policy extraction |
| [`policy_iteration.py`](src/policy_iteration.py) | Exact policy evaluation (linear solve) + policy improvement |
| [`q_learning.py`](src/q_learning.py) | Tabular Q-learning with an ε-greedy behavior policy |
| [`lqr.py`](src/lqr.py) | Finite-horizon LQR via the discrete Riccati recursion |
| [`reinforce.py`](src/reinforce.py) | Monte-Carlo policy gradient with a softmax policy and baseline |

## Running the demos

```bash
pip install -r requirements.txt
python -m src.value_iteration
python -m src.policy_iteration
python -m src.q_learning
python -m src.lqr
python -m src.reinforce
```

Each demo solves the same 4×3 gridworld (or, for LQR, a double-integrator
control problem) and prints the resulting values and policy, so the methods can
be compared side by side.

## Suggested study order

1. Read note 1, then skim `gridworld.py` to see the formalism in code.
2. Read note 2 alongside `value_iteration.py` and `policy_iteration.py`;
   verify both produce the same policy.
3. Read note 3, then run `q_learning.py` and compare its learned Q-values
   against the exact ones from value iteration.
4. Read note 4 with `lqr.py` for the continuous-state story.
5. Finish with note 5 and `reinforce.py` to see gradient-based policy search
   recover the same gridworld policy without ever building a model.
