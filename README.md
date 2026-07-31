# CS229 Study — Reinforcement Learning

Study notes and reference implementations for the **reinforcement learning unit of Stanford CS229 (Machine Learning)**, following the CS229 lecture notes by Andrew Ng et al.

## Contents

### Notes

| # | Topic | CS229 source |
|---|-------|--------------|
| 1 | [Markov Decision Processes](notes/01-markov-decision-processes.md) | Lecture notes, RL chapter §1–2 |
| 2 | [Value Iteration & Policy Iteration](notes/02-value-iteration-and-policy-iteration.md) | RL chapter §2–3 |
| 3 | [Continuous-State MDPs & Fitted Value Iteration](notes/03-continuous-state-mdps.md) | RL chapter §4 |
| 4 | [LQR, DDP and LQG](notes/04-lqr-ddp-lqg.md) | RL chapter (control section) |
| 5 | [Policy Gradient (REINFORCE)](notes/05-policy-gradient-reinforce.md) | RL chapter (policy gradient section) |

### Code

Minimal, dependency-light (numpy-only) implementations of everything in the notes:

| File | What it does |
|------|--------------|
| [`code/gridworld_dp.py`](code/gridworld_dp.py) | Value iteration and policy iteration on a 4×4 gridworld; verifies both converge to the same optimal policy |
| [`code/fitted_value_iteration.py`](code/fitted_value_iteration.py) | Fitted value iteration with a linear feature model on a continuous-state 1-D driving task |
| [`code/lqr.py`](code/lqr.py) | Finite-horizon discrete-time LQR via the Riccati recursion; stabilizes a double integrator |
| [`code/reinforce.py`](code/reinforce.py) | REINFORCE (vanilla policy gradient) with a softmax-linear policy on a corridor task |

Run any file directly, e.g.:

```bash
pip install -r requirements.txt
python code/gridworld_dp.py
```

## The big picture

Reinforcement learning differs from supervised learning in that the learner is never told the *right* action — only a scalar **reward**. The agent must discover, by interaction, a **policy** $\pi$ mapping states to actions that maximizes expected cumulative discounted reward.

CS229 develops the subject in this order:

1. **Finite MDPs** — formalize the environment as $(S, A, \{P_{sa}\}, \gamma, R)$ and define value functions.
2. **Exact dynamic programming** — Bellman equations, value iteration, policy iteration for small finite problems.
3. **Learning a model** — estimate $P_{sa}$ and $R$ from experience when they are unknown.
4. **Continuous state spaces** — discretization vs. function approximation; fitted value iteration.
5. **Linear-quadratic control** — the one continuous-state case with an exact closed-form solution (LQR), its extensions DDP and LQG (Kalman filter + LQR).
6. **Policy search** — parameterize the policy directly and follow the gradient of expected return (REINFORCE).
