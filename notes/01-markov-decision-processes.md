# 1. Markov Decision Processes

Reinforcement learning differs from supervised learning in that we are never
told the *right answer* — only how well we are doing. The agent interacts with
an environment, receives rewards, and must discover for itself which actions
lead to high long-term reward. The mathematical model for this interaction is
the **Markov decision process (MDP)**.

## 1.1 The formalism

An MDP is a tuple $(S, A, \{P_{sa}\}, \gamma, R)$ where:

- $S$ is a set of **states** (for now, finite).
- $A$ is a set of **actions** (finite).
- $P_{sa}$ are the **state transition probabilities**: for each $s \in S$ and
  $a \in A$, $P_{sa}(s')$ is the probability of landing in state $s'$ after
  taking action $a$ in state $s$. Each $P_{sa}$ is a distribution over $S$.
- $\gamma \in [0, 1)$ is the **discount factor**.
- $R : S \to \mathbb{R}$ is the **reward function**. (More generally
  $R : S \times A \to \mathbb{R}$; everything below carries over.)

The dynamics: the agent starts in some state $s_0$, picks $a_0$, transitions to
$s_1 \sim P_{s_0 a_0}$, picks $a_1$, transitions to $s_2 \sim P_{s_1 a_1}$, and
so on. The **Markov property** is baked into the notation: the distribution of
$s_{t+1}$ depends only on $(s_t, a_t)$, not on the earlier history.

The total payoff of a trajectory is the **discounted return**

$$
R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots = \sum_{t=0}^{\infty} \gamma^t R(s_t).
$$

Discounting does two jobs: it makes the infinite sum finite (since rewards are
bounded and $\gamma < 1$, the sum converges absolutely), and it expresses a
preference for earlier reward — a reward received $t$ steps in the future is
worth $\gamma^t$ of the same reward now.

The goal of the agent is to choose actions over time to maximize the
**expected** discounted return

$$
\mathbb{E}\left[\sum_{t=0}^\infty \gamma^t R(s_t)\right].
$$

## 1.2 Policies and value functions

A **policy** is a function $\pi : S \to A$ mapping states to actions. "Executing
$\pi$" means taking action $a_t = \pi(s_t)$ at every step. (Deterministic,
stationary policies suffice for optimality in this setting — a fact that falls
out of the Bellman machinery below.)

The **value function** of a policy $\pi$ is

$$
V^{\pi}(s) = \mathbb{E}\left[\sum_{t=0}^\infty \gamma^t R(s_t) \,\middle|\, s_0 = s;\ \pi\right],
$$

the expected return when starting in $s$ and following $\pi$ forever.

### The Bellman equation for $V^\pi$

Split the return into the immediate reward plus everything after the first
step. Conditioned on the first transition $s \to s'$, the remainder is
$\gamma$ times the return starting from $s'$ under $\pi$. Taking expectations
over $s' \sim P_{s\pi(s)}$:

$$
V^{\pi}(s) = R(s) + \gamma \sum_{s' \in S} P_{s\pi(s)}(s')\, V^{\pi}(s').
$$

This is a system of $|S|$ **linear** equations in the $|S|$ unknowns
$V^\pi(s)$. In matrix form, with $P^\pi$ the $|S| \times |S|$ transition matrix
of the Markov chain induced by $\pi$:

$$
V^\pi = R + \gamma P^\pi V^\pi
\quad\Longrightarrow\quad
V^\pi = (I - \gamma P^\pi)^{-1} R.
$$

The inverse exists because every eigenvalue of $\gamma P^\pi$ has modulus at
most $\gamma < 1$. This closed form is exactly what
[`policy_iteration.py`](../src/policy_iteration.py) uses for policy evaluation.

## 1.3 Optimality

Define the **optimal value function**

$$
V^{*}(s) = \max_{\pi} V^{\pi}(s).
$$

It satisfies the **Bellman optimality equation**:

$$
V^{*}(s) = R(s) + \gamma \max_{a \in A} \sum_{s'} P_{sa}(s')\, V^{*}(s').
$$

Intuition: the best you can do from $s$ is the immediate reward plus the best
choice of first action, assuming you act optimally thereafter. Unlike the
equation for $V^\pi$, the $\max$ makes this system **nonlinear** — there is no
closed-form solve, which is why we need iterative algorithms (note 2).

The **optimal policy** reads off the maximizing action:

$$
\pi^{*}(s) = \arg\max_{a \in A} \sum_{s'} P_{sa}(s')\, V^{*}(s').
$$

A key (and slightly surprising) fact: the *same* $\pi^*$ is optimal for
*every* starting state. There is no trade-off where one policy is better from
state 1 and another from state 2 — $\pi^*$ dominates everywhere:

$$
V^{*}(s) = V^{\pi^*}(s) \ge V^{\pi}(s) \quad \text{for all } \pi, s.
$$

## 1.4 The Q-function

It is often convenient to define values over state–action pairs:

$$
Q^{*}(s, a) = R(s) + \gamma \sum_{s'} P_{sa}(s')\, V^{*}(s'),
$$

the return for taking $a$ now and acting optimally afterwards. Then
$V^*(s) = \max_a Q^*(s,a)$ and $\pi^*(s) = \arg\max_a Q^*(s,a)$ — extracting
the optimal policy from $Q^*$ requires **no knowledge of the model**
$\{P_{sa}\}$. This observation is the seed of model-free methods like
Q-learning (note 3).

## 1.5 The running example: the 4×3 gridworld

Throughout this repo we use the classic lecture gridworld
(implemented in [`gridworld.py`](../src/gridworld.py)):

```
+----+----+----+----+
| .  | .  | .  | +1 |
+----+----+----+----+
| .  | ## | .  | -1 |
+----+----+----+----+
| S  | .  | .  | .  |
+----+----+----+----+
```

- 11 reachable states; `##` is a wall; `+1` and `-1` are absorbing terminal
  states.
- Actions: N, S, E, W. Motion is **noisy**: the intended direction is taken
  with probability 0.8, and the agent slips to each perpendicular direction
  with probability 0.1. Bumping into a wall or the edge leaves the state
  unchanged.
- Reward: $+1$ and $-1$ at the terminals, and a small **living reward**
  $R(s) = -0.02$ elsewhere, which nudges the agent to finish quickly.

This MDP is small enough to solve exactly, rich enough that the optimal policy
is not obvious (near the $-1$ state, the optimal action deliberately detours),
and it makes the effect of noise and discounting easy to visualize.
