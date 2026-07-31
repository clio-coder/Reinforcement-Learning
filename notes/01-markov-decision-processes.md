# 1. Markov Decision Processes

Reinforcement learning differs from supervised learning in that we are never
told the "right" action. We only receive a scalar **reward** signal, and the
consequences of an action may only become clear many steps later (the credit
assignment problem). The MDP is the standard formalism for this setting.

## 1.1 Definition

An MDP is a tuple $(S, A, \{P_{sa}\}, \gamma, R)$:

- $S$ — set of **states** (e.g. position/velocity of a robot, board position).
- $A$ — set of **actions**.
- $P_{sa}$ — **state transition distributions**: for each $s \in S$ and
  $a \in A$, $P_{sa}(s')$ is the probability of landing in $s'$ after taking
  action $a$ in state $s$. Each $P_{sa}$ is a distribution over $S$.
- $\gamma \in [0, 1)$ — the **discount factor**.
- $R : S \to \mathbb{R}$ (or $R : S \times A \to \mathbb{R}$) — the
  **reward function**.

The dynamics unfold as

$$s_0 \xrightarrow{a_0} s_1 \xrightarrow{a_1} s_2 \xrightarrow{a_2} \cdots
\qquad s_{t+1} \sim P_{s_t a_t}.$$

The **Markov property** is baked into the notation: the next state depends
only on the current state and action, not on the whole history.

## 1.2 Return and objective

The **total discounted reward** (return) of a trajectory is

$$R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots$$

The goal is to choose actions to maximize the *expected* return.

Why discount?

1. It makes the infinite sum finite whenever rewards are bounded:
   $|\sum_t \gamma^t R(s_t)| \le R_{\max}/(1-\gamma)$.
2. It models economic intuition — reward now is worth more than reward later.
3. It gives algorithms a natural pressure to achieve reward sooner.

## 1.3 Policies and value functions

A **policy** is a function $\pi : S \to A$ (deterministic, sufficient for
MDPs). "Executing $\pi$" means always taking $a_t = \pi(s_t)$.

The **value function** of a policy is the expected return starting from $s$:

$$V^\pi(s) = \mathbb{E}\left[R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) +
\cdots \;\middle|\; s_0 = s,\ \pi\right].$$

## 1.4 Bellman equations

$V^\pi$ satisfies a self-consistency condition obtained by peeling off the
first reward:

$$V^\pi(s) = R(s) + \gamma \sum_{s' \in S} P_{s\pi(s)}(s')\, V^\pi(s').$$

For a finite MDP with $|S| = n$, this is a system of $n$ linear equations in
the $n$ unknowns $V^\pi(s)$ — so **policy evaluation is just solving a
linear system**. In matrix form, with $P^\pi$ the $n \times n$ transition
matrix under $\pi$:

$$V^\pi = R + \gamma P^\pi V^\pi
\quad\Longrightarrow\quad
V^\pi = (I - \gamma P^\pi)^{-1} R.$$

The inverse exists because $\gamma < 1$ makes $I - \gamma P^\pi$ strictly
diagonally dominant in the appropriate norm ($P^\pi$ is a stochastic matrix,
so its spectral radius is 1 and every eigenvalue of $\gamma P^\pi$ has
magnitude $\le \gamma < 1$).

## 1.5 Optimality

The **optimal value function** is

$$V^*(s) = \max_\pi V^\pi(s),$$

and it satisfies the **Bellman optimality equation**:

$$V^*(s) = R(s) + \gamma \max_{a \in A} \sum_{s'} P_{sa}(s')\, V^*(s').$$

The **optimal policy** greedily picks the action that achieves the max:

$$\pi^*(s) = \arg\max_{a \in A} \sum_{s'} P_{sa}(s')\, V^*(s').$$

A key (and non-obvious) fact: the *same* $\pi^*$ is simultaneously optimal
for every starting state — there is no trade-off where one policy is better
from $s_1$ and another from $s_2$.

## 1.6 Q-functions

It is often convenient to work with the **state–action value function**

$$Q^*(s, a) = R(s) + \gamma \sum_{s'} P_{sa}(s')\, V^*(s'),$$

so that $V^*(s) = \max_a Q^*(s,a)$ and $\pi^*(s) = \arg\max_a Q^*(s,a)$.
$Q^*$ matters because a greedy policy can be read off it *without knowing
the transition model* — the foundation of model-free methods (note 3).

## Summary

| Object | Equation |
|--------|----------|
| Policy evaluation | $V^\pi = R + \gamma P^\pi V^\pi$ (linear) |
| Optimality | $V^*(s) = R(s) + \gamma \max_a \mathbb{E}_{s' \sim P_{sa}}[V^*(s')]$ |
| Greedy policy | $\pi^*(s) = \arg\max_a \mathbb{E}_{s' \sim P_{sa}}[V^*(s')]$ |
