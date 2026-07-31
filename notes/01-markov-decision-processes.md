# 1. Markov Decision Processes

*CS229 reference: lecture notes "Reinforcement Learning and Control," §1.*

## Setup

In supervised learning we are told the right answer $y$ for each input $x$.
In reinforcement learning we are only given a **reward signal**, and the
learner must discover which actions yield high long-term reward. The
sequential decision problem is formalized as a **Markov decision process
(MDP)**, a tuple

$$(S, A, \{P_{sa}\}, \gamma, R)$$

- $S$ — set of **states** (e.g. positions of a robot).
- $A$ — set of **actions**.
- $P_{sa}$ — **state transition probabilities**: for each $s \in S$ and
  $a \in A$, $P_{sa}(s')$ is the probability of landing in $s'$ after taking
  action $a$ in state $s$.
- $\gamma \in [0, 1)$ — the **discount factor**.
- $R : S \times A \to \mathbb{R}$ (often just $R : S \to \mathbb{R}$) — the
  **reward function**.

The **Markov property** is baked into $P_{sa}$: the next state depends only
on the current state and action, not on the history.

## Total discounted reward

An episode visits states $s_0, s_1, s_2, \dots$ under actions
$a_0, a_1, \dots$. The quantity we want to maximize (in expectation) is the
**return**

$$R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots$$

Discounting does two jobs:

1. **Makes the infinite sum finite.** If rewards are bounded by $R_{\max}$,
   the return is bounded by $R_{\max}/(1-\gamma)$.
2. **Encodes impatience.** Reward received sooner is worth more, which is
   both economically natural and mathematically convenient.

## Policies and value functions

A **policy** $\pi : S \to A$ says which action to take in each state.
Executing $\pi$ means taking $a_t = \pi(s_t)$ at every step.

The **value function** of $\pi$ is the expected return starting at $s$:

$$V^\pi(s) = \mathbb{E}\left[ R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots \;\middle|\; s_0 = s,\ \pi \right]$$

## Bellman equations

$V^\pi$ satisfies a self-consistency equation obtained by peeling off the
first reward:

$$V^\pi(s) = R(s) + \gamma \sum_{s' \in S} P_{s\,\pi(s)}(s')\, V^\pi(s')$$

Read it as: *immediate reward, plus discounted expected value of wherever
you land next*. For a finite MDP with $|S|$ states this is $|S|$ linear
equations in $|S|$ unknowns — so $V^\pi$ can be computed exactly by solving
a linear system.

The **optimal value function** is

$$V^*(s) = \max_\pi V^\pi(s)$$

and it satisfies **Bellman's optimality equation**:

$$V^*(s) = R(s) + \gamma \max_{a \in A} \sum_{s'} P_{sa}(s')\, V^*(s')$$

The max over actions replaces the fixed policy: the best you can do from $s$
is the immediate reward plus the best discounted continuation.

The **optimal policy** greedily picks the action achieving that max:

$$\pi^*(s) = \arg\max_{a \in A} \sum_{s'} P_{sa}(s')\, V^*(s')$$

A remarkable fact: the *same* $\pi^*$ is simultaneously optimal for **every**
starting state — there is no trade-off where one policy is better from state
$s_1$ and another from $s_2$.

## Q-functions (useful later)

The **action-value function**

$$Q^\pi(s, a) = R(s) + \gamma \sum_{s'} P_{sa}(s')\, V^\pi(s')$$

is the value of taking action $a$ *now* and following $\pi$ *afterwards*.
The optimal $Q^*$ satisfies

$$Q^*(s, a) = R(s) + \gamma \sum_{s'} P_{sa}(s') \max_{a'} Q^*(s', a')$$

and $\pi^*(s) = \arg\max_a Q^*(s,a)$. Q-functions matter because the greedy
policy can be read off $Q^*$ **without knowing the transition model** — the
key to model-free learning (note 03).

## Checklist

- [ ] I can write the Bellman equation for $V^\pi$ and explain each term.
- [ ] I can explain why $\gamma < 1$ makes the return well-defined.
- [ ] I can derive $V^\pi$ for a 2-state MDP by solving the linear system.
- [ ] I can state the relationship between $V^*$, $Q^*$, and $\pi^*$.
