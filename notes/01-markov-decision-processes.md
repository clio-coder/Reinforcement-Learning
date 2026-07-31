# 1. Markov Decision Processes

*CS229 lecture notes — Reinforcement Learning, §1–2.*

## 1.1 Definition

A **Markov decision process (MDP)** is a tuple $(S, A, \{P_{sa}\}, \gamma, R)$ where:

- $S$ — set of **states** (e.g. positions of a robot, board configurations).
- $A$ — set of **actions**.
- $P_{sa}$ — **state transition distributions**: for each $s \in S$, $a \in A$, $P_{sa}(s')$ gives the probability of moving to state $s'$ upon taking action $a$ in state $s$.
- $\gamma \in [0, 1)$ — the **discount factor**.
- $R : S \times A \to \mathbb{R}$ (often just $R : S \to \mathbb{R}$) — the **reward function**.

The dynamics: start in $s_0$, choose $a_0$, transition to $s_1 \sim P_{s_0 a_0}$, choose $a_1$, and so on:

$$s_0 \xrightarrow{a_0} s_1 \xrightarrow{a_1} s_2 \xrightarrow{a_2} s_3 \cdots$$

The **total payoff** is the discounted sum of rewards along the trajectory:

$$R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots$$

The goal is to choose actions over time to maximize the *expected* total payoff:

$$\mathbb{E}\left[ R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots \right].$$

**Why discount?** Two reasons. Mathematically, $\gamma < 1$ makes the infinite sum converge whenever rewards are bounded ($|R| \le \bar R \Rightarrow$ payoff $\le \bar R / (1-\gamma)$). Economically, reward now is worth more than reward later — the same reason money today beats money tomorrow.

**The Markov property** is the key structural assumption: the next state depends only on the *current* state and action, not on the history. All of dynamic programming rests on it.

## 1.2 Policies and value functions

A **policy** is a function $\pi : S \to A$ mapping states to actions. "Executing $\pi$" means taking action $a = \pi(s)$ whenever in state $s$.

The **value function** of a policy $\pi$ is the expected payoff starting from $s$ and following $\pi$:

$$V^{\pi}(s) = \mathbb{E}\left[ R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots \,\middle|\, s_0 = s,\ \pi \right].$$

### Bellman equation for $V^{\pi}$

$V^{\pi}$ satisfies a self-consistency recursion — immediate reward plus discounted expected value of where you land:

$$V^{\pi}(s) = R(s) + \gamma \sum_{s' \in S} P_{s\pi(s)}(s')\, V^{\pi}(s').$$

For a **finite** MDP with $|S| = n$, this is a system of $n$ linear equations in $n$ unknowns $\{V^{\pi}(s)\}$ — solvable exactly (e.g. `V = (I - γ P_π)⁻¹ R`). This is *policy evaluation*.

## 1.3 Optimality

The **optimal value function** is the best possible expected payoff from each state:

$$V^{*}(s) = \max_{\pi} V^{\pi}(s).$$

It satisfies the **Bellman optimality equation** — now with a max over actions:

$$V^{*}(s) = R(s) + \max_{a \in A} \gamma \sum_{s'} P_{sa}(s')\, V^{*}(s').$$

The **optimal policy** greedily picks the action that achieves that max:

$$\pi^{*}(s) = \arg\max_{a \in A} \sum_{s'} P_{sa}(s')\, V^{*}(s').$$

A remarkable fact: the *same* $\pi^{*}$ is simultaneously optimal for **every** starting state $s$ — there is no trade-off where one policy is better from $s_1$ and another from $s_2$. For every policy $\pi$ and every state $s$:

$$V^{*}(s) = V^{\pi^{*}}(s) \ge V^{\pi}(s).$$

## 1.4 Q-functions (useful reformulation)

Define the state–action value

$$Q^{\pi}(s, a) = R(s) + \gamma \sum_{s'} P_{sa}(s')\, V^{\pi}(s'),$$

the payoff of taking $a$ now and following $\pi$ afterwards. Then $\pi^*(s) = \arg\max_a Q^*(s,a)$, and knowing $Q^*$ lets you act optimally *without knowing the transition model* — the reason model-free methods (Q-learning) work.

## 1.5 What comes next

Solving the Bellman optimality equation directly is hard (the max makes it nonlinear). The next note covers the two classic iterative algorithms — **value iteration** and **policy iteration** — that solve finite MDPs efficiently, plus how to *learn* the model $(P_{sa}, R)$ from experience when it is unknown.
