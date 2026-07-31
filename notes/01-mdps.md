# 1. Markov Decision Processes

CS229 frames reinforcement learning around the **Markov decision process
(MDP)**, a tuple $(S, A, \{P_{sa}\}, \gamma, R)$:

- $S$ — set of **states**
- $A$ — set of **actions**
- $P_{sa}$ — **transition probabilities**: for each state $s$ and action $a$,
  a distribution over the next state
- $\gamma \in [0, 1)$ — **discount factor**
- $R : S \to \mathbb{R}$ (or $R : S \times A \to \mathbb{R}$) — **reward function**

The dynamics: start in $s_0$, pick $a_0$, land in $s_1 \sim P_{s_0 a_0}$,
pick $a_1$, and so on. The total payoff is the discounted sum of rewards:

$$R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots$$

The goal is to choose actions to maximize the **expected** total payoff.
Discounting ($\gamma < 1$) makes the infinite sum finite and expresses that
reward now is worth more than reward later.

## Policies and value functions

A **policy** $\pi : S \to A$ maps states to actions. The **value function**
of a policy is the expected payoff starting from $s$ and acting according
to $\pi$:

$$V^\pi(s) = \mathbb{E}\left[ R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots \;\middle|\; s_0 = s, \pi \right]$$

$V^\pi$ satisfies the **Bellman equation** — immediate reward plus the
discounted expected value of where you land:

$$V^\pi(s) = R(s) + \gamma \sum_{s' \in S} P_{s\pi(s)}(s')\, V^\pi(s')$$

For a finite MDP with $|S|$ states this is a system of $|S|$ linear
equations in $|S|$ unknowns, so $V^\pi$ can be solved for exactly.

## Optimality

The **optimal value function** is

$$V^*(s) = \max_\pi V^\pi(s),$$

and it satisfies the **Bellman optimality equation**:

$$V^*(s) = R(s) + \gamma \max_{a \in A} \sum_{s'} P_{sa}(s')\, V^*(s')$$

The **optimal policy** acts greedily with respect to $V^*$:

$$\pi^*(s) = \arg\max_{a \in A} \sum_{s'} P_{sa}(s')\, V^*(s')$$

A key fact: the *same* $\pi^*$ is simultaneously optimal for every starting
state — there is no trade-off between states.

## Value iteration

Repeatedly apply the Bellman optimality backup to every state:

1. Initialize $V(s) := 0$ for all $s$.
2. Repeat until convergence:
   $$V(s) := R(s) + \gamma \max_a \sum_{s'} P_{sa}(s')\, V(s') \quad \text{for every } s$$

The backup is a $\gamma$-contraction in the max norm, so $V \to V^*$
geometrically. Both **synchronous** updates (compute all new values from the
old $V$) and **asynchronous** updates (update in place, one state at a time)
converge. See [code/value_iteration.py](../code/value_iteration.py).

## Policy iteration

Alternate between evaluating the current policy exactly and improving it:

1. Initialize $\pi$ arbitrarily.
2. Repeat until $\pi$ stops changing:
   - **Policy evaluation:** solve $V := V^\pi$ (linear system).
   - **Policy improvement:** $\pi(s) := \arg\max_a \sum_{s'} P_{sa}(s')\, V(s')$.

Each iteration strictly improves the policy (unless already optimal), and
since there are finitely many policies, it terminates at $\pi^*$ — typically
in very few iterations, though each iteration costs a linear solve
($O(|S|^3)$). Value iteration is cheaper per sweep; policy iteration needs
fewer sweeps. See [code/policy_iteration.py](../code/policy_iteration.py).

## Learning the model

When $P_{sa}$ and $R$ are unknown, estimate them from experience by maximum
likelihood:

$$\hat{P}_{sa}(s') = \frac{\#\ \text{times took } a \text{ in } s \text{ and got to } s'}{\#\ \text{times took } a \text{ in } s}$$

(with a uniform default when a pair was never tried), then run value or
policy iteration on the estimated MDP. Interleaving "act under current
policy → update model → re-solve" is the classic model-based loop from the
CS229 notes. The model-free alternative — learning values directly from
samples without estimating $P$ — is covered in
[03-model-free-methods.md](03-model-free-methods.md).
