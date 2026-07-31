# 1. Markov Decision Processes

CS229 formalizes sequential decision making with the **Markov decision
process (MDP)**. An MDP is a tuple $(S, A, \{P_{sa}\}, \gamma, R)$:

- $S$ — set of **states** (Gridworld cells, robot joint angles, …)
- $A$ — set of **actions**
- $P_{sa}$ — **state transition probabilities**: for each state $s$ and
  action $a$, $P_{sa}(s')$ is the probability of landing in $s'$ after
  taking $a$ in $s$
- $\gamma \in [0, 1)$ — the **discount factor**
- $R : S \to \mathbb{R}$ (or $R : S \times A \to \mathbb{R}$) — the
  **reward function**

The dynamics are Markov: the next state depends only on the current state
and action, not on the history.

## Return and the objective

An episode $s_0 \xrightarrow{a_0} s_1 \xrightarrow{a_1} s_2 \cdots$ collects
the discounted **return**

$$
R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots
$$

The goal is to choose actions to maximize the *expected* return. Discounting
does two jobs: it makes the infinite sum finite (rewards are bounded and
$\gamma < 1$), and it encodes that earlier reward is worth more.

## Policies and value functions

A **policy** is a map $\pi : S \to A$. The **value function** of $\pi$ is the
expected return starting from $s$ and acting according to $\pi$:

$$
V^\pi(s) = \mathbb{E}\left[ R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots \,\middle|\, s_0 = s,\ \pi \right]
$$

## Bellman equations

$V^\pi$ satisfies a self-consistency recursion — split off the first reward,
then everything after it is the value of the next state:

$$
V^\pi(s) = R(s) + \gamma \sum_{s' \in S} P_{s\pi(s)}(s')\, V^\pi(s')
$$

For a finite MDP this is $|S|$ linear equations in $|S|$ unknowns, so
**policy evaluation** can be done exactly by solving a linear system —
that fact powers policy iteration in chapter 2.

The **optimal value function** is $V^*(s) = \max_\pi V^\pi(s)$, and it
satisfies the **Bellman optimality equation**:

$$
V^*(s) = R(s) + \max_{a \in A} \gamma \sum_{s'} P_{sa}(s')\, V^*(s')
$$

The optimal policy reads the argmax off of $V^*$:

$$
\pi^*(s) = \arg\max_{a \in A} \sum_{s'} P_{sa}(s')\, V^*(s')
$$

A key (non-obvious) fact: the *same* $\pi^*$ is optimal for every starting
state — there is no trade-off between states.

## Action-value (Q) functions

It is often more convenient to attach values to state–action pairs:

$$
Q^*(s, a) = R(s) + \gamma \sum_{s'} P_{sa}(s')\, V^*(s'), \qquad
V^*(s) = \max_a Q^*(s, a)
$$

$Q^*$ is what model-free methods (chapter 3) estimate directly: given $Q^*$
you can act optimally *without knowing the transition model*, by picking
$\arg\max_a Q^*(s,a)$.

## The running example: Gridworld

`src/gridworld.py` implements the classic $4 \times 3$ Gridworld used in the
CS229 lectures:

```
. . . +1     +1 : terminal, reward +1
. # . -1     -1 : terminal, reward -1
. . . .       # : wall
```

- Actions: north/south/east/west.
- **Noisy dynamics**: the intended direction happens with probability 0.8;
  with probability 0.1 each, the agent slips to one of the two perpendicular
  directions. Bumping into a wall or the boundary leaves the state unchanged.
- Living reward $R(s) = -0.02$ on non-terminal states, so the agent is
  nudged to finish, and $\gamma = 0.99$.

The slip probability is what makes the problem interesting: near the $-1$
pit, the optimal policy takes the long way around because a 10% slip into
the pit outweighs the savings of the short path.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problems 1–3.
