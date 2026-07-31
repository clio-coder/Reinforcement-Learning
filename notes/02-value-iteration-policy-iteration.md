# 2. Value Iteration and Policy Iteration

*CS229 reference: lecture notes "Reinforcement Learning and Control," §2.*

Both algorithms solve a **known** finite MDP exactly (planning, not
learning): we assume $S$, $A$, $\{P_{sa}\}$, $R$, $\gamma$ are all given.

## Value iteration

Repeatedly apply the Bellman optimality equation as an *update rule*:

1. Initialize $V(s) := 0$ for all $s$.
2. Repeat until convergence:

$$V(s) := R(s) + \gamma \max_{a} \sum_{s'} P_{sa}(s')\, V(s') \quad \text{for every } s$$

Two variants: **synchronous** updates (compute all new values from the old
vector, then swap) and **asynchronous** updates (sweep through states
updating in place). Both converge to $V^*$.

**Why it converges.** The Bellman backup operator
$(TV)(s) = R(s) + \gamma \max_a \sum_{s'} P_{sa}(s') V(s')$ is a
**$\gamma$-contraction** in the max-norm:

$$\|TV_1 - TV_2\|_\infty \le \gamma\, \|V_1 - V_2\|_\infty$$

By the Banach fixed-point theorem $T$ has a unique fixed point ($V^*$, since
the fixed-point equation *is* the Bellman optimality equation), and iterating
from any starting $V$ converges geometrically: after $k$ iterations the error
is at most $\gamma^k \|V_0 - V^*\|_\infty$.

Having (approximately) found $V^*$, extract the policy:

$$\pi^*(s) = \arg\max_a \sum_{s'} P_{sa}(s')\, V^*(s')$$

A useful practical fact: the greedy policy usually becomes exactly optimal
long before $V$ has numerically converged.

## Policy iteration

Alternate between evaluating the current policy exactly and improving it:

1. Initialize $\pi$ randomly.
2. Repeat until $\pi$ stops changing:
   - **Policy evaluation:** solve $V := V^\pi$ — the linear system
     $V(s) = R(s) + \gamma \sum_{s'} P_{s\,\pi(s)}(s') V(s')$.
   - **Policy improvement:**
     $\pi(s) := \arg\max_a \sum_{s'} P_{sa}(s')\, V(s')$.

Each improvement step produces a policy at least as good as the previous one
in every state (the *policy improvement theorem*), and there are finitely
many deterministic policies ($|A|^{|S|}$), so the loop terminates — and it
terminates at $\pi^*$, because a policy that is greedy with respect to its
own value function satisfies the Bellman optimality equation.

## Which to use?

| | Value iteration | Policy iteration |
|---|---|---|
| Work per iteration | cheap: one backup per state | expensive: solve an $|S| \times |S|$ linear system |
| Number of iterations | more (geometric in $\gamma$) | few (often < 10 in practice) |
| Scales to large $|S|$ | better | worse (the linear solve is $O(|S|^3)$) |

For small state spaces both are essentially instant; policy iteration's
finite termination is aesthetically nice, value iteration generalizes more
directly (fitted value iteration, note 04).

**Note on unknown models.** If $\{P_{sa}\}$ or $R$ are unknown but we can
interact with the environment, the CS229 recipe is: estimate them from data
by empirical counts,

$$\hat{P}_{sa}(s') = \frac{\#\{\text{times } (s,a) \to s'\}}{\#\{\text{times } (s,a) \text{ taken}\}},$$

then plan in the estimated MDP, act (partly greedily, partly exploring),
collect more data, re-estimate, and repeat. The fully model-free alternative
is note 03.

## Code

[`code/value_iteration.py`](../code/value_iteration.py) implements both
algorithms on the gridworld in [`code/gridworld.py`](../code/gridworld.py)
and asserts they agree.

## Checklist

- [ ] I can state both algorithms from memory.
- [ ] I can prove the Bellman operator is a $\gamma$-contraction.
- [ ] I can explain why policy iteration terminates in finitely many steps.
- [ ] I know the cost trade-off between the two algorithms.
