# 2. Value Iteration and Policy Iteration

Both algorithms solve *planning*: given a fully known finite MDP
$(S, A, \{P_{sa}\}, \gamma, R)$, find $\pi^*$. Both are instances of
**dynamic programming** on the Bellman equations.

## 2.1 Value iteration

Repeatedly apply the Bellman optimality backup to every state:

```
V(s) := 0 for all s
repeat until convergence:
    for every s:
        V(s) := R(s) + max_a γ Σ_{s'} P_sa(s') V(s')
```

- **Synchronous** update: compute all new values from the old vector, then
  swap. **Asynchronous** update: overwrite in place, one state at a time.
  Both converge; asynchronous often converges in fewer sweeps.
- The backup operator $T$ defined by
  $(TV)(s) = R(s) + \gamma\max_a \sum_{s'} P_{sa}(s') V(s')$ is a
  **γ-contraction in the max norm**:
  $\|TV - TV'\|_\infty \le \gamma \|V - V'\|_\infty$.
  By the Banach fixed-point theorem it has a unique fixed point, which is
  $V^*$, and iterating from any $V_0$ converges geometrically:
  $\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$.
- Stopping rule: if $\|V_{k+1} - V_k\|_\infty < \epsilon$, then
  $\|V_{k+1} - V^*\|_\infty < \epsilon \gamma / (1 - \gamma)$.

Value iteration never explicitly represents a policy; the policy is
extracted greedily at the end.

## 2.2 Policy iteration

Alternate between *evaluating* the current policy exactly and *improving* it
greedily:

```
initialize π arbitrarily
repeat until π stops changing:
    V := V^π                      # solve (I − γP^π) V = R exactly
    for every s:
        π(s) := argmax_a Σ_{s'} P_sa(s') V(s')
```

- The evaluation step solves an $n \times n$ linear system — $O(n^3)$ —
  which is exact, unlike value iteration's successive approximation.
- **Policy improvement theorem**: the greedy policy $\pi'$ w.r.t. $V^\pi$
  satisfies $V^{\pi'}(s) \ge V^\pi(s)$ for all $s$, with strict improvement
  somewhere unless $\pi$ is already optimal.
- There are finitely many deterministic policies ($|A|^{|S|}$), each
  iteration strictly improves, so the algorithm terminates in finitely many
  iterations — in practice, remarkably few.

## 2.3 Which to use?

| | Value iteration | Policy iteration |
|---|---|---|
| Per-iteration cost | $O(|S|^2 |A|)$ | $O(|S|^3 + |S|^2|A|)$ |
| Iterations needed | many (geometric) | few (often < 10) |
| Good when | $|S|$ large | $|S|$ small/medium |

For large state spaces, the linear solve inside policy iteration becomes the
bottleneck and value iteration (or *modified* policy iteration, which
evaluates approximately with a few backups) wins.

## 2.4 Learning a model from data

In practice $P_{sa}$ and sometimes $R$ are unknown. Given experience from
executing trials in the MDP, the maximum-likelihood estimates are simple
counts:

$$\hat{P}_{sa}(s') =
\frac{\#\{\text{times took } a \text{ in } s \text{ and got to } s'\}}
     {\#\{\text{times took } a \text{ in } s\}},$$

(or the uniform distribution if the denominator is 0), and $\hat{R}(s)$ is
the average observed reward at $s$.

This yields the standard **model-based RL loop**:

1. Execute the current policy (with some exploration) to collect trials.
2. Update $\hat{P}_{sa}$, $\hat{R}$ from the accumulated experience.
3. Run value iteration with the estimated model to get a new $V$ and greedy
   $\pi$.
4. Repeat.

Keeping counts across iterations (rather than resetting) makes the estimates
converge, and initializing value iteration from the previous $V$ makes step
3 fast after the first pass.
