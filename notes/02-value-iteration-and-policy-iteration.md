# 2. Value Iteration & Policy Iteration

*CS229 lecture notes — Reinforcement Learning, §2–3. Implementation: [`code/gridworld_dp.py`](../code/gridworld_dp.py).*

Setting: a **finite** MDP ($|S| < \infty$, $|A| < \infty$) with a *known* model $(P_{sa}, R)$. Both algorithms compute $V^*$ and hence $\pi^*$.

## 2.1 Value iteration

Repeatedly apply the Bellman optimality backup until convergence:

> 1. Initialize $V(s) := 0$ for all $s$.
> 2. Repeat until convergence:
>    $$V(s) := R(s) + \max_{a \in A} \gamma \sum_{s'} P_{sa}(s')\, V(s') \quad \text{for every } s.$$

Two update schedules both work:

- **Synchronous** — compute the new values for all states from the old values, then swap.
- **Asynchronous (Gauss–Seidel)** — sweep through states updating in place; often converges a bit faster.

**Why it converges.** The Bellman backup operator $B$ is a **$\gamma$-contraction** in the max-norm:

$$\|B V_1 - B V_2\|_{\infty} \le \gamma\, \|V_1 - V_2\|_{\infty}.$$

By the Banach fixed-point theorem $B$ has a unique fixed point — which is exactly $V^*$ — and iterating from *any* $V_0$ converges to it geometrically: the error shrinks by a factor $\gamma$ per sweep. In practice, stop when the largest change in a sweep falls below a tolerance, then read off the greedy policy $\pi(s) = \arg\max_a \sum_{s'} P_{sa}(s') V(s')$.

## 2.2 Policy iteration

Alternate between *evaluating* the current policy exactly and *improving* it greedily:

> 1. Initialize $\pi$ arbitrarily.
> 2. Repeat until convergence:
>    - (a) **Policy evaluation:** compute $V := V^{\pi}$ (solve the linear Bellman system).
>    - (b) **Policy improvement:** $\pi(s) := \arg\max_{a} \sum_{s'} P_{sa}(s')\, V(s')$.

Step (a) is a **linear solve** — for $|S| = n$ states, $n$ equations in $n$ unknowns:

$$\mathbf{v} = (I - \gamma P_{\pi})^{-1} \mathbf{r},$$

where $P_{\pi}$ is the $n \times n$ transition matrix under $\pi$. Step (b) can only improve the policy ($V^{\pi_{new}} \ge V^{\pi_{old}}$ pointwise, the *policy improvement theorem*), and since there are finitely many policies, the loop terminates — at a policy that is greedy with respect to its own value function, i.e. at $\pi^*$.

## 2.3 Value vs. policy iteration

| | Value iteration | Policy iteration |
|---|---|---|
| Per-iteration cost | Cheap: one backup per state, $O(|S|^2|A|)$ | Expensive: linear solve, $O(|S|^3)$ (or iterative) |
| Iterations needed | Many (geometric in $\gamma$) | Few — often converges in a handful of steps |
| Convergence | Asymptotic ($V \to V^*$) | Exact, finite number of iterations |
| Typical choice | Large $|S|$ | Small/medium $|S|$ |

For small MDPs policy iteration is often very fast; for large state spaces the cubic policy-evaluation step dominates and value iteration (or truncated/"modified" policy iteration) wins.

## 2.4 Learning the model from experience

Usually $P_{sa}$ (and sometimes $R$) are **unknown**. With a simulator or real experience we can estimate them by maximum likelihood — just empirical counts:

$$\hat P_{sa}(s') = \frac{\#\{\text{times took } a \text{ in } s \text{ and got to } s'\}}{\#\{\text{times took } a \text{ in } s\}},$$

(or the uniform distribution $1/|S|$ for never-visited $(s,a)$ pairs), and $\hat R(s)$ = average observed reward in $s$. Keeping running counts makes the update after each new trial $O(1)$.

The standard model-based loop then interleaves acting and planning:

> 1. Initialize $\pi$ randomly.
> 2. Repeat:
>    - (a) Execute $\pi$ for some number of trials.
>    - (b) Update the estimates $\hat P_{sa}$, $\hat R$ with the new experience.
>    - (c) Solve the estimated MDP with value iteration → new $V$.
>    - (d) $\pi$ := greedy policy w.r.t. $V$.

A practical trick: initialize each value-iteration call (step c) with the $V$ from the previous outer iteration — it starts near the answer, so the inner loop converges quickly.

**Exploration caveat.** Acting purely greedily can starve some $(s,a)$ pairs of data forever. In practice one uses $\varepsilon$-greedy action selection (with probability $\varepsilon$, act randomly) so every action keeps getting tried.
