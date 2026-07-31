# 2. Dynamic Programming: Value Iteration and Policy Iteration

When the MDP is *known* (finite $S$ and $A$, and $P_{sa}$, $R$ given), the
Bellman optimality equation can be solved with dynamic programming. CS229
presents the two classical algorithms.

## Value iteration

Initialize $V(s) := 0$ for all $s$, then repeat until convergence:

$$
V(s) := R(s) + \max_{a} \gamma \sum_{s'} P_{sa}(s')\, V(s')
$$

Each sweep applies the **Bellman backup operator** $B$ to the current
estimate. Two facts make this work:

1. **$B$ is a $\gamma$-contraction in the max norm:**
   $\|BV_1 - BV_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$.
2. **$V^*$ is the unique fixed point** of $B$.

By the Banach fixed-point theorem, $V \to V^*$ geometrically:
$\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$. In practice you
stop when the largest per-state change falls below a tolerance
$\varepsilon$, which bounds the value error by
$\varepsilon \gamma / (1 - \gamma)$ — this is the stopping rule
`src/dynamic_programming.py` uses.

Updates can be **synchronous** (compute all new values from the old vector)
or **asynchronous / in-place** (overwrite as you sweep). Both converge;
in-place typically converges in fewer sweeps.

## Policy iteration

Alternate two steps, starting from any policy $\pi$:

1. **Policy evaluation** — compute $V^{\pi}$ exactly. The Bellman equation
   for a *fixed* policy is linear:
   $$(I - \gamma P^{\pi})\, v = r$$
   where $P^{\pi}_{ss'} = P_{s\pi(s)}(s')$. Solve the $|S| \times |S|$
   system (NumPy: `np.linalg.solve`).
2. **Policy improvement** — act greedily with respect to $V^\pi$:
   $$\pi(s) := \arg\max_a \sum_{s'} P_{sa}(s') V^\pi(s')$$

Improvement never makes the policy worse (the **policy improvement
theorem**), and there are finitely many deterministic policies, so the loop
terminates — at which point the policy is greedy w.r.t. its own value
function, i.e. it satisfies the Bellman optimality equation and is optimal.

## Which to use?

- **Value iteration**: cheap sweeps ($O(|S|^2 |A|)$ each), many of them.
  Preferred when $|S|$ is large enough that solving linear systems hurts.
- **Policy iteration**: expensive iterations ($O(|S|^3)$ for the solve),
  but usually converges in very few of them (often < 10 even for large
  grids). Preferred for small/medium $|S|$.

Both are implemented side by side in `src/dynamic_programming.py`; the
script asserts they agree on Gridworld.

## What breaks without a model

Everything above needs $P_{sa}$ and $R$ inside the max/sum. When you only
get to *interact* with the environment — sample transitions, not enumerate
them — you need the model-free methods of chapter 3. When $S$ is continuous
you can't even store $V$ as a table — that's chapter 4.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problems 4–5.
