# 2. Value Iteration and Policy Iteration

Given a fully known finite MDP $(S, A, \{P_{sa}\}, \gamma, R)$, how do we
compute $V^*$ and $\pi^*$? The Bellman optimality equation

$$
V^{*}(s) = R(s) + \gamma \max_{a} \sum_{s'} P_{sa}(s')\, V^{*}(s')
$$

is nonlinear because of the $\max$, so we solve it iteratively. Two classic
dynamic-programming algorithms do the job.

## 2.1 Value iteration

Initialize $V(s) := 0$ for all $s$, then repeat until convergence:

$$
V(s) := R(s) + \gamma \max_{a} \sum_{s'} P_{sa}(s')\, V(s')
\qquad \text{for every } s.
$$

Each sweep applies the **Bellman backup operator** $T$ to the current value
estimate. The update can be done *synchronously* (compute all right-hand sides
from the old $V$, then overwrite — what
[`value_iteration.py`](../src/value_iteration.py) does, as one vectorized NumPy
step) or *asynchronously* (update states one at a time in place); both
converge.

### Why it converges

$T$ is a **$\gamma$-contraction** in the max norm: for any two value functions
$U, V$,

$$
\|TU - TV\|_\infty \le \gamma\, \|U - V\|_\infty.
$$

Sketch: for a fixed $s$, the two backups differ only through
$\gamma \sum_{s'} P_{sa}(s') (U(s') - V(s'))$ for their respective maximizing
actions, and $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$; the
probability-weighted average of differences is at most $\|U - V\|_\infty$.

By the Banach fixed-point theorem, $T$ has a unique fixed point — which is
exactly $V^*$, since $V^*$ satisfies the Bellman optimality equation — and
repeated application converges to it geometrically:

$$
\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty.
$$

A practical stopping rule: if $\|V_{k+1} - V_k\|_\infty < \epsilon$, then
$\|V_{k+1} - V^*\|_\infty < \epsilon \gamma / (1 - \gamma)$. So a tolerance on
successive iterates gives a certified bound on true error.

Once $V \approx V^*$, extract the greedy policy:

$$
\pi(s) = \arg\max_a \sum_{s'} P_{sa}(s')\, V(s').
$$

## 2.2 Policy iteration

Instead of iterating on values, iterate on policies. Initialize $\pi$
arbitrarily, then repeat:

1. **Policy evaluation.** Compute $V^\pi$ exactly by solving the linear system
   (note 1, §1.2):
   $$
   V^\pi = (I - \gamma P^\pi)^{-1} R.
   $$
2. **Policy improvement.** For every $s$:
   $$
   \pi(s) := \arg\max_a \sum_{s'} P_{sa}(s')\, V^{\pi}(s').
   $$

Stop when the policy no longer changes.

### Why it converges

The policy improvement theorem: if $\pi'$ is greedy with respect to $V^\pi$,
then $V^{\pi'}(s) \ge V^{\pi}(s)$ for all $s$, with strict improvement in at
least one state unless $\pi$ is already optimal. Since there are finitely many
deterministic policies ($|A|^{|S|}$) and each iteration strictly improves,
policy iteration terminates in **finitely many steps** at $\pi^*$ — no
tolerance needed. In practice it usually takes remarkably few iterations (the
gridworld solves in 3–4).

## 2.3 Which one to use?

| | Value iteration | Policy iteration |
|---|---|---|
| Work per iteration | $O(|S|^2 |A|)$ (one backup sweep) | $O(|S|^3 + |S|^2|A|)$ (linear solve + greedy step) |
| Number of iterations | Geometric in $\gamma$; grows as $\gamma \to 1$ | Small in practice; finite termination |
| Best when | $|S|$ is large (linear solves too costly) | $|S|$ is modest and $\gamma$ close to 1 |

For small state spaces policy iteration converges very fast; for large ones the
$|S|^3$ linear solve becomes the bottleneck and value iteration (or a hybrid:
truncated policy evaluation) wins.

Both are implemented against the same `GridWorld` MDP —
[`value_iteration.py`](../src/value_iteration.py) and
[`policy_iteration.py`](../src/policy_iteration.py) — and both recover the
same optimal policy, which is a useful correctness check for each.

## 2.4 What the gridworld solution looks like

Running either solver with $\gamma = 0.95$ and living reward $-0.02$ gives

```
Optimal policy:
 >   >   >  +1
 ^  ##   ^  -1
 ^   <   ^   <
```

The agent climbs the **left** column and crosses the top row — the route that
keeps maximal distance from the $-1$ terminal. Two details show the noise
shaping the policy: at the square directly below $-1$ the policy steps *West*,
back toward the safe corridor, rather than taking any path adjacent to the
trap; and at the bottom-middle square it prefers *backtracking* to the start
corner over the shorter route past the wall, because the longer path carries
less slip risk. Noise in the dynamics changes the optimal route even though
every individual step is more likely than not to succeed.
