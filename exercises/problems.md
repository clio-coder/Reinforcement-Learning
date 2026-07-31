# Practice Problems — CS229 RL Unit

Attempt each problem before opening its solution.

---

## Problem 1 — Bellman equation by hand

Consider an MDP with two states $\{s_1, s_2\}$ and one action (so the
"policy" is forced). Transitions: from $s_1$ go to $s_2$ with probability 1;
from $s_2$ stay in $s_2$ with probability 1. Rewards $R(s_1) = 1$,
$R(s_2) = 0$... except with probability $0.5$ the agent in $s_2$ "resets" to
$s_1$ instead of staying. Take $\gamma = 0.9$. Compute $V(s_1)$ and $V(s_2)$.

<details><summary>Solution</summary>

The Bellman equations:

$$V(s_1) = 1 + 0.9\, V(s_2)$$
$$V(s_2) = 0 + 0.9\, [\,0.5\, V(s_2) + 0.5\, V(s_1)\,]$$

Substitute the first into the second:

$$V(s_2) = 0.45\, V(s_2) + 0.45\, (1 + 0.9 V(s_2)) = 0.45 + 0.855\, V(s_2)$$

so $V(s_2) = 0.45 / 0.145 \approx 3.103$, and
$V(s_1) = 1 + 0.9 \times 3.103 \approx 3.793$.

Sanity check: both are below $R_{\max}/(1-\gamma) = 1/0.1 = 10$. ✓
</details>

---

## Problem 2 — Contraction property

Prove that the Bellman optimality operator
$(TV)(s) = R(s) + \gamma \max_a \sum_{s'} P_{sa}(s') V(s')$
satisfies $\|TV_1 - TV_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$.

<details><summary>Solution</summary>

Fix $s$. Using $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$:

$$|(TV_1)(s) - (TV_2)(s)|
= \gamma \left| \max_a \sum_{s'} P_{sa}(s') V_1(s') - \max_a \sum_{s'} P_{sa}(s') V_2(s') \right|$$
$$\le \gamma \max_a \sum_{s'} P_{sa}(s')\, |V_1(s') - V_2(s')|
\le \gamma \max_a \sum_{s'} P_{sa}(s')\, \|V_1 - V_2\|_\infty
= \gamma \|V_1 - V_2\|_\infty$$

since each $P_{sa}$ sums to 1. Taking the max over $s$ gives the claim.
The $\max$-difference inequality: if $f(a^*) = \max f$, then
$\max f - \max g \le f(a^*) - g(a^*) \le \max_a|f - g|$; symmetrize. ∎
</details>

---

## Problem 3 — Effect of reward shifts

Suppose every reward in a discounted infinite-horizon MDP is increased by a
constant $c$: $R'(s) = R(s) + c$. How do $V^*$ and $\pi^*$ change?

<details><summary>Solution</summary>

Every trajectory's return increases by exactly
$c (1 + \gamma + \gamma^2 + \cdots) = c/(1-\gamma)$, regardless of the
policy. So $V'^*(s) = V^*(s) + c/(1-\gamma)$ for all $s$, and since all
policies shift by the same constant, **the optimal policy is unchanged**.

Caution: this is special to the *infinite-horizon discounted* setting. In
episodic tasks where episode length depends on the policy (like the
gridworld), adding $c$ changes the effective "living reward" and **can**
change the optimal policy — e.g. a large positive $c$ rewards dawdling.
</details>

---

## Problem 4 — Q-learning is off-policy

Your friend claims: "Q-learning run under a *uniformly random* behavior
policy (never greedy) cannot learn the optimal Q-function, because it never
behaves optimally." Explain precisely why this is wrong, pointing to the
update equation.

<details><summary>Solution</summary>

The update

$$Q(s_t,a_t) := Q(s_t,a_t) + \alpha [\, r_t + \gamma \max_{a'} Q(s_{t+1},a') - Q(s_t,a_t)\,]$$

bootstraps with $\max_{a'} Q(s_{t+1}, a')$ — the value of the **best**
follow-up action — not the value of the action the random policy will
actually take. So each update pushes $Q(s_t, a_t)$ toward
"immediate reward + value of acting optimally afterwards," which is exactly
the Bellman equation for $Q^*$. The behavior policy only determines *which*
$(s, a)$ pairs get updated; as long as it visits all pairs infinitely often
(uniform random does, in an ergodic MDP) and step sizes decay
appropriately, $Q \to Q^*$. Replacing the max with $Q(s_{t+1}, a_{t+1})$
(the action actually taken) gives SARSA, which *would* learn the random
policy's Q-function instead.
</details>

---

## Problem 5 — Baselines add no bias

Show that for any function $b(s)$,
$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)} \left[ \nabla_\theta \log \pi_\theta(a \mid s)\, b(s) \right] = 0$.

<details><summary>Solution</summary>

$$\mathbb{E}_a [\nabla \log \pi_\theta(a|s)]\, b(s)
= b(s) \sum_a \pi_\theta(a|s)\, \frac{\nabla \pi_\theta(a|s)}{\pi_\theta(a|s)}
= b(s)\, \nabla \sum_a \pi_\theta(a|s)
= b(s)\, \nabla 1 = 0$$

The interchange of $\nabla$ and $\sum$ is immediate for finite action sets.
Crucially $b$ must not depend on the action $a$ — an action-dependent
"baseline" would not factor out of the expectation and would generally
introduce bias. ∎
</details>

---

## Problem 6 — LQR one-step

Consider scalar dynamics $s_{t+1} = 2 s_t + a_t$ with horizon $T = 1$,
cost $s_0^2 + a_0^2 + s_1^2$ (i.e. $U_0 = U_1 = W_0 = 1$). Starting from
$s_0$, find the optimal action $a_0^*$ and the optimal cost.

<details><summary>Solution</summary>

Total cost as a function of $a_0$:

$$J(a_0) = s_0^2 + a_0^2 + (2 s_0 + a_0)^2$$

Setting $J'(a_0) = 2 a_0 + 2(2 s_0 + a_0) = 4 a_0 + 4 s_0 = 0$ gives
$a_0^* = -s_0$.

Check against the Riccati machinery: $\Phi_1 = U_1 = 1$,
$L_0 = (W + B\Phi_1 B)^{-1} B \Phi_1 A = (1 + 1)^{-1} \cdot 1 \cdot 1 \cdot 2 = 1$,
so $a_0^* = -L_0 s_0 = -s_0$. ✓ Optimal cost:
$J(-s_0) = s_0^2 + s_0^2 + s_0^2 = 3 s_0^2$, matching
$\Phi_0 = U + A\Phi_1 A - A \Phi_1 B (W + B \Phi_1 B)^{-1} B \Phi_1 A = 1 + 4 - 2 \cdot \tfrac{1}{2} \cdot 2 = 3$.
Note the linear feedback form: the gain $L_0 = 1$ is independent of $s_0$.
</details>

---

## Problem 7 — Gridworld intuition (run the code!)

In `code/value_iteration.py`, the living reward is $-0.02$. Predict — then
verify by editing `LIVING_REWARD` in `code/gridworld.py` — what happens to
the optimal policy when the living reward is (a) $-0.5$, (b) $+0.1$.

<details><summary>Solution</summary>

(a) With a strongly negative living reward, ending the episode fast
dominates safety: the agent takes the shortest route to *any* terminal, and
states near the pit may walk straight into it ($-1$ now beats many $-0.5$
steps). (b) With a positive living reward, staying alive pays better than
the goal: the optimal policy *avoids terminating* — e.g. hiding in a corner
bumping into the wall forever — and values grow toward
$0.1/(1-\gamma) = 2$, exceeding the goal's $+1$. This is the classic
demonstration that the reward function, including its constants, *is* the
task specification.
</details>
