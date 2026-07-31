# Solutions

## 1. Reward shifting

Every trajectory's return shifts by
$\sum_{t=0}^{\infty} \gamma^t c = \frac{c}{1-\gamma}$, a constant
independent of the policy and the trajectory. Expectations shift by the
same constant, so $V'^\pi = V^\pi + \frac{c}{1-\gamma}$ for all $\pi$, and
the $\arg\max$ over policies (or over actions in the Bellman backup — the
constant appears in every action's Q-value) is unchanged.

So why a living reward at all? Shifting *all* rewards changes nothing, but
the living reward is applied only to **non-terminal** states — it changes
the *relative* attractiveness of terminating vs. wandering, which is a real
change to the problem, not a uniform shift.

## 2. Value bound

$$
|V^\pi(s)| \le \mathbb{E}\left[\sum_t \gamma^t |R(s_t)|\right]
\le \sum_{t=0}^{\infty} \gamma^t R_{\max} = \frac{R_{\max}}{1-\gamma}.
$$

This bound is what makes $V_0 = 0$ a safe initialization and gives the
$\gamma^k$ convergence bound something finite to multiply.

## 3. Extreme living rewards

- `living_reward=-2.0`: each step alive costs more than falling in the pit.
  The optimal policy becomes "reach *any* terminal ASAP" — states adjacent
  to the $-1$ dive straight into it, since $-1$ now beats paying $-2$ per
  step to walk to $+1$.
- `living_reward=+0.1`: being alive pays better than the $+1$ exit. The
  optimal policy *avoids both terminals* forever (e.g. hides in a corner
  bumping the wall). Values stay finite because the discounted sum of a
  constant $+0.1$ converges to $0.1/(1-\gamma) = 10$; with $\gamma = 1$ it
  would diverge — this is exactly why the theory demands $\gamma < 1$ for
  continuing tasks.

## 4. Contraction proof

For any state $s$:

$$
|(BV_1)(s) - (BV_2)(s)|
= \gamma \left| \max_a \sum_{s'} P_{sa}(s') V_1(s') - \max_a \sum_{s'} P_{sa}(s') V_2(s') \right|
$$

Using $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$:

$$
\le \gamma \max_a \left| \sum_{s'} P_{sa}(s') (V_1(s') - V_2(s')) \right|
\le \gamma \max_a \sum_{s'} P_{sa}(s') \|V_1 - V_2\|_\infty
= \gamma \|V_1 - V_2\|_\infty
$$

since the $P_{sa}(s')$ sum to 1. Taking the max over $s$ gives the result.
(The $R(s)$ terms cancel — they're the same in both backups.)

## 5. Convergence speed vs. the bound

The $\gamma^k$ bound is worst-case over all MDPs. Gridworld converges much
faster for two reasons:

1. **Short effective horizon.** Every state reaches a terminal in a few
   steps under the greedy policy, so information propagates across the
   whole state space in ~a handful of sweeps; after that, each sweep only
   polishes values through low-probability slip paths, whose contribution
   shrinks much faster than $\gamma^k$.
2. **Policy lock-in.** The greedy policy typically stops changing long
   before $V$ converges numerically; the remaining sweeps are policy
   evaluation of a fixed policy on an episodic problem, where the effective
   contraction rate is closer to $\gamma^{d}$ per sweep with $d$ the
   distance to termination.

Empirically (tolerance $10^{-10}$): $\gamma = 0.5$ converges in 27 sweeps,
$\gamma = 0.99$ in 41, $\gamma = 0.999$ in 188 — while the naive bound for
$\gamma = 0.999$ predicts on the order of $\ln(10^{-10})/\ln(0.999) \approx
23{,}000$ sweeps.

## 6. Greedy behavior policy

(a) No — if $a'$ is chosen greedily, $Q(s', a') = \max_{a'} Q(s', a')$ and
the two targets coincide; SARSA with a greedy policy *is* Q-learning.
(b) With $\varepsilon = 0$ the agent stops visiting most $(s, a)$ pairs, so
the "visit everything infinitely often" convergence condition fails: an
early wrong Q estimate can permanently steer the agent away from the truly
optimal action, and nothing ever corrects it.

## 7. SARSA detours, Q-learning hugs the cliff

With persistent $\varepsilon = 0.3$ exploration near pits:

- **Q-learning** learns $Q^*$ — the value of behaving greedily *from now
  on*. The shortest path past the pit is optimal for a greedy agent, so
  that's what its greedy policy takes, even though the *behavior* policy
  keeps stumbling in during training.
- **SARSA** evaluates the $\varepsilon$-greedy policy it actually follows,
  whose value near a pit is dragged down by exploratory falls. Its learned
  policy detours away from the edge.

Neither is "wrong": they optimize different objectives. If you must act
with exploration noise forever (or with real actuator noise), SARSA's
answer is the one you want; if exploration is only a training scaffold,
Q-learning's is.

## 8. Fitted VI with one-hot features

With one-hot features, $\theta^\top \phi(s)$ has one free parameter per
cell, and least squares with (at least) one target per cell has the exact
solution $\theta_{\text{cell}} = $ (mean of) that cell's target
$y = \max_a [R + \gamma V(s')]$ — precisely the tabular Bellman backup on
the discretized MDP. So discretization is the special case of fitted VI
with indicator features, and fitted VI generalizes it by letting smoother
feature classes share information across nearby states.

## 9. Baseline unbiasedness

$$
\mathbb{E}_{a \sim \pi_\theta}\left[ b(s) \nabla_\theta \log \pi_\theta(a \mid s) \right]
= b(s) \sum_a \pi_\theta(a \mid s) \frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)}
= b(s) \nabla_\theta \sum_a \pi_\theta(a \mid s)
= b(s) \nabla_\theta 1 = 0.
$$

The key step is that $b(s)$ does not depend on $a$, so it factors out of
the sum. A baseline depending on the *action* would bias the gradient.

## 10. Softmax can't saturate

Adding a snippet after training:

```python
probs = np.array([softmax(theta[i]) for i in range(env.n_states)])
print(probs.max(axis=1).round(3))
```

Most states' greedy-action probability climbs above 0.95, but states whose
top two Q-values are nearly tied — e.g. cell (1,2), where going north
(risking a 10% slip into the pit) and hugging the wall differ by under
$10^{-3}$ in $Q^*$ — keep meaningful probability on both actions. The
gradient signal distinguishing near-tied actions is proportional to their
advantage gap, so it vanishes exactly where the tie is close: REINFORCE has
almost nothing to gain there, and the plateau sits within that tiny gap of
the optimum.
