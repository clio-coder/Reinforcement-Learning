# 6. Policy Gradient and REINFORCE

Value-based methods learn $V$ or $Q$ and derive a policy. **Policy search**
optimizes the policy directly: fix a parametric family of stochastic
policies $\pi_\theta(a \mid s)$ and do gradient ascent on expected return.

## 6.1 Setup

- Stochastic policy: $\pi_\theta(a \mid s)$ is a distribution over actions,
  e.g. a **softmax/logistic policy** for discrete actions
  $$\pi_\theta(a \mid s) = \frac{\exp(\theta_a^\top \phi(s))}
  {\sum_{a'} \exp(\theta_{a'}^\top \phi(s))},$$
  or a Gaussian $a \sim \mathcal N(\theta^\top \phi(s), \sigma^2)$ for
  continuous actions.
- Objective (episodic, horizon $T$):
  $$\eta(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau)\right],
  \qquad R(\tau) = \sum_{t=0}^{T} \gamma^t r_t,$$
  where $\tau = (s_0, a_0, s_1, a_1, \dots)$ and the expectation is over
  both the policy's action choices and the MDP's transitions.

Why stochastic policies? The randomness makes $\eta(\theta)$ a *smooth*
function of $\theta$ (even when the underlying dynamics or rewards are
discontinuous), and it gives exploration for free.

## 6.2 The likelihood-ratio (log-derivative) trick

The probability of a trajectory factors as

$$p_\theta(\tau) = p(s_0) \prod_{t} \pi_\theta(a_t \mid s_t)\,
P_{s_t a_t}(s_{t+1}),$$

and the crucial observation is that $\nabla_\theta \log p_\theta(\tau)$
**does not involve the unknown dynamics**:

$$\nabla_\theta \log p_\theta(\tau) = \sum_t \nabla_\theta \log
\pi_\theta(a_t \mid s_t).$$

Then, using $\nabla p = p \nabla \log p$:

$$\nabla_\theta\, \eta(\theta)
= \mathbb{E}_{\tau}\left[R(\tau)\, \nabla_\theta \log p_\theta(\tau)\right]
= \mathbb{E}_{\tau}\left[\left(\sum_t \nabla_\theta \log \pi_\theta(a_t
\mid s_t)\right) R(\tau)\right].$$

We can estimate this expectation by sampling trajectories — a **model-free,
unbiased gradient estimate** obtained purely from rollouts.

## 6.3 Variance reduction

The raw estimator is extremely noisy. Two standard, still-unbiased fixes:

**Causality (reward-to-go).** The action at time $t$ cannot affect rewards
before $t$, so replace $R(\tau)$ with the return *from* $t$:

$$\nabla_\theta \eta = \mathbb{E}\left[\sum_t \nabla_\theta \log
\pi_\theta(a_t \mid s_t) \left(\sum_{k \ge t} \gamma^k r_k\right)\right].$$

**Baseline.** For any function $b(s)$ of state only,
$\mathbb{E}\left[\nabla_\theta \log \pi_\theta(a\mid s)\, b(s)\right] = 0$
(the "score function" has zero mean), so subtracting a baseline changes no
expectation but can slash variance:

$$\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)
\left(\underbrace{\textstyle\sum_{k\ge t} \gamma^k r_k - b(s_t)}_{\text{"advantage" estimate}}\right).$$

Good choices: a learned $\hat V(s)$ (→ actor–critic), or simply the running
mean of returns.

## 6.4 REINFORCE (Williams, 1992)

```
initialize θ
repeat:
    roll out an episode s0,a0,r0,...,sT,aT,rT with a_t ~ π_θ(·|s_t)
    for t = 0..T:
        G_t := Σ_{k≥t} γ^{k−t} r_k          # reward-to-go
        θ := θ + α γ^t (G_t − b(s_t)) ∇_θ log π_θ(a_t|s_t)
```

This is stochastic gradient ascent on $\eta(\theta)$: slow (high variance,
many episodes) but requiring only the ability to *sample* from the
environment and differentiate the policy.

## 6.5 Value-based vs. policy-based

| | Fitted VI / Q-learning | Policy gradient |
|---|---|---|
| Approximates | $V^*$ or $Q^*$ | $\pi^*$ directly |
| Policy class | implicit (greedy) | explicit, can be simple |
| Continuous actions | hard (max over $a$) | natural |
| Guarantees | none w/ approximation | converges to local optimum |
| Sample efficiency | better (off-policy reuse) | worse (on-policy) |

Rule of thumb from CS229: when a simple reactive policy (e.g. roughly
linear in features) can do the job — as in many robotics tasks — policy
search works well; when long chains of reasoning about delayed reward are
needed, value-function methods have the edge.

Modern deep RL (PPO, TRPO, actor–critic families) is built directly on the
REINFORCE gradient plus increasingly careful variance reduction and trust
regions — the math in this note is the foundation.
