# 6. Policy Gradient: REINFORCE

*CS229 reference: lecture notes "Policy Gradient (REINFORCE)."*

Value-based methods learn $V$ or $Q$ and derive a policy. **Policy gradient**
methods skip the value function: parameterize the policy directly as
$\pi_\theta(a \mid s)$ — now *stochastic* — and do gradient ascent on
expected return. This handles continuous action spaces naturally and
optimizes the true objective directly.

## Objective

Let $\tau = (s_0, a_0, s_1, a_1, \dots, s_{T-1}, a_{T-1}, s_T)$ be a
trajectory, with total (finite-horizon, undiscounted) reward
$R(\tau) = \sum_{t=0}^{T-1} R(s_t, a_t)$. Maximize

$$\eta(\theta) = \mathbb{E}_{\tau \sim P_\theta}\left[ R(\tau) \right]$$

where $P_\theta(\tau) = \mu(s_0) \prod_{t} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$.

## The log-derivative trick

The key identity: $\nabla_\theta P_\theta = P_\theta\, \nabla_\theta \log P_\theta$. Then

$$\nabla_\theta \eta(\theta) = \mathbb{E}_{\tau}\left[ R(\tau)\, \nabla_\theta \log P_\theta(\tau) \right]$$

and — crucially — the dynamics $P(s_{t+1} \mid s_t, a_t)$ and the initial
distribution do not depend on $\theta$, so their log-terms vanish under the
gradient:

$$\nabla_\theta \log P_\theta(\tau) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

**The gradient of the expected return needs no model of the environment.**
The Monte Carlo estimator from sampled trajectories is REINFORCE's core:

$$\hat{g} = \frac{1}{m} \sum_{i=1}^{m} \left( \sum_{t} \nabla_\theta \log \pi_\theta\!\left(a_t^{(i)} \mid s_t^{(i)}\right) \right) R\!\left(\tau^{(i)}\right)$$

Intuition: increase the log-probability of every action in trajectories that
scored well, decrease it in trajectories that scored poorly. The environment
is a black box; credit assignment happens purely through correlation between
actions and returns — which is also why the estimator's **variance is high**.

## Variance reduction

Two standard refinements, both leaving the gradient unbiased:

1. **Reward-to-go / causality.** An action at time $t$ cannot influence
   rewards before $t$, so weight $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$
   by $\sum_{t' \ge t} R(s_{t'}, a_{t'})$ instead of the full $R(\tau)$.
2. **Baselines.** For any function $b(s)$ of state only,
   $\mathbb{E}\left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, b(s_t) \right] = 0$
   (the "score function" has zero mean), so we may subtract it:

   $$\hat{g} = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \left( \sum_{t' \ge t} r_{t'} - b(s_t) \right)$$

   A good baseline is $b(s) \approx V^\pi(s)$, making the weight an estimate
   of the **advantage** — "was this action better than average from here?"
   Learning $b$ with a second function approximator gives **actor–critic**
   methods (the policy is the actor, the value estimate the critic).

## Common policy parameterizations

- **Discrete actions — softmax:**
  $\pi_\theta(a \mid s) \propto \exp\!\left(\theta_a^\top \phi(s)\right)$, with
  $\nabla_{\theta_a} \log \pi_\theta(a' \mid s) = \left(\mathbb{1}[a = a'] - \pi_\theta(a \mid s)\right) \phi(s)$.
- **Continuous actions — Gaussian:**
  $a \sim \mathcal{N}\!\left(\mu_\theta(s), \sigma^2\right)$, with
  $\nabla \log \pi \propto (a - \mu_\theta(s)) \nabla \mu_\theta(s) / \sigma^2$.

## Value-based vs. policy gradient

| | Q-learning | REINFORCE |
|---|---|---|
| What's learned | $Q^*$ | $\pi_\theta$ directly |
| Sample reuse | off-policy, replayable | on-policy, fresh samples each update |
| Action spaces | discrete (argmax needed) | discrete or continuous |
| Variance | lower (bootstrapped) | high (Monte Carlo) |
| Convergence | to $Q^*$ (tabular) | to a local optimum of $\eta$ |

## Code

[`code/reinforce.py`](../code/reinforce.py) trains a softmax policy on the
gridworld with a learned state-value baseline, and prints the average return
over training — watch it climb toward the optimal return found in
`value_iteration.py`.

## Checklist

- [ ] I can derive the policy gradient theorem via the log-derivative trick.
- [ ] I can explain exactly where the transition model drops out.
- [ ] I can prove a state-dependent baseline adds no bias.
- [ ] I can write the softmax policy's score function.
