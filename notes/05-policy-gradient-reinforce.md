# 5. Policy Gradient Methods (REINFORCE)

Value-based methods (notes 2–3) learn $V^*$ or $Q^*$ and act greedily.
**Policy gradient** methods skip value functions as the primary object and
optimize the policy *directly* by stochastic gradient ascent on expected
return. They are the foundation of modern deep RL (REINFORCE → actor–critic →
TRPO/PPO) and of RLHF-style fine-tuning.

## 5.1 Setup

Use a **stochastic** parametric policy $\pi_\theta(a \mid s)$ — a
differentiable distribution over actions for every state. A standard discrete
choice is the softmax policy over features $\phi(s,a)$:

$$
\pi_\theta(a \mid s) = \frac{e^{\theta^\top \phi(s,a)}}{\sum_{a'} e^{\theta^\top \phi(s,a')}}.
$$

Stochasticity is not a nuisance here — it is what makes the objective smooth
in $\theta$ and gives exploration for free.

Let $\tau = (s_0, a_0, s_1, a_1, \dots, s_{T})$ denote a trajectory, with
return $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$. The objective is

$$
J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\left[ R(\tau) \right],
\qquad
p_\theta(\tau) = p(s_0) \prod_{t} \pi_\theta(a_t \mid s_t)\, P_{s_t a_t}(s_{t+1}).
$$

## 5.2 The likelihood-ratio (score function) trick

We want $\nabla_\theta J$, but $\theta$ sits inside the *distribution* we
sample from, not inside $R(\tau)$. The trick:

$$
\nabla_\theta J(\theta)
= \nabla_\theta \int p_\theta(\tau) R(\tau)\, d\tau
= \int p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, R(\tau)\, d\tau
= \mathbb{E}_\tau\left[ \nabla_\theta \log p_\theta(\tau)\, R(\tau) \right],
$$

using $\nabla p = p \nabla \log p$. Crucially, when we expand
$\log p_\theta(\tau)$, the **dynamics terms don't depend on $\theta$** and
vanish under the gradient:

$$
\nabla_\theta \log p_\theta(\tau) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t).
$$

So the gradient of expected return requires **no knowledge of the transition
model** — only the ability to sample trajectories and differentiate our own
policy:

$$
\nabla_\theta J(\theta) = \mathbb{E}\left[ \left(\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right) R(\tau) \right].
$$

The intuition: $\nabla_\theta \log \pi_\theta(a_t|s_t)$ points in the
direction that makes $a_t$ more probable; the update reinforces the actions of
high-return trajectories and suppresses those of low-return ones.

## 5.3 Variance reduction

The vanilla estimator is unbiased but noisy. Two standard refinements, both
preserving unbiasedness:

**Causality (reward-to-go).** The action at time $t$ cannot influence rewards
already received. Replacing the total return with the *reward-to-go*
$G_t = \sum_{t' \ge t} \gamma^{t'-t} r_{t'}$:

$$
\nabla_\theta J = \mathbb{E}\left[ \sum_t \gamma^t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t \right].
$$

**Baselines.** Subtracting any action-independent baseline $b(s_t)$ from
$G_t$ leaves the expectation unchanged, because

$$
\mathbb{E}_{a \sim \pi_\theta(\cdot|s)}\left[ \nabla_\theta \log \pi_\theta(a\mid s) \right]
= \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta 1 = 0,
$$

yet a good baseline (e.g. $b(s) \approx V^\pi(s)$, or simply a running average
of returns) dramatically reduces variance: the update then weights actions by
their **advantage** — how much better than typical they turned out — rather
than by raw return. Learning $b$ with a second regression gives
**actor–critic** methods.

## 5.4 REINFORCE

Putting it together (Williams, 1992):

> **REINFORCE with baseline.** Repeat:
> 1. Roll out an episode $\tau$ with the current $\pi_\theta$.
> 2. Compute reward-to-go $G_t$ for every step.
> 3. Update $\theta := \theta + \alpha \sum_t \gamma^t \left(G_t - b(s_t)\right) \nabla_\theta \log \pi_\theta(a_t \mid s_t)$.

For the softmax policy the score has the clean closed form

$$
\nabla_\theta \log \pi_\theta(a \mid s) = \phi(s,a) - \mathbb{E}_{a' \sim \pi_\theta(\cdot \mid s)}\left[\phi(s,a')\right] .
$$

Properties to remember:

- **On-policy**: gradients must come from trajectories sampled by the current
  policy (contrast Q-learning, which is off-policy).
- Converges to a **local** optimum of $J$ — the objective is non-concave in
  $\theta$.
- Works with continuous action spaces as easily as discrete ones
  (e.g. Gaussian policies) — a major advantage over $\arg\max_a Q(s,a)$.

## 5.5 The demo

[`reinforce.py`](../src/reinforce.py) runs REINFORCE with a tabular softmax
policy (features = one-hot state–action indicators) and a moving-average
baseline on the same 4×3 gridworld. Over a few thousand episodes the average
return climbs to within ~1% of the optimal value computed by value iteration,
and the greedy policy read off from $\theta$ matches the DP solution along the
entire start-to-goal route.

The demo also exposes a characteristic weakness worth understanding: at one
state *off* the learned route, REINFORCE keeps an action that is suboptimal by
a few hundredths in expected value. Being **on-policy**, it stops visiting
states its own policy avoids, so near-ties there never accumulate enough
gradient signal to resolve — a small-scale picture of why exploration and
coverage, not gradient estimation, are often the binding constraint in policy
search. (Compare Q-learning with exploring starts, which nails every state.)
