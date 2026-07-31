# 4. Policy Gradient Methods

Value-based methods learn $V$ or $Q$ and derive a policy. **Policy
gradient** methods parameterize the policy directly,
$\pi_\theta(a \mid s)$, and do gradient ascent on expected return:

$$\eta(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[ R(\tau) \big],
\qquad R(\tau) = \sum_{t=0}^{T} \gamma^t r_t$$

where $\tau = (s_0, a_0, s_1, a_1, \dots)$ is a trajectory. This handles
continuous action spaces naturally and can represent stochastic policies.

## The likelihood-ratio trick

The gradient of an expectation over trajectories seems to require
differentiating through the (unknown) dynamics — but it doesn't:

$$\nabla_\theta \eta(\theta)
= \mathbb{E}_\tau\Big[ R(\tau)\, \nabla_\theta \log p_\theta(\tau) \Big]
= \mathbb{E}_\tau\Big[ R(\tau) \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \Big]$$

The transition probabilities appear in $p_\theta(\tau)$ only as
$\theta$-free factors, so they vanish from $\nabla_\theta \log p_\theta(\tau)$.
The gradient is an expectation we can estimate by sampling trajectories —
no model needed.

## REINFORCE

The Monte Carlo estimator of the gradient, with two standard variance
reductions:

1. **Causality / reward-to-go:** action $a_t$ can't influence rewards
   before time $t$, so weight $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$
   by $G_t = \sum_{t' \ge t} \gamma^{t'-t} r_{t'}$ instead of the whole-
   trajectory return.
2. **Baseline:** subtracting any state-dependent baseline $b(s_t)$ leaves
   the gradient unbiased ($\mathbb{E}[\nabla_\theta \log \pi_\theta \cdot b] = 0$)
   but can shrink variance dramatically. A common choice is an estimate of
   $V(s_t)$; the weight $G_t - b(s_t)$ is then an **advantage** estimate.

The update:

$$\theta := \theta + \alpha \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big)$$

Intuition: increase the log-probability of actions that led to
better-than-baseline returns, decrease it for worse-than-baseline ones.

## Softmax policies

For discrete actions with features $\phi(s, a)$:

$$\pi_\theta(a \mid s) = \frac{e^{\theta^\top \phi(s, a)}}{\sum_{a'} e^{\theta^\top \phi(s, a')}},
\qquad
\nabla_\theta \log \pi_\theta(a \mid s) = \phi(s, a) - \mathbb{E}_{a' \sim \pi_\theta}\big[\phi(s, a')\big]$$

The gradient has the familiar "observed minus expected features" form from
logistic regression / softmax regression in the supervised-learning notes.

## Where this leads

- **Actor–critic:** learn $V$ (the critic) alongside $\pi_\theta$ (the
  actor) and use TD-based advantage estimates instead of Monte Carlo
  returns — lower variance, online updates.
- **Trust-region / clipped methods (TRPO, PPO):** constrain each policy
  update so the new policy stays close to the old one, which makes large
  neural policies train stably.

See [code/reinforce.py](../code/reinforce.py): REINFORCE with a tabular
softmax policy and a running-average baseline solves the gridworld from the
earlier notes.
