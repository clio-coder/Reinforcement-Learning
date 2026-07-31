# 5. Policy Gradient Methods: REINFORCE

Value-based methods learn $V$ or $Q$ and derive a policy. Policy gradient
methods skip the middleman: parameterize the policy directly as
$\pi_\theta(a \mid s)$ (now *stochastic*) and do gradient ascent on expected
return.

## Objective

Let $\tau = (s_0, a_0, s_1, a_1, \ldots)$ be a trajectory and
$R(\tau) = \sum_{t} \gamma^t r_t$ its return. Maximize

$$
J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\left[ R(\tau) \right]
$$

The difficulty: $\theta$ affects $J$ through the *distribution over
trajectories*, which involves the unknown environment dynamics.

## The score function (likelihood ratio) trick

For any distribution $p_\theta$,
$\nabla_\theta p_\theta = p_\theta \nabla_\theta \log p_\theta$. Hence

$$
\nabla_\theta J = \mathbb{E}_{\tau}\left[ R(\tau)\, \nabla_\theta \log p_\theta(\tau) \right]
$$

The trajectory likelihood factors as
$p_\theta(\tau) = p(s_0) \prod_t \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$,
and the dynamics terms don't depend on $\theta$, so they vanish from the
gradient of the log:

$$
\nabla_\theta J = \mathbb{E}\left[ R(\tau) \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \right]
$$

**Everything inside the expectation is computable from sampled episodes** —
no model needed.

## REINFORCE

Monte Carlo estimate of the gradient, refined by two standard reductions:

1. **Causality**: action $a_t$ cannot affect rewards before time $t$, so
   weight $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ by the *reward-to-go*
   $G_t = \sum_{t' \ge t} \gamma^{t'-t} r_{t'}$ rather than the whole-episode
   return.
2. **Baseline**: subtracting any state-dependent baseline $b(s_t)$ leaves
   the gradient unbiased (the score function has zero mean) but can slash
   variance. A running average of returns, or a learned $V(s_t)$, are the
   usual choices. Using $b(s) \approx V(s)$ makes the weight an estimate of
   the **advantage** $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$.

Update, per episode (or minibatch of episodes):

$$
\theta := \theta + \alpha \sum_t \left( G_t - b(s_t) \right) \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

## Softmax policy over discrete actions

With features $\phi(s, a)$ (our code uses a one-hot table, i.e. one
parameter per state–action pair):

$$
\pi_\theta(a \mid s) = \frac{\exp(\theta^\top \phi(s, a))}{\sum_{a'} \exp(\theta^\top \phi(s, a'))}
\qquad
\nabla_\theta \log \pi_\theta(a \mid s) = \phi(s, a) - \mathbb{E}_{a' \sim \pi_\theta}[\phi(s, a')]
$$

— the same "observed minus expected features" gradient as softmax
regression in the CS229 supervised notes.

## Value-based vs. policy gradient

| | Value-based (Q-learning) | Policy gradient (REINFORCE) |
|---|---|---|
| Learns | $Q^*$, policy implicit | $\pi_\theta$ directly |
| Policy class | greedy/deterministic | naturally stochastic |
| Action spaces | argmax needs to be cheap | handles continuous actions |
| Sample reuse | off-policy, replay-friendly | on-policy, samples used once |
| Convergence | to $Q^*$ (tabular) | to a *local* optimum of $J$ |
| Main weakness | divergence w/ function approx | gradient variance |

Actor–critic methods combine them: a policy (actor) updated with
advantages estimated by a learned value function (critic).

## Implementation notes (`src/reinforce.py`)

The script runs REINFORCE with a tabular softmax policy and a running-mean
baseline on Gridworld, and prints the learned stochastic policy's greedy
projection next to the value-iteration optimum. Watch the average return
curve: noisy, but trending to the optimum. Try `--no-baseline` to see the
variance reduction earn its keep.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problems 9–10.
