# 5. Policy Gradient (REINFORCE)

*CS229 lecture notes — Reinforcement Learning (policy gradient section). Implementation: [`code/reinforce.py`](../code/reinforce.py).*

Everything so far was **value-based**: compute $V^*$, act greedily. **Policy search** takes the direct route — parameterize the policy itself and do gradient ascent on expected return. This is the foundation of modern deep RL (PPO, A3C, etc. are descendants).

## 5.1 Setup

Work with a finite-horizon, undiscounted payoff and a **stochastic policy** $\pi_{\theta}(a \mid s)$: a differentiable distribution over actions given the state, with parameters $\theta$. Example — softmax-linear over discrete actions:

$$\pi_{\theta}(a \mid s) = \frac{\exp\left(\theta_a^{\top} \phi(s)\right)}{\sum_{a'} \exp\left(\theta_{a'}^{\top} \phi(s)\right)}.$$

A trajectory $\tau = (s_0, a_0, s_1, a_1, \dots, s_T, a_T)$ has probability

$$P_{\theta}(\tau) = \mu(s_0) \prod_{t=0}^{T-1} \pi_{\theta}(a_t \mid s_t)\, P_{s_t a_t}(s_{t+1}),$$

and payoff $R(\tau) = \sum_{t=0}^{T} R(s_t, a_t)$. The objective is

$$\eta(\theta) = \mathbb{E}_{\tau \sim P_{\theta}}\left[ R(\tau) \right].$$

## 5.2 The likelihood-ratio trick

We want $\nabla_{\theta}\, \eta(\theta)$, but $P_{\theta}$ involves the *unknown* dynamics $P_{s a}$. The trick:

$$\nabla_{\theta} \mathbb{E}[R(\tau)] = \mathbb{E}\left[ R(\tau)\, \nabla_{\theta} \log P_{\theta}(\tau) \right],$$

(using $\nabla P = P \nabla \log P$). Now take the log of $P_\theta(\tau)$: the initial-state and transition terms **do not depend on $\theta$**, so their gradients vanish, leaving only policy terms:

$$\boxed{\;\nabla_{\theta}\, \eta(\theta) = \mathbb{E}_{\tau}\left[ \left( \sum_{t=0}^{T-1} \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t) \right) R(\tau) \right]\;}$$

**The model never appears.** We can estimate this gradient purely from sampled trajectories — policy gradient is inherently *model-free*.

## 5.3 REINFORCE

Monte-Carlo estimate of the boxed expression with a running average and gradient ascent:

> **REINFORCE (Williams, 1992)**
> Repeat:
> 1. Roll out $m$ trajectories $\tau^{(1)}, \dots, \tau^{(m)}$ by executing $\pi_{\theta}$.
> 2. Estimate the gradient
>    $$\hat g = \frac{1}{m} \sum_{i=1}^{m} \left( \sum_{t} \nabla_{\theta} \log \pi_{\theta}\left(a^{(i)}_t \mid s^{(i)}_t\right) \right) \left( R(\tau^{(i)}) - b \right)$$
> 3. Update $\theta := \theta + \alpha\, \hat g$.

## 5.4 Variance reduction

The raw estimator is unbiased but **high-variance** — the central practical problem of policy gradients. Two standard fixes (both used in `code/reinforce.py`):

**Baselines.** For any constant $b$ (or any function $b(s_t)$ of state),

$$\mathbb{E}\left[ \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t)\, b \right] = 0,$$

because $\mathbb{E}_{a \sim \pi_\theta}[\nabla \log \pi_\theta(a\mid s)] = \nabla \sum_a \pi_\theta(a \mid s) = \nabla 1 = 0$. So subtracting a baseline leaves the gradient **unbiased** while (with a good choice, e.g. $b \approx$ average return, or $b(s) \approx V^{\pi}(s)$) drastically reducing variance. Using a learned $V^\pi$ as baseline is the "critic" in actor–critic methods.

**Reward-to-go (causality).** The action at time $t$ cannot influence rewards *before* $t$; those terms only add noise. The tighter estimator scores each action only by the return that follows it:

$$\hat g = \frac{1}{m} \sum_{i} \sum_{t} \nabla_{\theta} \log \pi_{\theta}\left(a^{(i)}_t \mid s^{(i)}_t\right) \left( \sum_{t' \ge t} R\left(s^{(i)}_{t'}, a^{(i)}_{t'}\right) - b_t \right).$$

## 5.5 Value-based vs. policy-based — when to use which

| | Value-based (VI/PI, Q-learning) | Policy gradient |
|---|---|---|
| Needs a model? | Model-based DP does; Q-learning doesn't | No |
| Action spaces | Discrete max is easy; continuous max is hard | Continuous is natural (e.g. Gaussian policy) |
| Convergence target | $V^*$ (global) for tabular | Local optimum of $\eta(\theta)$ |
| Sample efficiency | Often better | Often worse (high variance) |
| Partial observability | Awkward | Fine — policy maps observations to actions directly |

CS229's guidance: for problems where a good policy is "simpler" to represent than the value function (e.g. many reactive control tasks), policy search can win; where the value function is simple and the model is available, DP methods shine.
