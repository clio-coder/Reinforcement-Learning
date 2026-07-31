# 3. Continuous-State MDPs & Fitted Value Iteration

*CS229 lecture notes — Reinforcement Learning, §4. Implementation: [`code/fitted_value_iteration.py`](../code/fitted_value_iteration.py).*

Real control problems have continuous states: a car is $(x, y, \theta, \dot x, \dot y, \dot\theta) \in \mathbb{R}^6$; an inverted pendulum $(x, \theta, \dot x, \dot\theta) \in \mathbb{R}^4$. The tabular algorithms of the previous note don't directly apply because $S$ is infinite.

## 3.1 Discretization — and why it fails in high dimension

The obvious fix: chop each state dimension into a grid, treat each cell as one discrete state $\bar s$, and solve the discrete MDP $(\bar S, A, \{P_{\bar s a}\}, \gamma, R)$ with value/policy iteration.

Works fine in 1–2 dimensions (a favorite trick for toy problems). Two serious problems:

1. **Naive representation of $V$.** Discretization assumes $V$ is *piecewise-constant* over cells — a staircase fit. Like fitting data with a step function instead of a line: you need very fine grids to represent smooth value functions well.
2. **The curse of dimensionality.** A $d$-dimensional state with $k$ bins per dimension gives $k^d$ cells. At $k = 100$, $d = 10$: $100^{10} = 10^{20}$ states — hopeless. Rule of thumb: fine up to $d \approx 4$; with clever non-uniform grids maybe $d = 6$-ish; beyond that, use function approximation.

## 3.2 A model (simulator) of the MDP

For continuous problems we assume a **model/simulator**: a black box that takes $(s_t, a_t)$ and outputs $s_{t+1} \sim P_{s_t a_t}$. Where does it come from?

- **Physics.** Derive the equations of motion (or use a physics simulator).
- **Learning from data.** Collect $m$ trials of $T$ time steps, then fit a supervised model of the dynamics — e.g. linear:

  $$s_{t+1} = A s_t + B a_t,$$

  choosing $A, B$ to minimize $\sum_{i} \sum_{t} \left\| s^{(i)}_{t+1} - \left(A s^{(i)}_t + B a^{(i)}_t\right) \right\|^2$. Nonlinear variants: run linear regression on features $\phi(s)$ of the state, or use any regression learner.

Having fit $A, B$, one can build either a **deterministic** model ($s_{t+1} = As_t + Ba_t$) or a **stochastic** one:

$$s_{t+1} = A s_t + B a_t + \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, \Sigma).$$

**Overfitting warning.** A model that fits the trajectories but misrepresents the true dynamics will produce a policy that works great *in the simulator* and fails on the real system.

## 3.3 Fitted value iteration

The key idea: approximate the value function with a supervised learner instead of a table,

$$V(s) = \theta^{\top} \phi(s),$$

for some feature map $\phi : S \to \mathbb{R}^k$ (fitted VI is just linear regression against Bellman-backup targets; other regressors work too).

Recall value iteration's update, written for continuous states:

$$V(s) := R(s) + \gamma \max_{a} \mathbb{E}_{s' \sim P_{sa}}\left[ V(s') \right].$$

We can't do this for every $s$, so we do it on a *finite sample* of states and generalize by regression:

> **Fitted value iteration**
> 1. Sample $m$ states $s^{(1)}, \dots, s^{(m)}$ randomly from $S$.
> 2. Initialize $\theta := 0$.
> 3. Repeat:
>    - For each $i = 1, \dots, m$:
>      - For each action $a$: sample $s'_1, \dots, s'_k \sim P_{s^{(i)}a}$ from the model and set
>        $$q(a) = \frac{1}{k} \sum_{j=1}^{k} \left[ R(s^{(i)}) + \gamma\, V(s'_j) \right]$$
>      - Set the target $y^{(i)} = \max_a q(a)$.
>    - Fit $\theta := \arg\min_{\theta} \frac{1}{2} \sum_{i=1}^{m} \left( \theta^{\top}\phi(s^{(i)}) - y^{(i)} \right)^2$.

With a **deterministic** simulator, $k = 1$ sample suffices — a big cost saving.

**Convergence:** unlike exact value iteration, fitted VI is *not* guaranteed to converge (the regression step can break the contraction), but in practice it usually does, and it works well on many problems.

## 3.4 Acting with the fitted value function

Fitted VI outputs $V \approx V^*$. At execution time, in state $s$, pick

$$\pi(s) = \arg\max_{a} \mathbb{E}_{s' \sim P_{sa}}\left[ V(s') \right],$$

approximating the expectation with model samples. Useful shortcuts when the model is of the form $s_{t+1} = f(s_t, a_t) + \epsilon_t$:

- **Ignore the noise:** approximate $\mathbb{E}[V(s')] \approx V(f(s, a))$ — the expectation of $V$ at the *mean* next state. Justified when $V$ is close to linear locally (and exact if it is).
- **Deterministic evaluation:** with $k = 1$ and noise ignored, choosing an action costs one model call per action — cheap enough to run inside a fast control loop.

Setting the noise to zero at *evaluation* time (while keeping it during learning) is common practice in simulation-based RL.
