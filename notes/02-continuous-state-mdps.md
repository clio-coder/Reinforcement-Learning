# 2. Continuous-State MDPs

Real control problems (car, helicopter, inverted pendulum) have continuous
states, e.g. $s = (x, y, \theta, \dot{x}, \dot{y}, \dot{\theta})$. The
tabular methods from note 1 no longer apply directly. CS229 covers three
responses: discretization, fitted value iteration, and — for a special but
important class — the exact LQR solution.

## Discretization

Grid the state space into cells and treat each cell as one discrete state.
Works for 2–3 dimensions, but has two problems:

1. **Piecewise-constant value functions.** The discretized $V$ can't
   represent smooth structure, so accuracy needs very fine grids.
2. **Curse of dimensionality.** A grid over $\mathbb{R}^d$ with $k$ values
   per dimension has $k^d$ cells — hopeless for $d \gtrsim 4$.

## Models / simulators

Assume access to a **model**: a way to sample $s_{t+1} \sim P_{s_t a_t}$.
Sources:

- **Physics simulation** (e.g. the inverted pendulum's equations of motion).
- **Learned dynamics:** run trials, then fit e.g. a linear model
  $$s_{t+1} = A s_t + B a_t \;(+\, \epsilon_t)$$
  by least squares — exactly linear regression from the supervised-learning
  lectures, and nonlinear features of $s_t, a_t$ can be used the same way.
  The model can be **deterministic** (drop $\epsilon$) or **stochastic**
  ($\epsilon_t \sim \mathcal{N}(0, \Sigma)$).

## Fitted value iteration

Approximate $V(s) \approx \theta^\top \phi(s)$ with features $\phi(s)$, and
turn each Bellman backup into a supervised regression problem:

1. Sample states $s^{(1)}, \dots, s^{(n)}$.
2. For each sample $s^{(i)}$ and each action $a$, use the model to sample
   next states and estimate
   $$q(a) = R(s^{(i)}) + \gamma\, \mathbb{E}_{s' \sim P_{s^{(i)}a}}[V(s')].$$
3. Set the target $y^{(i)} = \max_a q(a)$.
4. Fit $\theta := \arg\min_\theta \sum_i \big(\theta^\top \phi(s^{(i)}) - y^{(i)}\big)^2$.
5. Repeat from step 2.

This is value iteration where "store the table" is replaced by "fit a
regressor." Convergence is no longer guaranteed in general, but it works
well in practice. At execution time, act greedily through the model:
$\pi(s) = \arg\max_a \mathbb{E}_{s' \sim P_{sa}}[V(s')]$.

## Linear Quadratic Regulation (LQR)

For **linear dynamics with quadratic cost**, the continuous problem has an
exact, efficient solution. Finite horizon $T$, dynamics and cost

$$s_{t+1} = A_t s_t + B_t a_t + w_t, \qquad
R_t(s_t, a_t) = -\big(s_t^\top Q_t s_t + a_t^\top R_t a_t\big)$$

with $Q_t \succeq 0$, $R_t \succ 0$ (so reward is maximized by staying near
the origin with small controls). Solve by **dynamic programming backwards in
time**. The optimal value function stays quadratic, $V_t(s) = s^\top \Phi_t s + \Psi_t$,
and the recursion on $\Phi_t$ is the **discrete-time Riccati equation**:

$$\Phi_t = Q_t + A_t^\top \Phi_{t+1} A_t
- A_t^\top \Phi_{t+1} B_t \big(R_t + B_t^\top \Phi_{t+1} B_t\big)^{-1} B_t^\top \Phi_{t+1} A_t$$

with $\Phi_T = Q_T$. The optimal policy is **linear state feedback**:

$$a_t = L_t s_t, \qquad
L_t = -\big(R_t + B_t^\top \Phi_{t+1} B_t\big)^{-1} B_t^\top \Phi_{t+1} A_t$$

Two facts worth remembering:

- The optimal policy **does not depend on the noise** $w_t$ (the noise only
  shifts $\Psi_t$, not $\Phi_t$ or $L_t$) — certainty equivalence.
- Nonlinear systems are handled by **linearizing** around an operating
  point (or trajectory), giving the locally valid LQR problem; iterating
  this idea gives iLQR/DDP.

See [code/lqr.py](../code/lqr.py) for the Riccati recursion on a double
integrator.
