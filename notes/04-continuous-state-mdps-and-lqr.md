# 4. Continuous-State MDPs and the Linear-Quadratic Regulator

Real control problems — a car, an inverted pendulum, a helicopter — have
continuous state: position, velocity, angles. The state is a vector
$s \in \mathbb{R}^n$, and tabular methods no longer apply. Two strategies from
CS229: approximate (discretize or fit a function), or exploit special structure
(LQR).

## 4.1 Discretization and its limits

The blunt approach: grid up the state space and treat each cell as a discrete
state. This works for $n \le 2$ or so, but fails quickly:

- **Curse of dimensionality**: a grid with $k$ cells per dimension has $k^n$
  states — for $n = 10$ and a coarse $k = 100$, that is $10^{20}$ states.
- The piecewise-constant value function it implies is a poor fit for smooth
  problems, so accuracy demands fine grids exactly when they are unaffordable.

## 4.2 Fitted value iteration

The scalable alternative: represent $V$ with a parametric function
approximator and run value iteration in the space of parameters. Assume a
simulator/model $s' = f(s, a) + \text{noise}$ is available.

1. Sample states $s^{(1)}, \dots, s^{(m)}$ from the state space.
2. For each sample $s^{(i)}$ and each action $a$, estimate the backup with $k$
   simulator draws $s'_j \sim P_{s^{(i)}a}$:
   $$
   q(a) = R(s^{(i)}) + \gamma \cdot \frac{1}{k} \sum_{j=1}^k V(s'_j),
   $$
   and set the regression target $y^{(i)} = \max_a q(a)$.
3. Fit the approximator to the targets — e.g. linear in features $\phi(s)$:
   $$
   \theta := \arg\min_\theta \sum_i \left(\theta^\top \phi(s^{(i)}) - y^{(i)}\right)^2.
   $$
4. Repeat.

This is value iteration with the backup evaluated by Monte Carlo at sampled
states and the tabular assignment replaced by **supervised regression** — the
CS229 supervised-learning toolkit re-enters as the inner loop of an RL
algorithm. With function approximation, convergence is no longer guaranteed in
general, but the method is widely effective. (For a *deterministic* simulator,
$k = 1$ sample per action suffices.)

## 4.3 The linear-quadratic regulator

One continuous-state problem is solvable **exactly**: linear dynamics with
quadratic costs. Work over a finite horizon $T$ with time-indexed dynamics

$$
s_{t+1} = A_t s_t + B_t a_t + w_t, \qquad w_t \sim \mathcal{N}(0, \Sigma_w),
$$

with $s_t \in \mathbb{R}^n$, $a_t \in \mathbb{R}^d$, and quadratic
instantaneous **cost** (negative reward)

$$
c(s_t, a_t) = s_t^\top Q\, s_t + a_t^\top R\, a_t,
\qquad Q \succeq 0,\ R \succ 0.
$$

The goal is to minimize $\mathbb{E}\left[\sum_{t=0}^{T-1} c(s_t, a_t) + s_T^\top Q\, s_T\right]$.
($Q$ penalizes deviation of the state from the origin; $R$ penalizes control
effort. Regulating around any target point reduces to this by a change of
variables.)

### Solution by dynamic programming

Work **backwards from the horizon**. The key inductive claim: the optimal
cost-to-go at every time $t$ is quadratic,

$$
V_t(s) = s^\top P_t\, s + p_t,
$$

with $P_t \succeq 0$. At $t = T$: $P_T = Q$, $p_T = 0$. Stepping back, the
Bellman equation is a minimization over $a$ of a quadratic, which is solved in
closed form; the result is the **discrete-time Riccati recursion**

$$
P_t = Q + A^\top P_{t+1} A - A^\top P_{t+1} B \left(R + B^\top P_{t+1} B\right)^{-1} B^\top P_{t+1} A,
$$

and the optimal control is **linear state feedback**:

$$
a_t = -K_t\, s_t,
\qquad
K_t = \left(R + B^\top P_{t+1} B\right)^{-1} B^\top P_{t+1} A.
$$

Two facts worth internalizing:

- **Noise does not change the policy.** The Gaussian noise $w_t$ only adds the
  constant $p_t = p_{t+1} + \operatorname{tr}(\Sigma_w P_{t+1})$ to the
  cost-to-go — the gains $K_t$ are identical to the noiseless problem. This is
  a preview of *certainty equivalence*, which underlies LQG control (LQR +
  Kalman filtering of a partially observed state).
- **The recursion is offline.** All the $K_t$ are computed before execution;
  at runtime the controller is a single matrix multiply per step.

For time-invariant $A, B$ and long horizons, $P_t$ converges (under
stabilizability conditions) to the fixed point of the **discrete algebraic
Riccati equation**, giving a stationary gain $K$ — the infinite-horizon LQR
controller.

### Linearization

Nonlinear dynamics $s_{t+1} = f(s_t, a_t)$ are handled by Taylor-expanding
around an operating point $(\bar{s}, \bar{a})$ (e.g. hover, or a reference
trajectory):

$$
s_{t+1} \approx f(\bar{s}, \bar{a})
+ \nabla_s f(\bar{s},\bar{a})^\top (s_t - \bar{s})
+ \nabla_a f(\bar{s},\bar{a})^\top (a_t - \bar{a}),
$$

which is linear in the deviation variables — then apply LQR. Iterating this
around successively better trajectories gives iLQR/DDP, the workhorse of
trajectory optimization.

## 4.4 The demo

[`lqr.py`](../src/lqr.py) solves a **double integrator** — a unit mass on a
line, state $(x, \dot{x})$, control = force, discretized dynamics

$$
A = \begin{pmatrix} 1 & \Delta t \\ 0 & 1 \end{pmatrix}, \qquad
B = \begin{pmatrix} 0 \\ \Delta t \end{pmatrix}
$$

— computing the finite-horizon gains via the Riccati recursion and rolling out
the closed loop from an offset initial state. The printed trajectory shows the
state driven smoothly to the origin, and the early-horizon gains converging to
the stationary (algebraic-Riccati) solution.
