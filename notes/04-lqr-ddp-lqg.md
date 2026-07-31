# 4. LQR, DDP and LQG

*CS229 lecture notes — Reinforcement Learning (control section). Implementation: [`code/lqr.py`](../code/lqr.py).*

This note covers the special continuous-control setting where an **exact** solution exists: linear dynamics with quadratic costs. It underpins much of classical control and shows up as a building block (via linearization) for nonlinear problems.

## 4.1 Finite-horizon setting

Changes from the infinite-horizon discounted MDP:

- **Finite horizon $T$:** payoff is $\sum_{t=0}^{T} R(s_t, a_t)$ with **no discount** ($\gamma$ was only needed to make infinite sums finite).
- **Time-dependent everything:** dynamics $P^{(t)}_{sa}$, rewards $R^{(t)}$, and consequently a *non-stationary* policy $\pi^{(t)}(s)$ — the best action depends on how much time remains.
- Value functions become time-indexed: $V_t(s)$ = expected payoff from $s$ at time $t$ to the end.

**Dynamic programming solves it backwards in time:**

$$V^*_T(s) = \max_a R^{(T)}(s, a) \qquad \text{(base case)}$$

$$V^*_t(s) = \max_a \left[ R^{(t)}(s, a) + \mathbb{E}_{s' \sim P^{(t)}_{sa}} V^*_{t+1}(s') \right] \qquad t = T-1, \dots, 0.$$

## 4.2 Linear Quadratic Regulation (LQR)

Assume **linear dynamics** (possibly time-varying, possibly with Gaussian noise)

$$s_{t+1} = A_t s_t + B_t a_t + w_t, \qquad w_t \sim \mathcal{N}(0, \Sigma_w),$$

with $s_t \in \mathbb{R}^n$, $a_t \in \mathbb{R}^d$, and **quadratic cost** (negative reward)

$$R^{(t)}(s_t, a_t) = -\left( s_t^{\top} U_t s_t + a_t^{\top} W_t a_t \right), \qquad U_t \succeq 0, \; W_t \succ 0,$$

which penalizes deviation from the origin and large control inputs (think: keep the pendulum upright, using little torque).

### Solving by backward recursion

Working the DP backwards, the value function stays **quadratic** at every step: $V^*_t(s) = s^{\top} \Phi_t s + \Psi_t$. Substituting into the Bellman backup and maximizing over $a$ (a concave quadratic in $a$) gives the **discrete-time Riccati equation**:

$$\Phi_t = -U_t + A_t^{\top}\left( \Phi_{t+1} - \Phi_{t+1} B_t \left( B_t^{\top} \Phi_{t+1} B_t - W_t \right)^{-1} B_t^{\top} \Phi_{t+1} \right) A_t$$

$$\Psi_t = -\mathrm{tr}(\Sigma_w \Phi_{t+1}) + \Psi_{t+1}$$

with base case $\Phi_T = -U_T$, $\Psi_T = 0$, and the **optimal policy is linear state feedback**:

$$a_t = L_t\, s_t, \qquad L_t = \left( B_t^{\top} \Phi_{t+1} B_t - W_t \right)^{-1} B_t^{\top} \Phi_{t+1} A_t.$$

Three facts worth memorizing:

1. **The optimal policy does not depend on the noise** $\Sigma_w$ — the noise only shifts the value by $\Psi_t$. (This is special to LQR; not true in general.)
2. The optimal controller is **linear in the state** — trivially cheap to execute.
3. $\Phi_t$ can be computed **without** $\Psi_t$; only the Riccati recursion on $\Phi$ matters for control.

### Linearizing nonlinear dynamics

For nonlinear systems $s_{t+1} = F(s_t, a_t)$, take a first-order Taylor expansion around an operating point $(\bar s, \bar a)$ where the system spends most of its time:

$$s_{t+1} \approx F(\bar s, \bar a) + \nabla_s F \cdot (s_t - \bar s) + \nabla_a F \cdot (a_t - \bar a),$$

which is linear in the deviation coordinates — then apply LQR. Valid while the system stays near the operating point.

## 4.3 Differential Dynamic Programming (DDP)

When the task is to follow a *trajectory* (not sit near one point), linearizing once is too crude. DDP iterates:

> 1. Pick a nominal trajectory: roll out the current controller to get $(s^*_0, a^*_0), \dots, (s^*_T, a^*_T)$.
> 2. Linearize the dynamics **around each trajectory point** → time-varying $A_t, B_t$ (and quadratically approximate the cost).
> 3. Solve the resulting time-varying LQR → new controller $a_t = L_t s_t$.
> 4. Use the new controller to roll out a better nominal trajectory; repeat.

Each iteration is a Newton-like step in trajectory space; in practice it converges quickly on smooth control problems (e.g. aerobatic helicopter flight in the CS229 lectures).

## 4.4 LQG: partial observability and the Kalman filter

So far the state was fully observed. In the **partially observable** (POMDP) setting we only see noisy observations

$$y_t = C s_t + v_t, \qquad v_t \sim \mathcal{N}(0, \Sigma_v),$$

e.g. a camera that measures only positions, not velocities. The **Kalman filter** maintains the exact posterior over the state given all observations so far:

$$s_t \mid y_1, \dots, y_t \sim \mathcal{N}\left( s_{t|t}, \Sigma_{t|t} \right),$$

computed by a two-step recursion (predict with the dynamics, update with the new observation) — see the time-series companion repo for the full derivation and an implementation.

**Linear Quadratic Gaussian (LQG) control** combines the two pieces by the **separation principle**:

1. Run a **Kalman filter** to compute the best state estimate $s_{t|t}$.
2. Run **LQR** as if the estimate were the true state: $a_t = L_t\, s_{t|t}$.

Remarkably, this decoupled design — estimate optimally, then control the estimate — is *exactly optimal* for linear-Gaussian systems with quadratic cost.
