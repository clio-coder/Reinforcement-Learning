# 5. LQR, DDP, and LQG

One special continuous-state MDP is solvable **exactly and efficiently**:
linear dynamics with quadratic cost. It is the workhorse of classical
control and the local building block for nonlinear methods.

## 5.1 Finite-horizon setting

Work with a horizon $T$ and time-varying quantities; the objective is

$$\max \; \mathbb{E}\left[\sum_{t=0}^{T} R^{(t)}(s_t, a_t)\right]$$

with no discount (the finite sum is already finite). Two changes from before:
rewards may depend on $(s, a)$, and the optimal policy is generally
**non-stationary** — it depends on $t$, since the value of a state depends
on how much time remains.

Dynamic programming applies backward in time:

1. $V_T^*(s) = \max_a R^{(T)}(s, a)$.
2. For $t < T$:
   $$V_t^*(s) = \max_a \; R^{(t)}(s,a) +
   \mathbb{E}_{s' \sim P^{(t)}_{sa}}\left[V^*_{t+1}(s')\right].$$

## 5.2 LQR: linear dynamics, quadratic reward

Assume
$$s_{t+1} = A_t s_t + B_t a_t + w_t, \qquad w_t \sim \mathcal N(0, \Sigma_w),$$
$$R^{(t)}(s_t, a_t) = -\left(s_t^\top U_t s_t + a_t^\top W_t a_t\right),
\qquad U_t \succeq 0,\; W_t \succ 0,$$

i.e. quadratic *cost* penalizing deviation from the origin (put the target
state at the origin by a change of variables).

**Result (backward Riccati recursion).** The optimal value function is
quadratic, $V_t^*(s) = s^\top \Phi_t s + \Psi_t$, and the optimal policy is
**linear** in the state:

$$a_t = L_t s_t,\qquad
L_t = -\left(B_t^\top \Phi_{t+1} B_t + W_t\right)^{-1} B_t^\top \Phi_{t+1} A_t,$$

with $\Phi_t$ computed backward from $\Phi_T = -U_T$, $\Psi_T = 0$ via the
**discrete Riccati equation**

$$\Phi_t = A_t^\top\left(\Phi_{t+1} - \Phi_{t+1} B_t \left(B_t^\top
\Phi_{t+1} B_t + W_t\right)^{-1} B_t^\top \Phi_{t+1}\right) A_t - U_t,$$
$$\Psi_t = \Psi_{t+1} - \mathrm{tr}\!\left(\Sigma_w \Phi_{t+1}\right).$$

Remarkable facts:

- The optimal **policy does not depend on the noise** $\Sigma_w$ — noise
  shifts $\Psi_t$ (the achievable value) but not $L_t$. With linear
  dynamics and quadratic cost, certainty equivalence holds.
- Computation is $O(T \cdot d^3)$ — no discretization, no sampling.

## 5.3 Nonlinear systems: linearize

For nonlinear dynamics $s_{t+1} = f(s_t, a_t)$, Taylor-expand around an
operating point $(\bar s, \bar a)$:

$$s_{t+1} \approx f(\bar s, \bar a) + \nabla_s f \cdot (s_t - \bar s)
+ \nabla_a f \cdot (a_t - \bar a),$$

which is linear in the deviations. Valid if the system stays near the
operating point (e.g. inverted pendulum near upright).

**Differential dynamic programming (DDP)** iterates this idea along a whole
trajectory:

1. Nominal trajectory: roll out the current controller through the
   simulator to get $(\bar s_0, \bar a_0), \dots, (\bar s_T, \bar a_T)$.
2. Linearize $f$ (and quadratize the cost) around each $(\bar s_t, \bar a_t)$
   — a *time-varying* LQR problem.
3. Solve it with the Riccati recursion → new controller.
4. Repeat: each iteration re-centers the approximation on a better
   trajectory.

## 5.4 LQG: partial observability and the Kalman filter

Often we observe only $y_t = C s_t + v_t$, $v_t \sim \mathcal N(0, \Sigma_v)$,
not $s_t$ itself. The **Kalman filter** maintains the posterior
$s_t \mid y_1,\dots,y_t \sim \mathcal N(s_{t|t}, \Sigma_{t|t})$ with a
two-step recursion (all Gaussian algebra, no densities ever written out):

- **Predict**: $s_{t+1|t} = A\, s_{t|t}$, 
  $\Sigma_{t+1|t} = A \Sigma_{t|t} A^\top + \Sigma_w$.
- **Update**: with gain
  $K_t = \Sigma_{t+1|t} C^\top (C \Sigma_{t+1|t} C^\top + \Sigma_v)^{-1}$,
  $$s_{t+1|t+1} = s_{t+1|t} + K_t\,(y_{t+1} - C s_{t+1|t}), \qquad
  \Sigma_{t+1|t+1} = (I - K_t C)\,\Sigma_{t+1|t}.$$

**LQG = Kalman filter + LQR**, glued by the **separation principle**:
the optimal controller for the partially observed linear-quadratic problem
is $a_t = L_t\, s_{t|t}$ — design the estimator and the controller
independently, then feed the state *estimate* into the LQR gains. This clean
decoupling is special to the linear-Gaussian setting; it fails for general
POMDPs.

## 5.5 Takeaway

LQR is the one continuous control problem we can solve in closed form. Its
value is mostly as a *local* tool: linearize a hard nonlinear problem around
where you are (DDP), or handle noise and partial observation in the
linear-Gaussian regime (LQG).
