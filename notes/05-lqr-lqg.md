# 5. Linear Quadratic Regulation (LQR) and LQG

*CS229 reference: lecture notes "LQR, DDP and LQG."*

One special continuous-state MDP can be solved **exactly**: linear dynamics
with quadratic costs. It is the workhorse of classical control and the local
approximation inside many modern methods (iLQR/DDP).

## Finite-horizon setting

We now use a finite horizon $T$ (no discount), time-dependent dynamics
allowed, and we *minimize cost* (equivalently maximize negative reward):

$$s_{t+1} = A_t s_t + B_t a_t + w_t, \qquad w_t \sim \mathcal{N}(0, \Sigma_w)$$

$$\text{cost} = \mathbb{E}\left[ \sum_{t=0}^{T-1} \left( s_t^\top U_t s_t + a_t^\top W_t a_t \right) + s_T^\top U_T s_T \right]$$

with $U_t \succeq 0$, $W_t \succ 0$ (so cost penalizes being away from the
origin and using large controls). With a finite horizon the optimal policy
is **time-dependent**: $\pi_t^*$.

## Dynamic programming solution

Work **backwards from time $T$**. Claim: the optimal cost-to-go is quadratic,
$V_t(s) = s^\top \Phi_t s + \Psi_t$, maintained by backward induction.

- **Base case:** $\Phi_T = U_T$, $\Psi_T = 0$.
- **Backward step:** given $\Phi_{t+1}, \Psi_{t+1}$, minimizing over $a_t$
  (a quadratic in $a_t$ — set the gradient to zero) yields the
  **discrete-time Riccati equation**

$$\Phi_t = U_t + A_t^\top \Phi_{t+1} A_t - A_t^\top \Phi_{t+1} B_t \left( W_t + B_t^\top \Phi_{t+1} B_t \right)^{-1} B_t^\top \Phi_{t+1} A_t$$

$$\Psi_t = \Psi_{t+1} + \operatorname{tr}\!\left( \Sigma_w \Phi_{t+1} \right)$$

  and the optimal action is **linear state feedback**:

$$a_t^* = -L_t s_t, \qquad L_t = \left( W_t + B_t^\top \Phi_{t+1} B_t \right)^{-1} B_t^\top \Phi_{t+1} A_t$$

## Three facts worth memorizing

1. **The optimal policy is linear in the state** — no function approximation
   needed; the "value table" is just the matrix $\Phi_t$.
2. **The noise does not change the policy.** $\Sigma_w$ enters only
   $\Psi_t$ (the constant term), not $\Phi_t$ or $L_t$: the optimal
   controller for the stochastic system is the same as for the
   deterministic one. This foreshadows certainty equivalence.
3. **Nonlinear systems are handled by linearizing** around a trajectory or
   operating point ($s_{t+1} \approx f(\bar{s}, \bar{a}) + \nabla_s f \cdot (s_t - \bar{s}) + \nabla_a f \cdot (a_t - \bar{a})$),
   then applying LQR — iterated, this is **iLQR/DDP**.

## LQG: partial observability and the Kalman filter

Now suppose we cannot see $s_t$ directly, only noisy observations

$$y_t = C s_t + v_t, \qquad v_t \sim \mathcal{N}(0, \Sigma_v).$$

This is a linear-quadratic-**Gaussian** (LQG) problem. The solution
beautifully decomposes (**separation principle**):

1. **Estimate the state** with the **Kalman filter**, which maintains the
   posterior $s_t \mid y_1, \dots, y_t \sim \mathcal{N}(s_{t|t}, \Sigma_{t|t})$
   via a predict/update recursion:
   - *Predict:* $s_{t+1|t} = A s_{t|t}$, $\;\Sigma_{t+1|t} = A \Sigma_{t|t} A^\top + \Sigma_w$
   - *Update:* with Kalman gain
     $K_t = \Sigma_{t+1|t} C^\top \left( C \Sigma_{t+1|t} C^\top + \Sigma_v \right)^{-1}$,
     $$s_{t+1|t+1} = s_{t+1|t} + K_t\, (y_{t+1} - C\, s_{t+1|t}), \qquad \Sigma_{t+1|t+1} = (I - K_t C)\, \Sigma_{t+1|t}$$
2. **Act as if the estimate were the truth:** $a_t = -L_t\, s_{t|t}$, with
   $L_t$ the *same* gain matrix computed by LQR ignoring observation noise.

Estimation and control can be designed independently — a rare and elegant
property that does **not** hold for general nonlinear/non-Gaussian problems.

(The Kalman filter reappears in the Time-series-Analysis repo as the
inference engine for linear-Gaussian state space models — same equations,
different application.)

## Checklist

- [ ] I can set up the LQR problem and derive the backward recursion base case.
- [ ] I can explain why $a_t^*$ is linear in $s_t$ (where the quadratic-in-$a$ minimization happens).
- [ ] I can state why noise doesn't affect the optimal gains.
- [ ] I can write the Kalman predict and update steps and state the separation principle.
