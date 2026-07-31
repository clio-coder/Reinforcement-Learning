"""Finite-horizon LQR via the discrete Riccati recursion (CS229, notes/04).

Problem: minimize  sum_t  s_t' Q s_t + a_t' R a_t   subject to
s_{t+1} = A s_t + B a_t (+ noise). Dynamic programming backwards from the
horizon shows the cost-to-go stays quadratic, V_t(s) = s' P_t s + p_t, with

    P_t = Q + A'P_{t+1}A - A'P_{t+1}B (R + B'P_{t+1}B)^{-1} B'P_{t+1}A
    K_t = (R + B'P_{t+1}B)^{-1} B'P_{t+1}A,          a_t = -K_t s_t.

Demo: a double integrator (unit mass on a line; state = [position, velocity],
control = force) steered from rest at x = 5 back to the origin. Additive
Gaussian noise is included in the rollout to illustrate certainty equivalence:
the gains are computed as if the system were deterministic.
"""

import numpy as np


def lqr_riccati(A, B, Q, R, horizon):
    """Backward Riccati recursion. Returns (gains K_0..K_{T-1}, costs P_0..P_T)."""
    n = A.shape[0]
    P = [None] * (horizon + 1)
    K = [None] * horizon
    P[horizon] = Q.copy()
    for t in range(horizon - 1, -1, -1):
        BtP = B.T @ P[t + 1]
        K[t] = np.linalg.solve(R + BtP @ B, BtP @ A)
        P[t] = Q + A.T @ P[t + 1] @ A - A.T @ P[t + 1] @ B @ K[t]
        P[t] = 0.5 * (P[t] + P[t].T)  # keep symmetric against round-off
    return K, P


def stationary_gain(A, B, Q, R, iters=500):
    """Infinite-horizon gain: iterate the Riccati map to its fixed point."""
    P = Q.copy()
    for _ in range(iters):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P = Q + A.T @ P @ A - A.T @ P @ B @ K
        P = 0.5 * (P + P.T)
    return K, P


def main():
    dt = 0.1
    A = np.array([[1.0, dt], [0.0, 1.0]])   # position += velocity * dt
    B = np.array([[0.0], [dt]])             # velocity += force * dt
    Q = np.diag([1.0, 0.1])                 # penalize position error most
    R = np.array([[0.1]])                   # cheap-ish control
    T = 80

    K, P = lqr_riccati(A, B, Q, R, T)
    K_inf, _ = stationary_gain(A, B, Q, R)

    print(f"Double integrator, horizon T={T}, dt={dt}")
    print(f"First-step gain  K_0     = {K[0].ravel()}")
    print(f"Stationary gain  K_inf   = {K_inf.ravel()}")
    print(f"||K_0 - K_inf|| = {np.linalg.norm(K[0] - K_inf):.2e}  "
          "(early gains ~ infinite-horizon solution)\n")

    rng = np.random.default_rng(0)
    s = np.array([5.0, 0.0])
    total_cost = 0.0
    print(f"{'t':>3} {'position':>9} {'velocity':>9} {'control':>9}")
    for t in range(T):
        a = -K[t] @ s
        total_cost += float(s @ Q @ s + a @ R @ a)
        if t % 8 == 0:
            print(f"{t:>3} {s[0]:>9.3f} {s[1]:>9.3f} {a[0]:>9.3f}")
        noise = rng.normal(0.0, 0.01, size=2)
        s = A @ s + B @ a + noise
    total_cost += float(s @ Q @ s)
    print(f"{T:>3} {s[0]:>9.3f} {s[1]:>9.3f} {'--':>9}")
    print(f"\nRealized cost: {total_cost:.2f}; "
          f"predicted noiseless cost s_0' P_0 s_0 = {float(s0_cost(P, 5.0)):.2f}")


def s0_cost(P, x0):
    s0 = np.array([x0, 0.0])
    return s0 @ P[0] @ s0


if __name__ == "__main__":
    main()
