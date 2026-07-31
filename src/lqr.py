"""Finite-horizon LQR via the backward Riccati recursion (notes/05).

Cost convention (minimization):  sum_t  s_t' U s_t + a_t' W a_t
Dynamics:                        s_{t+1} = A s_t + B a_t + w_t

The optimal controller is a_t = L_t s_t with gains computed backward in
time. Demonstrated on a discretized double integrator (position/velocity
point mass with force input), where the controller must drive the state to
the origin.
"""

import numpy as np


def lqr_backward(A, B, U, W, T):
    """Backward Riccati recursion.

    Returns gains L[0..T-1] and cost-to-go matrices Phi[0..T] for
    minimizing sum_{t=0}^{T-1} (s'Us + a'Wa) + s_T' U s_T.
    """
    n = A.shape[0]
    Phi = [None] * (T + 1)
    L = [None] * T
    Phi[T] = U.copy()
    for t in range(T - 1, -1, -1):
        Pn = Phi[t + 1]
        gain_inv = np.linalg.inv(B.T @ Pn @ B + W)
        L[t] = -gain_inv @ B.T @ Pn @ A
        # Riccati update (Joseph-free standard form)
        Phi[t] = U + A.T @ Pn @ A - A.T @ Pn @ B @ gain_inv @ B.T @ Pn @ A
    return L, Phi


def simulate(A, B, L, s0, T, noise_std=0.0, seed=0):
    rng = np.random.default_rng(seed)
    states, actions = [s0], []
    s = s0
    for t in range(T):
        a = L[t] @ s
        s = A @ s + B @ a + noise_std * rng.standard_normal(s0.shape)
        actions.append(a)
        states.append(s)
    return np.array(states), np.array(actions)


if __name__ == "__main__":
    # Double integrator, timestep dt: state (position, velocity), action = force.
    dt = 0.1
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.0], [dt]])
    U = np.diag([1.0, 0.1])   # penalize position error most
    W = np.array([[0.01]])    # cheap control
    T = 100

    L, Phi = lqr_backward(A, B, U, W, T)
    s0 = np.array([5.0, 0.0])  # start 5 units away, at rest

    states, actions = simulate(A, B, L, s0, T)
    print("t=0    state:", np.round(states[0], 3))
    print(f"t={T}  state:", np.round(states[-1], 4))
    print("first gain L_0:", np.round(L[0], 3))

    # Optimal cost from the value function vs. realized cost must agree
    # in the noiseless case.
    realized = sum(
        states[t] @ U @ states[t] + actions[t] @ W @ actions[t] for t in range(T)
    ) + states[T] @ U @ states[T]
    predicted = s0 @ Phi[0] @ s0
    print(f"realized cost {realized:.4f} vs predicted s0'Phi0 s0 {predicted:.4f}")

    assert np.linalg.norm(states[-1]) < 1e-2, "controller should reach the origin"
    assert abs(realized - predicted) / predicted < 1e-6, "Riccati cost mismatch"

    # Certainty equivalence: gains are computed without reference to noise;
    # with noise the same L still stabilizes the system near the origin.
    noisy_states, _ = simulate(A, B, L, s0, T, noise_std=0.05, seed=1)
    assert np.linalg.norm(noisy_states[-1]) < 0.5
    print("all checks passed")
