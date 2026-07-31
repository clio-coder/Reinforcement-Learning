"""Finite-horizon LQR via backward Riccati recursion.

Cost formulation (minimize sum of s'Qs + a'Ra): dynamics s_{t+1} = A s + B a.
The value function stays quadratic, V_t(s) = s' Phi_t s, with

    Phi_t = Q + A' Phi_{t+1} A
            - A' Phi_{t+1} B (R + B' Phi_{t+1} B)^{-1} B' Phi_{t+1} A

and optimal linear feedback a_t = L_t s_t,
L_t = -(R + B' Phi_{t+1} B)^{-1} B' Phi_{t+1} A.  See
notes/02-continuous-state-mdps.md.

Demo: a double integrator (position + velocity, force input) steered from
rest at position 5 back to the origin.
"""

import numpy as np


def lqr_finite_horizon(A, B, Q, R, Q_final, T):
    """Return feedback gains [L_0, ..., L_{T-1}] and cost matrices
    [Phi_0, ..., Phi_T]."""
    n = A.shape[0]
    Phi = [None] * (T + 1)
    L = [None] * T
    Phi[T] = Q_final
    for t in range(T - 1, -1, -1):
        P_next = Phi[t + 1]
        gain_inv = np.linalg.inv(R + B.T @ P_next @ B)
        L[t] = -gain_inv @ B.T @ P_next @ A
        Phi[t] = (
            Q
            + A.T @ P_next @ A
            - A.T @ P_next @ B @ gain_inv @ B.T @ P_next @ A
        )
        Phi[t] = 0.5 * (Phi[t] + Phi[t].T)  # keep symmetric
    return L, Phi


def simulate(A, B, L, s0, T):
    states, actions = [s0], []
    s = s0
    for t in range(T):
        a = L[t] @ s
        actions.append(a)
        s = A @ s + B @ a
        states.append(s)
    return np.array(states), np.array(actions)


if __name__ == "__main__":
    dt = 0.1
    # Double integrator: state (position, velocity), action = force.
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.0], [dt]])
    Q = np.diag([1.0, 0.1])
    R = np.array([[0.01]])
    T = 50

    L, Phi = lqr_finite_horizon(A, B, Q, R, Q_final=10 * Q, T=T)
    states, actions = simulate(A, B, L, s0=np.array([5.0, 0.0]), T=T)

    print("First-step feedback gain L_0:", np.round(L[0], 3))
    print("\n  t   position   velocity    action")
    for t in range(0, T + 1, 5):
        a = actions[t][0] if t < T else float("nan")
        print(f"{t:3d}   {states[t][0]:8.3f}   {states[t][1]:8.3f}  {a:8.3f}")

    total_cost = sum(
        s @ Q @ s + a @ R @ a for s, a in zip(states[:-1], actions)
    ) + states[-1] @ (10 * Q) @ states[-1]
    print(f"\nTotal cost: {float(total_cost):.3f}")
    print(f"Final state: position={states[-1][0]:.4f}, velocity={states[-1][1]:.4f}")
