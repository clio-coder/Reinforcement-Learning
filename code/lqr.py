"""Finite-horizon discrete-time LQR via the backward Riccati recursion.

Companion to notes/04-lqr-ddp-lqg.md.

System: a double integrator (position + velocity, force input)

    s_{t+1} = A s_t + B a_t + w_t,   w_t ~ N(0, sigma^2 I)

Cost (negative reward): s^T U s + a^T W a. We compute the time-varying
optimal feedback gains L_t and check that the controller drives the state
to the origin from a far-away start, while an uncontrolled system does not.

Convention note: the CS229 notes write the recursion on Phi_t (<= 0) for the
*reward* formulation V_t(s) = s^T Phi_t s + Psi_t. Here we use the equivalent
cost formulation with P_t = -Phi_t >= 0, the form usually seen in control
texts.
"""

import numpy as np

DT = 0.1
A = np.array([[1.0, DT],
              [0.0, 1.0]])
B = np.array([[0.0],
              [DT]])
U = np.diag([1.0, 0.1])   # state cost
W = np.array([[0.01]])    # control cost
T = 100                   # horizon
SIGMA_W = 0.01            # dynamics noise std


def lqr_gains(A, B, U, W, T):
    """Backward Riccati recursion; returns feedback gains L_0..L_{T-1}.

    Cost-to-go is s^T P_t s (+ const); optimal action a_t = -L_t s_t.
    """
    P = U.copy()  # P_T = U (terminal cost)
    gains = []
    for _ in range(T):
        BtPB = B.T @ P @ B
        L = np.linalg.solve(BtPB + W, B.T @ P @ A)
        P = U + A.T @ P @ (A - B @ L)
        gains.append(L)
    return gains[::-1]  # gains[t] is L_t


def rollout(gains, s0, controlled=True, seed=0):
    rng = np.random.default_rng(seed)
    s = s0.copy()
    cost = 0.0
    traj = [s.copy()]
    for t in range(T):
        a = -(gains[t] @ s) if controlled else np.zeros(1)
        cost += float(s @ U @ s + a @ W @ a)
        s = A @ s + B @ a + SIGMA_W * rng.standard_normal(2)
        traj.append(s.copy())
    return np.array(traj), cost


def main():
    gains = lqr_gains(A, B, U, W, T)
    print("first feedback gain  L_0     =", np.array_str(gains[0], precision=3))
    print("mid-horizon gain     L_50    =", np.array_str(gains[50], precision=3))
    print("last gain            L_99    =", np.array_str(gains[-1], precision=3))

    s0 = np.array([5.0, 0.0])  # start far from the origin, at rest
    traj_c, cost_c = rollout(gains, s0, controlled=True)
    traj_u, cost_u = rollout(gains, s0, controlled=False)

    print(f"\nfinal state (controlled):   {np.array_str(traj_c[-1], precision=3)}")
    print(f"final state (uncontrolled): {np.array_str(traj_u[-1], precision=3)}")
    print(f"total cost  (controlled):   {cost_c:10.2f}")
    print(f"total cost  (uncontrolled): {cost_u:10.2f}")

    assert np.linalg.norm(traj_c[-1]) < 0.2, "LQR should drive the state near the origin"
    assert cost_c < cost_u, "LQR should incur less cost than doing nothing"
    print("\nOK: LQR stabilizes the double integrator")


if __name__ == "__main__":
    main()
