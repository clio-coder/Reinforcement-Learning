"""Value iteration and policy iteration on the gridworld (notes 01-02).

Both algorithms plan in the known model built by gridworld.build_model()
and must produce the same optimal policy and (up to tolerance) the same
optimal values.
"""

import numpy as np

from gridworld import (GAMMA, N_ACTIONS, N_STATES, TERMINAL, build_model,
                       render_policy, render_values)


def _fix_terminals(V, R):
    """Terminal states have value equal to their entry reward, nothing more."""
    for s in TERMINAL:
        V[s] = R[s]


def value_iteration(P, R, gamma=GAMMA, tol=1e-10):
    """Iterate V(s) := R(s) + gamma * max_a sum_s' P[s,a,s'] V(s')."""
    V = np.zeros(N_STATES)
    _fix_terminals(V, R)
    sweeps = 0
    while True:
        # P @ V has shape (states, actions): expected next value per action.
        Q = R[:, None] + gamma * (P @ V)
        V_new = Q.max(axis=1)
        _fix_terminals(V_new, R)
        sweeps += 1
        if np.max(np.abs(V_new - V)) < tol:
            return V_new, Q.argmax(axis=1), sweeps
        V = V_new


def policy_evaluation(policy, P, R, gamma=GAMMA):
    """Solve the linear system V = R + gamma * P_pi V exactly."""
    P_pi = P[np.arange(N_STATES), policy]          # (states, states)
    A = np.eye(N_STATES) - gamma * P_pi
    b = R.copy()
    # Pin terminal values: replace their rows with V(s) = R(s).
    for s in TERMINAL:
        A[s] = 0.0
        A[s, s] = 1.0
        b[s] = R[s]
    return np.linalg.solve(A, b)


def policy_iteration(P, R, gamma=GAMMA):
    policy = np.zeros(N_STATES, dtype=int)
    iterations = 0
    while True:
        V = policy_evaluation(policy, P, R, gamma)
        new_policy = (P @ V).argmax(axis=1)
        iterations += 1
        if np.array_equal(new_policy, policy):
            return V, policy, iterations
        policy = new_policy


if __name__ == "__main__":
    P, R = build_model()

    V_vi, pi_vi, sweeps = value_iteration(P, R)
    print(f"Value iteration converged in {sweeps} sweeps.")
    print("Optimal values:")
    print(render_values(V_vi))
    print("Optimal policy:")
    print(render_policy(pi_vi))

    V_pi, pi_pi, iters = policy_iteration(P, R)
    print(f"\nPolicy iteration converged in {iters} improvement steps.")

    gap = np.max(np.abs(V_vi - V_pi))
    same = all(pi_vi[s] == pi_pi[s] for s in range(N_STATES) if s not in TERMINAL)
    print(f"Max |V_vi - V_pi| = {gap:.2e}; policies agree on non-terminals: {same}")
    assert gap < 1e-6 and same, "the two planners disagree!"
    print("OK: both planners found the same optimal solution.")
