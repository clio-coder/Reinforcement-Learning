"""Value iteration and policy iteration on the CS229 Gridworld.

Both algorithms assume the full MDP model (env.P, env.R) is known.
Run:  python src/dynamic_programming.py
"""

from __future__ import annotations

import numpy as np

from gridworld import Gridworld


def q_from_v(env: Gridworld, V: np.ndarray) -> np.ndarray:
    """Q(s,a) = R(s) + gamma * sum_{s'} P_sa(s') V(s')."""
    return env.R[:, None] + env.gamma * env.P @ V


def value_iteration(env: Gridworld, tol: float = 1e-10):
    """Iterate the Bellman optimality backup until the sweep changes no
    state by more than tol. Returns (V*, greedy policy, #sweeps)."""
    terminal = np.array([env.is_terminal(s) for s in env.states])
    V = np.zeros(env.n_states)
    sweeps = 0
    while True:
        Q = q_from_v(env, V)
        V_new = np.where(terminal, env.R, Q.max(axis=1))
        sweeps += 1
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return V, q_from_v(env, V).argmax(axis=1), sweeps


def policy_evaluation(env: Gridworld, policy: np.ndarray) -> np.ndarray:
    """Solve (I - gamma * P_pi) v = r exactly for the fixed policy."""
    terminal = np.array([env.is_terminal(s) for s in env.states])
    P_pi = env.P[np.arange(env.n_states), policy]
    # Terminal states are absorbing with value R(s): zero out their rows so
    # the linear system pins v(terminal) = R(terminal).
    P_pi = np.where(terminal[:, None], 0.0, P_pi)
    return np.linalg.solve(np.eye(env.n_states) - env.gamma * P_pi, env.R)


def policy_iteration(env: Gridworld):
    """Alternate exact evaluation and greedy improvement until stable."""
    policy = np.zeros(env.n_states, dtype=int)
    iterations = 0
    while True:
        V = policy_evaluation(env, policy)
        improved = q_from_v(env, V).argmax(axis=1)
        iterations += 1
        if np.array_equal(improved, policy):
            return V, policy, iterations
        policy = improved


if __name__ == "__main__":
    env = Gridworld()

    V_vi, pi_vi, sweeps = value_iteration(env)
    print(f"Value iteration converged in {sweeps} sweeps")
    print(env.render_values(V_vi))
    print(env.render_policy(pi_vi))

    V_pi, pi_pi, iters = policy_iteration(env)
    print(f"\nPolicy iteration converged in {iters} iterations")
    print(env.render_policy(pi_pi))

    assert np.allclose(V_vi, V_pi, atol=1e-6), "VI and PI must agree on V*"
    # Policies must agree wherever the action choice is not a tie.
    Q = q_from_v(env, V_vi)
    sorted_q = np.sort(Q, axis=1)
    decisive = (sorted_q[:, -1] - sorted_q[:, -2]) > 1e-9
    nonterminal = ~np.array([env.is_terminal(s) for s in env.states])
    mask = decisive & nonterminal
    assert np.array_equal(pi_vi[mask], pi_pi[mask]), "greedy policies must agree"
    print("\nOK: value iteration and policy iteration agree.")
