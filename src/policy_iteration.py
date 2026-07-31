"""Policy iteration (notes/02).

Alternates exact policy evaluation -- solving the linear system
    (I - gamma * P_pi) V = R
-- with greedy policy improvement, terminating when the policy is stable.
"""

import numpy as np

from .gridworld import Gridworld
from .value_iteration import value_iteration


def evaluate_policy(P, R, gamma, policy, cont):
    """Exact V^pi via the linear Bellman system."""
    n = P.shape[0]
    P_pi = P[np.arange(n), policy]  # (n, n) transition matrix under pi
    A = np.eye(n) - gamma * cont[:, None] * P_pi
    return np.linalg.solve(A, R)


def policy_iteration(P, R, gamma, terminal=None, max_iter=100):
    """Returns (V, policy, number of improvement rounds)."""
    n_states, n_actions, _ = P.shape
    cont = np.ones(n_states) if terminal is None else (~terminal).astype(float)
    policy = np.zeros(n_states, dtype=int)
    for it in range(1, max_iter + 1):
        V = evaluate_policy(P, R, gamma, policy, cont)
        Q = R[:, None] + gamma * cont[:, None] * (P @ V)
        new_policy = Q.argmax(axis=1)
        if np.array_equal(new_policy, policy):
            return V, policy, it
        policy = new_policy
    return V, policy, max_iter


if __name__ == "__main__":
    env = Gridworld(living_reward=-0.02, gamma=0.99)
    V_pi, pi, rounds = policy_iteration(env.P, env.R, env.gamma, env.terminal)
    print(f"policy iteration converged in {rounds} improvement rounds")
    print("\noptimal policy:")
    print(env.render_policy(pi))

    # Must agree with value iteration on both values and greedy actions
    # (up to ties in the argmax, which this layout doesn't have).
    V_vi, pi_vi, _ = value_iteration(env.P, env.R, env.gamma, env.terminal)
    assert np.abs(V_pi - V_vi).max() < 1e-6, "V^pi != V* from value iteration"
    assert np.array_equal(pi, pi_vi), "policies disagree"
    assert rounds <= 10, "policy iteration should converge in a handful of rounds"
    print(f"\nmatches value iteration (max |dV| = {np.abs(V_pi - V_vi).max():.2e})")
    print("all checks passed")
