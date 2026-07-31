"""Policy iteration for finite MDPs (CS229 RL lecture, notes/02).

Alternates exact policy evaluation -- solving the linear Bellman system

    V_pi = (I - gamma * P_pi)^{-1} R

-- with greedy policy improvement, terminating when the policy is stable.
Termination is guaranteed in finitely many iterations because each round
strictly improves the policy and there are finitely many policies.
"""

import numpy as np

from .gridworld import GridWorld
from .value_iteration import value_iteration


def evaluate_policy(P, R, gamma, policy):
    """Exact V^pi via the linear solve (I - gamma * P_pi) V = R."""
    n_states = P.shape[0]
    P_pi = P[np.arange(n_states), policy]  # (S, S) chain induced by pi
    return np.linalg.solve(np.eye(n_states) - gamma * P_pi, R)


def policy_iteration(P, R, gamma):
    """Returns (V*, optimal policy, iterations)."""
    n_states = P.shape[0]
    policy = np.zeros(n_states, dtype=int)
    for it in range(1, 1000):
        V = evaluate_policy(P, R, gamma, policy)
        improved = np.argmax(P @ V, axis=1)
        if np.array_equal(improved, policy):
            break
        policy = improved
    return V, policy, it


def main():
    mdp = GridWorld(gamma=0.95)
    V, policy, iters = policy_iteration(mdp.P, mdp.R, mdp.gamma)
    print(f"Policy iteration converged in {iters} iterations (gamma={mdp.gamma}).\n")
    print(mdp.render_values(V, title="Optimal values V*"))
    print()
    print(mdp.render_policy(policy, title="Optimal policy"))

    V_vi, policy_vi, _ = value_iteration(mdp.P, mdp.R, mdp.gamma)
    agree = np.array_equal(policy[~mdp.terminal], policy_vi[~mdp.terminal])
    print(f"\nMatches value iteration: policy {'YES' if agree else 'NO'}, "
          f"max |V_pi - V_vi| = {np.max(np.abs(V - V_vi)):.2e}")


if __name__ == "__main__":
    main()
