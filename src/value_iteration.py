"""Value iteration for finite MDPs (CS229 RL lecture, notes/02).

Repeats the synchronous Bellman backup

    V(s) := R(s) + gamma * max_a sum_{s'} P_sa(s') V(s')

until successive iterates differ by less than `tol` in the max norm, then
extracts the greedy policy. The backup is one vectorized NumPy expression:
`P @ V` has shape (S, A), and the max over actions collapses it back to (S,).
"""

import numpy as np

from .gridworld import GridWorld


def value_iteration(P, R, gamma, tol=1e-10, max_iters=10_000):
    """Returns (V*, greedy policy, iterations)."""
    n_states = P.shape[0]
    V = np.zeros(n_states)
    for it in range(1, max_iters + 1):
        V_new = R + gamma * (P @ V).max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    policy = np.argmax(P @ V, axis=1)
    return V, policy, it


def main():
    mdp = GridWorld(gamma=0.95)
    V, policy, iters = value_iteration(mdp.P, mdp.R, mdp.gamma)
    print(f"Value iteration converged in {iters} sweeps (gamma={mdp.gamma}).\n")
    print(mdp.render_values(V, title="Optimal values V*"))
    print()
    print(mdp.render_policy(policy, title="Optimal policy"))


if __name__ == "__main__":
    main()
