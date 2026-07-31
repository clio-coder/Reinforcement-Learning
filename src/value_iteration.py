"""Value iteration (notes/02).

Iterates the Bellman optimality backup
    V(s) <- R(s) + gamma * max_a sum_s' P[s,a,s'] V(s')
until the max-norm change falls below tol. Terminal states are absorbing
with self-loops, so discounting keeps their value at R(s)/(1-gamma); to
report the conventional "episode ends at the terminal state" values we set
gamma's continuation to zero at terminals via a continuation mask.
"""

import numpy as np

from .gridworld import Gridworld


def value_iteration(P, R, gamma, terminal=None, tol=1e-8, max_iter=10_000):
    """Returns (V, policy, history of max-norm deltas)."""
    n_states, n_actions, _ = P.shape
    cont = np.ones(n_states) if terminal is None else (~terminal).astype(float)
    V = np.zeros(n_states)
    deltas = []
    for _ in range(max_iter):
        # Q[s,a] = R[s] + gamma * cont[s] * sum_s' P[s,a,s'] V[s']
        Q = R[:, None] + gamma * cont[:, None] * (P @ V)
        V_new = Q.max(axis=1)
        delta = np.abs(V_new - V).max()
        deltas.append(delta)
        V = V_new
        if delta < tol:
            break
    policy = (R[:, None] + gamma * cont[:, None] * (P @ V)).argmax(axis=1)
    return V, policy, deltas


if __name__ == "__main__":
    env = Gridworld(living_reward=-0.02, gamma=0.99)
    V, policy, deltas = value_iteration(
        env.P, env.R, env.gamma, terminal=env.terminal
    )
    print(f"converged in {len(deltas)} sweeps (final delta {deltas[-1]:.2e})")
    print("\noptimal values:")
    print(env.render_values(V))
    print("\noptimal policy:")
    print(env.render_policy(policy))

    # Sanity checks: geometric convergence and the known optimal route.
    assert len(deltas) < 3000
    assert deltas[-1] < 1e-8
    # From the start the optimal first move in this layout is North.
    assert env.render_policy(policy).splitlines()[2][0] == "^"
    # Value near the +1 exit should be close to 1.
    assert V[env.index[(0, 2)]] > 0.8
    print("\nall checks passed")
