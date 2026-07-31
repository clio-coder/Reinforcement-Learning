"""Policy iteration on the gridworld.

Alternates exact policy evaluation (solving the linear Bellman system
(I - gamma * P_pi) V = R) with greedy policy improvement, until the policy
is stable. See notes/01-mdps.md.
"""

import numpy as np

from gridworld import ACTIONS, Gridworld


def evaluate_policy(env, policy, gamma):
    n = env.n_states
    P = np.zeros((n, n))
    R = np.zeros(n)
    for s in env.states:
        i = env.state_index[s]
        R[i] = env.reward(s)
        if env.is_terminal(s):
            # Terminal value is just its reward: row of zeros in P.
            continue
        for s2, p in env.transitions(s, policy[s]).items():
            P[i, env.state_index[s2]] += p
    V = np.linalg.solve(np.eye(n) - gamma * P, R)
    return {s: V[env.state_index[s]] for s in env.states}


def improve_policy(env, V):
    policy = {}
    for s in env.states:
        if env.is_terminal(s):
            continue
        policy[s] = max(
            ACTIONS,
            key=lambda a: sum(p * V[s2] for s2, p in env.transitions(s, a).items()),
        )
    return policy


def policy_iteration(env, gamma=0.99):
    policy = {s: "up" for s in env.states if not env.is_terminal(s)}
    iterations = 0
    while True:
        iterations += 1
        V = evaluate_policy(env, policy, gamma)
        new_policy = improve_policy(env, V)
        if new_policy == policy:
            return V, policy, iterations
        policy = new_policy


if __name__ == "__main__":
    env = Gridworld()
    V, policy, iterations = policy_iteration(env)
    print(f"Converged in {iterations} iterations.\n")
    print("Optimal values:")
    print(env.render_values(V))
    print("\nOptimal policy:")
    print(env.render_policy(policy))
