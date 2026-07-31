"""Value iteration on the gridworld.

Repeatedly applies the Bellman optimality backup

    V(s) := R(s) + gamma * max_a sum_s' P(s'|s,a) V(s')

until the max-norm change is below a tolerance, then extracts the greedy
policy. See notes/01-mdps.md.
"""

from gridworld import ACTIONS, Gridworld


def value_iteration(env, gamma=0.99, tol=1e-8):
    V = {s: 0.0 for s in env.states}
    sweeps = 0
    while True:
        sweeps += 1
        delta = 0.0
        new_V = {}
        for s in env.states:
            if env.is_terminal(s):
                new_V[s] = env.reward(s)
            else:
                best = max(
                    sum(p * V[s2] for s2, p in env.transitions(s, a).items())
                    for a in ACTIONS
                )
                new_V[s] = env.reward(s) + gamma * best
            delta = max(delta, abs(new_V[s] - V[s]))
        V = new_V
        if delta < tol:
            return V, sweeps


def greedy_policy(env, V):
    policy = {}
    for s in env.states:
        if env.is_terminal(s):
            continue
        policy[s] = max(
            ACTIONS,
            key=lambda a: sum(p * V[s2] for s2, p in env.transitions(s, a).items()),
        )
    return policy


if __name__ == "__main__":
    env = Gridworld()
    V, sweeps = value_iteration(env)
    policy = greedy_policy(env, V)
    print(f"Converged in {sweeps} sweeps.\n")
    print("Optimal values:")
    print(env.render_values(V))
    print("\nOptimal policy:")
    print(env.render_policy(policy))
