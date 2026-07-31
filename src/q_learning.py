"""Tabular Q-learning with epsilon-greedy exploration (notes/03).

Learns Q* from sampled transitions only -- the agent never touches the
transition matrix. Verified against the exact optimal policy computed by
value iteration on the same gridworld.
"""

import numpy as np

from .gridworld import Gridworld
from .value_iteration import value_iteration


def q_learning(
    env,
    n_episodes=8000,
    alpha=0.1,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay=0.999,
    max_steps=200,
    seed=0,
):
    """Returns (Q, per-episode returns)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    eps = eps_start
    returns = []
    for _ in range(n_episodes):
        s, total, discount = env.start, 0.0, 1.0
        for _ in range(max_steps):
            if rng.random() < eps:
                a = rng.integers(env.n_actions)
            else:
                a = int(Q[s].argmax())
            s2, r, done = env.step(s, a, rng)
            target = r if done else r + env.gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            total += discount * r
            discount *= env.gamma
            s = s2
            if done:
                break
        eps = max(eps_end, eps * eps_decay)
        returns.append(total)
    return Q, returns


if __name__ == "__main__":
    env = Gridworld(living_reward=-0.02, gamma=0.99)
    Q, returns = q_learning(env)

    early = np.mean(returns[:200])
    late = np.mean(returns[-200:])
    print(f"mean return, first 200 episodes: {early:+.3f}")
    print(f"mean return, last 200 episodes:  {late:+.3f}")

    learned = Q.argmax(axis=1)
    print("\nlearned greedy policy:")
    print(env.render_policy(learned))

    # Compare with the exact optimal policy on non-terminal states that the
    # learned policy actually visits often; require agreement on the start
    # region (states along the optimal route from S).
    _, pi_star, _ = value_iteration(env.P, env.R, env.gamma, env.terminal)
    route = [env.index[c] for c in [(2, 0), (1, 0), (0, 0), (0, 1), (0, 2)]]
    agree = sum(learned[s] == pi_star[s] for s in route)
    print(f"\nagreement with pi* along the optimal route: {agree}/{len(route)}")

    assert late > early, "learning should improve returns"
    assert late > 0.5, "should reliably reach the +1 exit"
    assert agree == len(route), "greedy policy should match pi* on the route"
    print("all checks passed")
