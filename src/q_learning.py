"""Tabular Q-learning and SARSA on the CS229 Gridworld.

Both learn from sampled transitions only (no access to env.P), using an
epsilon-greedy behavior policy with decaying epsilon. The learned greedy
policies are compared against the exact optimum from value iteration.

Run:  python src/q_learning.py
"""

from __future__ import annotations

import numpy as np

from dynamic_programming import q_from_v, value_iteration
from gridworld import Gridworld


def epsilon_greedy(Q_row: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(len(Q_row)))
    # Break ties randomly so early training doesn't lock onto action 0.
    best = np.flatnonzero(Q_row == Q_row.max())
    return int(rng.choice(best))


def train(env: Gridworld, algorithm: str, episodes: int = 20000,
          alpha: float = 0.1, eps_start: float = 1.0, eps_final: float = 0.05,
          seed: int = 0) -> np.ndarray:
    """Train tabular SARSA or Q-learning; returns the learned Q table."""
    assert algorithm in ("sarsa", "q-learning")
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    decay_span = episodes * 0.8  # anneal epsilon over the first 80% of training

    for ep in range(episodes):
        eps = eps_start + (eps_final - eps_start) * min(1.0, ep / decay_span)
        s = env.start
        i = env.state_index(s)
        a = epsilon_greedy(Q[i], eps, rng)
        for _ in range(200):  # step cap; episodes normally end far sooner
            s2, r, done = env.step(s, a, rng)
            j = env.state_index(s2)
            if done:
                target = r
            elif algorithm == "sarsa":
                a2 = epsilon_greedy(Q[j], eps, rng)
                target = r + env.gamma * Q[j, a2]
            else:
                target = r + env.gamma * Q[j].max()
            Q[i, a] += alpha * (target - Q[i, a])
            if done:
                break
            s, i = s2, j
            a = a2 if algorithm == "sarsa" else epsilon_greedy(Q[i], eps, rng)
    return Q


def evaluate_greedy(env: Gridworld, Q: np.ndarray, episodes: int = 2000,
                    seed: int = 1) -> float:
    """Average discounted return of the greedy policy w.r.t. Q."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(episodes):
        s, discount, ret = env.start, 1.0, 0.0
        for _ in range(200):
            a = int(Q[env.state_index(s)].argmax())
            s, r, done = env.step(s, a, rng)
            ret += discount * r
            discount *= env.gamma
            if done:
                break
        total += ret
    return total / episodes


if __name__ == "__main__":
    env = Gridworld()
    V_star, pi_star, _ = value_iteration(env)
    Q_star = q_from_v(env, V_star)

    print("Optimal policy (value iteration):")
    print(env.render_policy(pi_star))
    print(f"optimal expected return from start: {V_star[env.state_index(env.start)]:.3f}\n")

    for algo in ("q-learning", "sarsa"):
        Q = train(env, algo)
        ret = evaluate_greedy(env, Q)
        print(f"{algo}: avg greedy return {ret:.3f}")
        print(env.render_policy(Q.argmax(axis=1)))
        print()
