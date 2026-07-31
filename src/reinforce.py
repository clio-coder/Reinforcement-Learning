"""REINFORCE (Monte Carlo policy gradient) on the CS229 Gridworld.

Tabular softmax policy, reward-to-go weighting, and an optional running-mean
baseline. Compare convergence with and without the baseline:

    python src/reinforce.py
    python src/reinforce.py --no-baseline
"""

from __future__ import annotations

import argparse

import numpy as np

from dynamic_programming import value_iteration
from gridworld import Gridworld


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


def run_episode(env: Gridworld, theta: np.ndarray, rng: np.random.Generator,
                max_steps: int = 200):
    """Sample one episode. Returns (state indices, actions, rewards)."""
    states, actions, rewards = [], [], []
    s = env.start
    for _ in range(max_steps):
        i = env.state_index(s)
        a = int(rng.choice(env.n_actions, p=softmax(theta[i])))
        s, r, done = env.step(s, a, rng)
        states.append(i)
        actions.append(a)
        rewards.append(r)
        if done:
            break
    return states, actions, rewards


def reinforce(env: Gridworld, episodes: int = 6000, lr: float = 0.2,
              use_baseline: bool = True, seed: int = 0):
    """Returns (theta, per-episode returns)."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((env.n_states, env.n_actions))
    baseline = 0.0
    history = []

    for _ in range(episodes):
        states, actions, rewards = run_episode(env, theta, rng)

        # Reward-to-go: G_t = r_t + gamma * G_{t+1}.
        G = np.zeros(len(rewards))
        running = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            running = rewards[t] + env.gamma * running
            G[t] = running
        history.append(G[0] if len(G) else 0.0)

        if use_baseline:
            baseline += 0.01 * (history[-1] - baseline)

        grad = np.zeros_like(theta)
        for t, (i, a) in enumerate(zip(states, actions)):
            advantage = G[t] - (baseline if use_baseline else 0.0)
            probs = softmax(theta[i])
            # d/dtheta log pi(a|s): observed one-hot minus expected features.
            grad[i] -= advantage * probs
            grad[i, a] += advantage
        theta += lr * grad
    return theta, np.array(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--episodes", type=int, default=6000)
    args = parser.parse_args()

    env = Gridworld()
    theta, returns = reinforce(env, episodes=args.episodes,
                               use_baseline=not args.no_baseline)

    window = 500
    print(f"REINFORCE ({'no baseline' if args.no_baseline else 'running-mean baseline'})")
    for start in range(0, len(returns), window):
        chunk = returns[start:start + window]
        print(f"  episodes {start:5d}-{start + len(chunk) - 1:5d}: "
              f"avg return {chunk.mean():6.3f}")

    print("\nGreedy projection of learned policy:")
    print(env.render_policy(theta.argmax(axis=1)))

    V_star, pi_star, _ = value_iteration(env)
    print("\nOptimal policy (value iteration):")
    print(env.render_policy(pi_star))
    print(f"\noptimal expected return from start: "
          f"{V_star[env.state_index(env.start)]:.3f}")
