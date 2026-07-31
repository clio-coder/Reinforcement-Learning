"""REINFORCE with a softmax policy and moving-average baseline (notes/06).

Policy: pi_theta(a|s) = softmax(theta[s, :]) -- one logit per (state,
action), i.e. a tabular softmax policy, trained purely from sampled
episodes with the likelihood-ratio gradient
    grad = sum_t gamma^t (G_t - b) * grad log pi(a_t | s_t).

Verified on the gridworld: the learned stochastic policy's greedy
projection should route the agent to the +1 exit and achieve returns close
to the value-iteration optimum.
"""

import numpy as np

from .gridworld import Gridworld
from .value_iteration import value_iteration


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def run_episode(env, theta, rng, max_steps=100):
    """Roll out one episode; returns (states, actions, rewards)."""
    s = env.start
    states, actions, rewards = [], [], []
    for _ in range(max_steps):
        probs = softmax(theta[s])
        a = rng.choice(env.n_actions, p=probs)
        s2, r, done = env.step(s, a, rng)
        states.append(s)
        actions.append(a)
        rewards.append(r)
        s = s2
        if done:
            break
    return states, actions, rewards


def reinforce(env, n_episodes=4000, alpha=0.15, baseline_rate=0.05, seed=0):
    """Returns (theta, per-episode discounted returns)."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((env.n_states, env.n_actions))
    baseline = 0.0
    history = []
    for _ in range(n_episodes):
        states, actions, rewards = run_episode(env, theta, rng)
        T = len(rewards)

        # Discounted reward-to-go G_t for every step.
        G = np.zeros(T)
        running = 0.0
        for t in range(T - 1, -1, -1):
            running = rewards[t] + env.gamma * running
            G[t] = running
        history.append(G[0])

        baseline += baseline_rate * (G[0] - baseline)

        grad = np.zeros_like(theta)
        discount = 1.0
        for t in range(T):
            s, a = states[t], actions[t]
            probs = softmax(theta[s])
            # grad log softmax: e_a - pi(.|s)
            g = -probs
            g[a] += 1.0
            grad[s] += discount * (G[t] - baseline) * g
            discount *= env.gamma
        theta += alpha * grad
    return theta, history


if __name__ == "__main__":
    env = Gridworld(living_reward=-0.02, gamma=0.99)
    theta, history = reinforce(env)

    early = np.mean(history[:200])
    late = np.mean(history[-200:])
    print(f"mean discounted return, first 200 episodes: {early:+.3f}")
    print(f"mean discounted return, last 200 episodes:  {late:+.3f}")

    greedy = theta.argmax(axis=1)
    print("\ngreedy projection of learned policy:")
    print(env.render_policy(greedy))

    V_star, _, _ = value_iteration(env.P, env.R, env.gamma, env.terminal)
    print(f"\nV*(start) = {V_star[env.start]:+.3f}")

    assert late > early, "policy gradient should improve returns"
    assert late > 0.5, "should reliably reach the +1 exit"
    assert late > V_star[env.start] - 0.35, "should approach the optimum"
    print("all checks passed")
