"""REINFORCE with a softmax policy and a learned value baseline (note 06).

Policy: pi_theta(a|s) = softmax(theta[s, :]) -- a tabular softmax, i.e.
phi(s) is a one-hot feature vector. Gradient estimator uses reward-to-go
and subtracts a state-value baseline learned by running averages.
"""

import numpy as np

from gridworld import GAMMA, N_ACTIONS, N_STATES, Gridworld, render_policy


def softmax(x):
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def run_episode(env, theta, rng, max_steps=200):
    """Sample one trajectory; return lists of states, actions, rewards."""
    states, actions, rewards = [], [], []
    s = env.reset()
    for _ in range(max_steps):
        probs = softmax(theta[s])
        a = rng.choice(N_ACTIONS, p=probs)
        s2, r, done = env.step(a)
        states.append(s)
        actions.append(a)
        rewards.append(r)
        s = s2
        if done:
            break
    return states, actions, rewards


def reinforce(env, episodes=6000, lr=0.15, baseline_lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros((N_STATES, N_ACTIONS))
    baseline = np.zeros(N_STATES)
    avg_returns = []
    for ep in range(episodes):
        states, actions, rewards = run_episode(env, theta, rng)

        # Discounted reward-to-go G_t for every step of the episode.
        G = np.zeros(len(rewards))
        running = 0.0
        for t in reversed(range(len(rewards))):
            running = rewards[t] + GAMMA * running
            G[t] = running
        avg_returns.append(G[0] if len(G) else 0.0)

        for t, (s, a) in enumerate(zip(states, actions)):
            advantage = G[t] - baseline[s]
            baseline[s] += baseline_lr * advantage
            # Softmax score function: grad log pi(a|s) w.r.t. theta[s, :]
            # is (one_hot(a) - pi(.|s)).
            probs = softmax(theta[s])
            grad_log = -probs
            grad_log[a] += 1.0
            theta[s] += lr * advantage * grad_log
    return theta, np.array(avg_returns)


if __name__ == "__main__":
    env = Gridworld(seed=2)
    theta, returns = reinforce(env)

    print("Greedy policy from the learned softmax parameters:")
    print(render_policy(theta.argmax(axis=1)))

    chunks = np.array_split(returns, 6)
    print("\nAverage return over training (6 equal chunks):")
    for i, ch in enumerate(chunks):
        print(f"  chunk {i + 1}: {ch.mean():+.3f}")
    assert chunks[-1].mean() > chunks[0].mean() + 0.05, "no learning progress?"
    print("OK: policy gradient improved the expected return.")
