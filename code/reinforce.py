"""REINFORCE (Monte Carlo policy gradient) on the gridworld.

Tabular softmax policy pi(a|s) ∝ exp(theta[s, a]). For each episode, compute
reward-to-go returns G_t and update

    theta[s_t] += alpha * (grad log pi(a_t|s_t)) * (G_t - baseline(s_t))

where grad log pi for a softmax is (onehot(a_t) - pi(.|s_t)) and the
baseline is a running average of returns per state. See
notes/04-policy-gradient.md.
"""

import numpy as np

from gridworld import ACTIONS, Gridworld


def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def run_episode(env, theta, rng, max_steps=100):
    """Sample one episode; returns lists of (state, action, reward)."""
    s = env.reset()
    traj = []
    for _ in range(max_steps):
        probs = softmax(theta[env.state_index[s]])
        a = rng.choice(env.n_actions, p=probs)
        s2, r, done = env.step(ACTIONS[a])
        traj.append((s, a, r))
        s = s2
        if done:
            break
    return traj


def reinforce(env, gamma=0.99, episodes=8000, alpha=0.1, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros((env.n_states, env.n_actions))
    baseline = np.zeros(env.n_states)
    baseline_count = np.zeros(env.n_states)
    returns_log = []

    for _ in range(episodes):
        traj = run_episode(env, theta, rng)

        # Reward-to-go returns.
        G = 0.0
        returns = np.zeros(len(traj))
        for t in range(len(traj) - 1, -1, -1):
            G = traj[t][2] + gamma * G
            returns[t] = G
        returns_log.append(returns[0])

        for (s, a, _), G_t in zip(traj, returns):
            i = env.state_index[s]
            # Running-average baseline per state.
            baseline_count[i] += 1
            baseline[i] += (G_t - baseline[i]) / baseline_count[i]
            advantage = G_t - baseline[i]

            probs = softmax(theta[i])
            grad_log = -probs
            grad_log[a] += 1.0
            theta[i] += alpha * advantage * grad_log

    return theta, returns_log


if __name__ == "__main__":
    env = Gridworld(seed=0)
    theta, returns_log = reinforce(env)

    policy = {
        s: ACTIONS[int(np.argmax(theta[env.state_index[s]]))]
        for s in env.states
        if not env.is_terminal(s)
    }

    chunk = len(returns_log) // 8
    print("Average episode return over training:")
    for i in range(0, len(returns_log), chunk):
        window = returns_log[i : i + chunk]
        print(f"  episodes {i:5d}-{i + len(window) - 1:5d}: {np.mean(window):+.3f}")

    print("\nLearned policy (argmax of softmax logits):")
    print(env.render_policy(policy))
