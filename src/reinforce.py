"""REINFORCE (Monte-Carlo policy gradient) on the gridworld (CS229, notes/05).

Softmax policy with one tabular parameter per (state, action):

    pi_theta(a|s) = exp(theta[s,a]) / sum_a' exp(theta[s,a'])

For these one-hot features the score function is

    d/dtheta log pi(a|s) = onehot(s,a) - pi_theta(.|s) at row s,

so the per-episode update is a few vector operations. Variance is reduced with
reward-to-go returns and a per-state moving-average baseline. No model, no
value bootstrapping -- gradients come purely from sampled episodes.
"""

import numpy as np

from .gridworld import GridWorld
from .value_iteration import value_iteration


def softmax(x):
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def run_episode(mdp, theta, rng, max_steps=100):
    """Roll out one episode; returns (states, actions, arrival rewards)."""
    s = mdp.start
    states, actions, rewards = [], [], []
    for _ in range(max_steps):
        probs = softmax(theta[s])
        a = rng.choice(mdp.n_actions, p=probs)
        s_next, r, done = mdp.step(s, a, rng)
        states.append(s)
        actions.append(a)
        rewards.append(r)
        if done:
            break
        s = s_next
    return states, actions, rewards


def reinforce(mdp, n_episodes=20_000, lr=0.15, baseline_rate=0.05, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros((mdp.n_states, mdp.n_actions))
    baseline = np.zeros(mdp.n_states)  # per-state moving average of returns
    returns_log = []

    for episode in range(n_episodes):
        states, actions, rewards = run_episode(mdp, theta, rng)

        # Discounted reward-to-go G_t at every step, computed backwards.
        G = 0.0
        rewards_to_go = np.empty(len(rewards))
        for t in range(len(rewards) - 1, -1, -1):
            G = rewards[t] + mdp.gamma * G
            rewards_to_go[t] = G
        returns_log.append(rewards_to_go[0])

        grad = np.zeros_like(theta)
        discount = 1.0
        for s, a, G_t in zip(states, actions, rewards_to_go):
            advantage = G_t - baseline[s]
            baseline[s] += baseline_rate * (G_t - baseline[s])
            score = -softmax(theta[s])
            score[a] += 1.0
            grad[s] += discount * advantage * score
            discount *= mdp.gamma
        theta += lr * grad

    return theta, np.array(returns_log)


def main():
    mdp = GridWorld(gamma=0.95)
    theta, returns = reinforce(mdp)
    policy = np.argmax(theta, axis=1)

    V_star, policy_star, _ = value_iteration(mdp.P, mdp.R, mdp.gamma)
    # Expected optimal return from the start state, in arrival-reward terms:
    # V*(start) counts R(start) at t=0, which the episodic return does not.
    v_opt = (V_star[mdp.start] - mdp.R[mdp.start]) / mdp.gamma

    window = len(returns) // 20
    print("REINFORCE with softmax policy + baseline (20k episodes):\n")
    print(f"{'episodes':>16} {'avg return':>11}")
    for i in range(0, len(returns), window * 4):
        chunk = returns[i:i + window]
        print(f"{i:>7}-{i + len(chunk):<8} {chunk.mean():>11.3f}")
    print(f"{'optimal':>16} {v_opt:>11.3f}  (from value iteration)\n")

    print(mdp.render_policy(policy, title="Greedy policy from learned theta"))
    print()
    print(mdp.render_policy(policy_star, title="Optimal policy (value iteration)"))

    interior = ~mdp.terminal
    interior[mdp.sink] = False
    n_agree = int((policy[interior] == policy_star[interior]).sum())
    print(f"\nPolicy agreement on non-terminal states: {n_agree}/{interior.sum()}")

    # On-policy learning rarely visits states off its own route, so REINFORCE
    # may keep a suboptimal action where the true values are nearly tied.
    # Quantify that: show the exact value gap at any disagreeing state.
    Q_star = mdp.P @ V_star
    for s in np.flatnonzero(interior):
        if policy[s] != policy_star[s]:
            gap = Q_star[s, policy_star[s]] - Q_star[s, policy[s]]
            print(f"  disagreement at state {s}: learned action is "
                  f"suboptimal by only {gap:.4f} in expected value")


if __name__ == "__main__":
    main()
