"""REINFORCE (vanilla policy gradient) with a softmax-linear policy.

Companion to notes/05-policy-gradient-reinforce.md.

Environment: a 10-cell corridor. The agent starts in the middle; the goal
(reward +1, episode ends) is at the right end; falling off the left end
gives -1. Each step costs -0.01. Actions: left / right. Observations are a
one-hot encoding of the cell, so the policy is a per-state softmax over two
actions — enough for the exact likelihood-ratio gradient to be visible in
a few lines of numpy.

Uses both variance-reduction tricks from the notes: reward-to-go and a
mean-return baseline.
"""

import numpy as np

rng = np.random.default_rng(0)

N_CELLS = 10
START = 4
GOAL = N_CELLS - 1
STEP_REWARD = -0.01
GAMMA = 0.99
N_ACTIONS = 2  # 0 = left, 1 = right
MAX_STEPS = 100


def phi(s):
    x = np.zeros(N_CELLS)
    x[s] = 1.0
    return x


def policy_probs(theta, s):
    logits = theta.T @ phi(s)  # (n_actions,)
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()


def run_episode(theta):
    """Roll out one episode; return (states, actions, rewards)."""
    s = START
    states, actions, rewards = [], [], []
    for _ in range(MAX_STEPS):
        p = policy_probs(theta, s)
        a = rng.choice(N_ACTIONS, p=p)
        s_next = s + (1 if a == 1 else -1)
        if s_next < 0:
            r, done, s_next = -1.0, True, 0
        elif s_next == GOAL:
            r, done = 1.0, True
        else:
            r, done = STEP_REWARD, False
        states.append(s)
        actions.append(a)
        rewards.append(r)
        s = s_next
        if done:
            break
    return states, actions, rewards


def grad_log_pi(theta, s, a):
    """d/dtheta log pi_theta(a|s) for the softmax-linear policy."""
    p = policy_probs(theta, s)
    g = np.zeros_like(theta)  # (n_features, n_actions)
    x = phi(s)
    for a2 in range(N_ACTIONS):
        g[:, a2] = x * ((1.0 if a2 == a else 0.0) - p[a2])
    return g


def reinforce(n_iters=150, batch=16, lr=0.5):
    theta = np.zeros((N_CELLS, N_ACTIONS))
    history = []
    for it in range(n_iters):
        episodes = [run_episode(theta) for _ in range(batch)]
        returns = [sum(g * r for g, r in zip(GAMMA ** np.arange(len(rw)), rw))
                   for _, _, rw in episodes]
        baseline = np.mean(returns)  # constant baseline: unbiased, lower variance
        grad = np.zeros_like(theta)
        for states, actions, rewards in episodes:
            # reward-to-go: score a_t only by rewards from t onward
            rtg = np.flip(np.cumsum(np.flip(np.array(rewards) * GAMMA ** np.arange(len(rewards)))))
            for t, (s, a) in enumerate(zip(states, actions)):
                grad += grad_log_pi(theta, s, a) * (rtg[t] - baseline)
        theta += lr * grad / batch
        history.append(np.mean(returns))
        if (it + 1) % 30 == 0:
            print(f"iter {it + 1:4d}   avg return {history[-1]:+.3f}")
    return theta, history


def main():
    theta, history = reinforce()
    early = np.mean(history[:10])
    late = np.mean(history[-10:])
    print(f"\navg return, first 10 iters: {early:+.3f}")
    print(f"avg return, last 10 iters:  {late:+.3f}")

    # The optimal policy is 'always go right'. States left of START are barely
    # visited once the policy improves, so their parameters stay near-uniform;
    # check only the states on the learned path (START..GOAL-1).
    right_prob = np.mean([policy_probs(theta, s)[1] for s in range(START, GOAL)])
    print(f"mean P(right) on path states: {right_prob:.3f}")
    assert late > early, "policy gradient should improve the average return"
    assert late > 0.5, "learned policy should reliably reach the goal"
    assert right_prob > 0.9, "policy should have learned to go right"
    print("OK: REINFORCE learned to walk to the goal")


if __name__ == "__main__":
    main()
