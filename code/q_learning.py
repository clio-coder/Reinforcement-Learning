"""Tabular Q-learning with epsilon-greedy exploration (note 03).

Learns from sampled transitions only -- never touches the transition
matrix -- and is checked against the exact answer from value iteration.
"""

import numpy as np

from gridworld import (GAMMA, N_ACTIONS, N_STATES, TERMINAL, Gridworld,
                       build_model, render_policy)
from value_iteration import value_iteration


def q_learning(env, episodes=20000, alpha=0.1, eps_start=1.0, eps_end=0.1, seed=0):
    rng = np.random.default_rng(seed)
    # Optimistic initialization: starting Q above any achievable value makes
    # the greedy policy itself try untested actions until they are disproven.
    Q = np.ones((N_STATES, N_ACTIONS))
    returns = []
    for ep in range(episodes):
        # Linear epsilon decay: explore early, exploit late.
        eps = eps_start + (eps_end - eps_start) * ep / episodes
        s = env.reset()
        total, discount = 0.0, 1.0
        for _ in range(200):  # step cap so a bad policy can't loop forever
            if rng.random() < eps:
                a = rng.integers(N_ACTIONS)
            else:
                a = int(Q[s].argmax())
            s2, r, done = env.step(a)
            target = r if done else r + GAMMA * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            total += discount * r
            discount *= GAMMA
            s = s2
            if done:
                break
        returns.append(total)
    return Q, np.array(returns)


if __name__ == "__main__":
    env = Gridworld(seed=1)
    Q, returns = q_learning(env)

    P, R = build_model()
    V_star, pi_star, _ = value_iteration(P, R)

    # Compare the learned greedy values with the exact optimal values.
    # Q here stores value-after-acting, so V(s) ~ R-free max_a Q(s,a) for
    # non-terminals; align by comparing against V*(s) - R(s) scaled form:
    V_learned = Q.max(axis=1)
    nonterminal = [s for s in range(N_STATES) if s not in TERMINAL]
    # V*(s) = R(s) + gamma * E[V*(s')]; Q(s,a) estimates E[r + gamma max Q].
    # Our Q's target uses reward on *entering* s', i.e. Q(s,a) ~ V*(s) - R(s).
    gap = max(abs(V_learned[s] - (V_star[s] - R[s])) for s in nonterminal)

    print("Learned greedy policy:")
    print(render_policy(Q.argmax(axis=1)))
    print("\nOptimal policy from value iteration:")
    print(render_policy(pi_star))

    agree = sum(Q[s].argmax() == pi_star[s] for s in nonterminal)
    print(f"\nPolicy agreement on non-terminal states: {agree}/{len(nonterminal)}")
    print(f"Max value gap vs exact V*: {gap:.3f}")
    print(f"Avg return, first 500 episodes:  {returns[:500].mean():+.3f}")
    print(f"Avg return, last 500 episodes:   {returns[-500:].mean():+.3f}")
    assert returns[-500:].mean() > returns[:500].mean(), "no learning progress?"
    assert agree >= len(nonterminal) - 1, "learned policy far from optimal"
    print("OK: Q-learning recovered (nearly) the optimal policy from samples alone.")
