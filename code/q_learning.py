"""Tabular Q-learning on the gridworld.

Model-free: learns Q* purely from sampled transitions using the off-policy
update

    Q(s,a) := Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]

behaving epsilon-greedily with annealed epsilon. Step sizes follow the
Robbins-Monro conditions per state-action pair, alpha = 1/N(s,a)^0.85, so
estimates keep sharpening as visits accumulate.

Two refinements the plain algorithm needs on this gridworld:

- **Exploring starts.** The greedy path from the start never passes the
  states beside the trap, so under epsilon-greedy alone they are starved
  of visits and their Q-values stay noisy. Starting each episode from a
  uniformly random non-terminal state fixes the coverage problem.
- **Near-ties.** Those same states have almost-tied optimal actions — at
  (1,2) "up" beats "left" by only ~0.0006 in true Q-value. Resolving a
  tie that fine from noisy samples can take astronomically many visits,
  so the learned action there may still differ from the exact planner's.
  What matters is the value of the resulting policy, so after learning we
  evaluate the greedy policy exactly with the model and report its loss
  against V* — it should be tiny. See notes/03-model-free-methods.md.
"""

import numpy as np

from gridworld import ACTIONS, Gridworld


def q_learning(
    env,
    gamma=0.99,
    episodes=50000,
    eps_start=1.0,
    eps_end=0.1,
    max_steps=200,
    seed=0,
):
    rng = np.random.default_rng(seed)
    Q = {s: np.zeros(env.n_actions) for s in env.states}
    visits = {s: np.zeros(env.n_actions) for s in env.states}

    for ep in range(episodes):
        eps = eps_start + (eps_end - eps_start) * ep / episodes
        s = env.reset(env.random_nonterminal_state())
        for _ in range(max_steps):
            if rng.random() < eps:
                a = rng.integers(env.n_actions)
            else:
                a = int(np.argmax(Q[s]))
            s2, r, done = env.step(ACTIONS[a])
            visits[s][a] += 1
            alpha = 1.0 / visits[s][a] ** 0.85
            target = r if done else r + gamma * np.max(Q[s2])
            Q[s][a] += alpha * (target - Q[s][a])
            s = s2
            if done:
                break
    return Q


if __name__ == "__main__":
    from policy_iteration import evaluate_policy
    from value_iteration import value_iteration

    env = Gridworld(seed=0)
    Q = q_learning(env)

    V = {s: (env.reward(s) if env.is_terminal(s) else float(np.max(Q[s])))
         for s in env.states}
    policy = {
        s: ACTIONS[int(np.argmax(Q[s]))]
        for s in env.states
        if not env.is_terminal(s)
    }

    print("Learned values (max_a Q):")
    print(env.render_values(V))
    print("\nLearned greedy policy:")
    print(env.render_policy(policy))

    # How good is the learned policy really? Evaluate it exactly with the
    # model and compare against the optimal value function.
    V_star, _ = value_iteration(env, gamma=0.99)
    V_pi = evaluate_policy(env, policy, gamma=0.99)
    worst_gap = max(V_star[s] - V_pi[s] for s in env.states)
    print(f"\nWorst-state value loss vs. optimal: {worst_gap:.4f}")
