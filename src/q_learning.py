"""Tabular Q-learning on the gridworld (CS229 RL lecture, notes/03).

Model-free: the agent never sees the transition matrix, only sampled
transitions (s, a, r, s'). After each step it applies the TD update

    Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))

with the bootstrap term dropped at terminal states. Behavior is epsilon-greedy
with epsilon annealed over training; the learning rate for each (s,a) pair
decays with its visit count, satisfying the Robbins-Monro conditions. Episodes
use exploring starts (a uniformly random non-terminal initial state) so that
states far from the optimal route are still visited often enough -- with a
fixed start, the bottom-right corner sees so little data that Q-learning can
settle on the wrong action there (its two best actions differ by only ~0.02
in true value).

Rewards here are credited on *arrival* in a state, so the learned Q satisfies
Q(s,a) = E[R(s') + gamma * max Q(s', .)], i.e. Q(s,a) = sum_s' P_sa(s') V*(s').
The greedy policy is therefore directly comparable to the DP solution, and
V*(s) is recovered as R(s) + gamma * max_a Q(s,a); the demo checks both
against value iteration.
"""

import numpy as np

from .gridworld import GridWorld
from .value_iteration import value_iteration


def q_learning(mdp, n_episodes=30_000, eps_start=1.0, eps_end=0.05,
               max_steps=200, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((mdp.n_states, mdp.n_actions))
    visits = np.zeros((mdp.n_states, mdp.n_actions))
    # Exploring starts: begin episodes anywhere, so states off the optimal
    # route (which epsilon-greedy alone visits rarely) still get enough data.
    start_states = np.flatnonzero(~mdp.terminal)
    start_states = start_states[start_states != mdp.sink]

    for episode in range(n_episodes):
        eps = eps_start + (eps_end - eps_start) * episode / n_episodes
        s = int(rng.choice(start_states))
        for _ in range(max_steps):
            if rng.random() < eps:
                a = rng.integers(mdp.n_actions)
            else:
                a = int(np.argmax(Q[s]))
            s_next, r, done = mdp.step(s, a, rng)
            visits[s, a] += 1
            alpha = 25.0 / (50.0 + visits[s, a])
            target = r if done else r + mdp.gamma * Q[s_next].max()
            Q[s, a] += alpha * (target - Q[s, a])
            if done:
                break
            s = s_next
    return Q


def main():
    mdp = GridWorld(gamma=0.95)
    Q = q_learning(mdp)
    policy = np.argmax(Q, axis=1)
    # Recover V* from the arrival-reward Q (see module docstring).
    V_learned = mdp.R + mdp.gamma * Q.max(axis=1)
    V_learned[mdp.terminal] = mdp.R[mdp.terminal]

    V_star, policy_star, _ = value_iteration(mdp.P, mdp.R, mdp.gamma)

    print("Q-learning (30k episodes, eps-greedy, no model):\n")
    print(mdp.render_values(V_learned, title="V from learned Q"))
    print()
    print(mdp.render_policy(policy, title="Greedy policy from learned Q"))
    print()
    print(mdp.render_policy(policy_star, title="Optimal policy (value iteration)"))

    interior = ~mdp.terminal
    interior[mdp.sink] = False
    n_agree = int((policy[interior] == policy_star[interior]).sum())
    print(f"\nPolicy agreement on non-terminal states: {n_agree}/{interior.sum()}")
    print(f"max |V_learned - V*| on non-terminal states: "
          f"{np.max(np.abs(V_learned[interior] - V_star[interior])):.4f}")


if __name__ == "__main__":
    main()
