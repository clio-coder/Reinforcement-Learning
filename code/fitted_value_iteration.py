"""Fitted value iteration on a continuous-state problem.

Companion to notes/03-continuous-state-mdps.md.

Task: a "hill parking" problem on the line. State s = (position, velocity).
Actions apply acceleration {-1, 0, +1}. Reward is highest at position 0 with
zero velocity (park at the origin), and the dynamics include drag. The state
space is continuous, so we approximate V(s) = theta^T phi(s) with quadratic
features and run fitted value iteration with a stochastic simulator.

We verify learning by comparing the greedy policy against a do-nothing
policy on rollouts from random starts.
"""

import numpy as np

rng = np.random.default_rng(0)

DT = 0.1
DRAG = 0.05
NOISE = 0.01  # std of dynamics noise
GAMMA = 0.95
ACTIONS = [-1.0, 0.0, 1.0]
POS_RANGE = (-2.0, 2.0)
VEL_RANGE = (-2.0, 2.0)


def reward(s):
    pos, vel = s
    return -(pos ** 2) - 0.1 * vel ** 2


def simulate(s, a, noisy=True):
    """One Euler step of the dynamics: s' = f(s, a) (+ noise)."""
    pos, vel = s
    acc = a - DRAG * vel
    new_vel = np.clip(vel + acc * DT, *VEL_RANGE)
    new_pos = np.clip(pos + new_vel * DT, *POS_RANGE)
    if noisy:
        new_pos += NOISE * rng.standard_normal()
        new_vel += NOISE * rng.standard_normal()
    return np.array([new_pos, new_vel])


def phi(s):
    """Quadratic features of the state."""
    pos, vel = s
    return np.array([1.0, pos, vel, pos * vel, pos ** 2, vel ** 2])


def fitted_value_iteration(m=400, k=5, n_iters=60):
    # Step 1: sample states uniformly from the state space
    states = np.column_stack([
        rng.uniform(*POS_RANGE, size=m),
        rng.uniform(*VEL_RANGE, size=m),
    ])
    Phi = np.stack([phi(s) for s in states])  # (m, k_features)
    theta = np.zeros(Phi.shape[1])

    for it in range(n_iters):
        # Step 2: compute Bellman-backup targets y^(i) = max_a q(a)
        y = np.empty(m)
        for i, s in enumerate(states):
            q = []
            for a in ACTIONS:
                samples = [simulate(s, a) for _ in range(k)]
                v_next = np.mean([phi(sp) @ theta for sp in samples])
                q.append(reward(s) + GAMMA * v_next)
            y[i] = max(q)
        # Step 3: supervised regression theta := argmin ||Phi theta - y||^2
        theta_new, *_ = np.linalg.lstsq(Phi, y, rcond=None)
        delta = np.max(np.abs(theta_new - theta))
        theta = theta_new
        if delta < 1e-4:
            print(f"converged after {it + 1} iterations (max |dtheta| = {delta:.2e})")
            break
    return theta


def greedy_action(s, theta, k=5):
    """pi(s) = argmax_a E[V(s')], expectation approximated by model samples."""
    best_a, best_v = None, -np.inf
    for a in ACTIONS:
        v = np.mean([phi(simulate(s, a)) @ theta for _ in range(k)])
        if v > best_v:
            best_a, best_v = a, v
    return best_a


def rollout_return(policy, s0, horizon=100):
    s, total, discount = s0.copy(), 0.0, 1.0
    for _ in range(horizon):
        total += discount * reward(s)
        s = simulate(s, policy(s))
        discount *= GAMMA
    return total


def main():
    theta = fitted_value_iteration()
    print("theta =", np.array_str(theta, precision=3))

    starts = [np.array([rng.uniform(*POS_RANGE), rng.uniform(*VEL_RANGE)]) for _ in range(20)]
    learned = np.mean([rollout_return(lambda s: greedy_action(s, theta), s0) for s0 in starts])
    passive = np.mean([rollout_return(lambda s: 0.0, s0) for s0 in starts])
    print(f"avg discounted return  learned policy: {learned:8.3f}")
    print(f"avg discounted return  do-nothing:     {passive:8.3f}")
    assert learned > passive, "fitted VI policy should beat doing nothing"
    print("OK: learned policy outperforms the passive baseline")


if __name__ == "__main__":
    main()
