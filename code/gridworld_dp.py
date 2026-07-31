"""Value iteration and policy iteration on a small gridworld MDP.

Companion to notes/02-value-iteration-and-policy-iteration.md.

The world is a 4x4 grid. The agent starts anywhere, +1 reward at the goal
(top-right), -1 at a pit, -0.02 living reward elsewhere. Actions are
up/down/left/right; with probability 0.8 the action succeeds, with 0.1 each
the agent slips to a perpendicular direction. Bumping into a wall leaves the
state unchanged. Goal and pit are absorbing.
"""

import numpy as np

ROWS, COLS = 4, 4
GOAL = (0, 3)
PIT = (1, 3)
GAMMA = 0.95
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
ACTION_NAMES = ["^", "v", "<", ">"]
SLIP = {0: [2, 3], 1: [2, 3], 2: [0, 1], 3: [0, 1]}  # perpendicular actions

N_STATES = ROWS * COLS
N_ACTIONS = len(ACTIONS)


def to_id(r, c):
    return r * COLS + c


def step(r, c, a):
    dr, dc = ACTIONS[a]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS):
        return r, c
    return nr, nc


def build_mdp():
    """Return transition tensor P[s, a, s'] and reward vector R[s]."""
    P = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    R = np.full(N_STATES, -0.02)
    R[to_id(*GOAL)] = 1.0
    R[to_id(*PIT)] = -1.0
    for r in range(ROWS):
        for c in range(COLS):
            s = to_id(r, c)
            if (r, c) in (GOAL, PIT):  # absorbing
                P[s, :, s] = 1.0
                continue
            for a in range(N_ACTIONS):
                P[s, a, to_id(*step(r, c, a))] += 0.8
                for slip_a in SLIP[a]:
                    P[s, a, to_id(*step(r, c, slip_a))] += 0.1
    return P, R


def value_iteration(P, R, tol=1e-10):
    V = np.zeros(N_STATES)
    sweeps = 0
    while True:
        # Bellman optimality backup: V(s) = R(s) + gamma * max_a sum_s' P V(s')
        Q = R[:, None] + GAMMA * P @ V  # (S, A)
        V_new = Q.max(axis=1)
        sweeps += 1
        if np.max(np.abs(V_new - V)) < tol:
            return V_new, Q.argmax(axis=1), sweeps
        V = V_new


def policy_evaluation(P, R, pi):
    """Exact evaluation: solve (I - gamma * P_pi) V = R."""
    P_pi = P[np.arange(N_STATES), pi]  # (S, S)
    return np.linalg.solve(np.eye(N_STATES) - GAMMA * P_pi, R)


def policy_iteration(P, R):
    pi = np.zeros(N_STATES, dtype=int)
    iters = 0
    while True:
        V = policy_evaluation(P, R, pi)
        pi_new = (P @ V).argmax(axis=1)
        iters += 1
        if np.array_equal(pi_new, pi):
            return V, pi, iters
        pi = pi_new


def render(V, pi):
    lines = []
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            s = to_id(r, c)
            mark = "G" if (r, c) == GOAL else "P" if (r, c) == PIT else ACTION_NAMES[pi[s]]
            cells.append(f"{mark} {V[s]:+.2f}")
        lines.append("   ".join(cells))
    return "\n".join(lines)


def main():
    P, R = build_mdp()

    V_vi, pi_vi, sweeps = value_iteration(P, R)
    print(f"Value iteration converged in {sweeps} sweeps")
    print(render(V_vi, pi_vi))

    V_pi, pi_pi, iters = policy_iteration(P, R)
    print(f"\nPolicy iteration converged in {iters} iterations")
    print(render(V_pi, pi_pi))

    assert np.allclose(V_vi, V_pi, atol=1e-6), "value functions disagree"
    # Compare policies only where the choice matters (non-absorbing states)
    non_terminal = [s for s in range(N_STATES) if s not in (to_id(*GOAL), to_id(*PIT))]
    assert np.array_equal(pi_vi[non_terminal], pi_pi[non_terminal]), "policies disagree"
    print("\nOK: both algorithms found the same optimal value function and policy")


if __name__ == "__main__":
    main()
