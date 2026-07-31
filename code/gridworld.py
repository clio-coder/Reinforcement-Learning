"""A small gridworld MDP shared by the other scripts.

Layout (4 columns x 3 rows), matching the classic example used in
CS229/AIMA lectures:

    . . . +      '+' : goal, reward +1, episode ends
    . # . -      '-' : pit, reward -1, episode ends
    S . . .      '#' : wall (unreachable), 'S' : start

Actions: 0=up, 1=right, 2=down, 3=left. Moves are noisy: the agent goes in
the intended direction with probability 0.8, and slips to each perpendicular
direction with probability 0.1. Bumping into a wall or the edge leaves the
state unchanged. Every non-terminal state carries a small living reward.
"""

import numpy as np

ROWS, COLS = 3, 4
WALL = (1, 1)
GOAL = (0, 3)
PIT = (1, 3)
START = (2, 0)
LIVING_REWARD = -0.02
GAMMA = 0.95

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
ACTION_NAMES = ["U", "R", "D", "L"]
N_ACTIONS = len(ACTIONS)

# States are numbered 0..10 over valid cells, in row-major order.
CELLS = [(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) != WALL]
STATE_ID = {cell: i for i, cell in enumerate(CELLS)}
N_STATES = len(CELLS)
TERMINAL = {STATE_ID[GOAL], STATE_ID[PIT]}
START_STATE = STATE_ID[START]


def _move(cell, action):
    r, c = cell[0] + ACTIONS[action][0], cell[1] + ACTIONS[action][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) == WALL:
        return cell
    return (r, c)


def build_model():
    """Return (P, R): P[s, a, s'] transition probabilities and R[s] rewards."""
    P = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    R = np.full(N_STATES, LIVING_REWARD)
    R[STATE_ID[GOAL]] = 1.0
    R[STATE_ID[PIT]] = -1.0
    for cell, s in STATE_ID.items():
        if s in TERMINAL:
            P[s, :, s] = 1.0  # terminals absorb (with zero further reward
            continue           # once discounting kicks in; see note below)
        for a in range(N_ACTIONS):
            for actual, prob in [(a, 0.8), ((a - 1) % 4, 0.1), ((a + 1) % 4, 0.1)]:
                P[s, a, STATE_ID[_move(cell, actual)]] += prob
    return P, R


# Terminal handling: rather than self-looping and re-collecting the terminal
# reward forever, the sampling environment ends the episode, and the planners
# in value_iteration.py fix V(terminal) = R(terminal) exactly.


class Gridworld:
    """Sampling interface for the model-free algorithms."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.P, self.R = build_model()
        self.state = START_STATE

    def reset(self):
        self.state = START_STATE
        return self.state

    def step(self, action):
        """Return (next_state, reward, done). Reward is for entering next_state."""
        s2 = self.rng.choice(N_STATES, p=self.P[self.state, action])
        self.state = s2
        return s2, self.R[s2], s2 in TERMINAL


def render_policy(policy):
    """Return an ASCII picture of a policy (array of action indices)."""
    lines = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            if (r, c) == WALL:
                row.append("#")
            elif (r, c) == GOAL:
                row.append("+")
            elif (r, c) == PIT:
                row.append("-")
            else:
                row.append(ACTION_NAMES[policy[STATE_ID[(r, c)]]])
        lines.append(" ".join(row))
    return "\n".join(lines)


def render_values(V):
    lines = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            row.append("  ##  " if (r, c) == WALL else f"{V[STATE_ID[(r, c)]]:+.2f}")
        lines.append(" ".join(row))
    return "\n".join(lines)


if __name__ == "__main__":
    env = Gridworld(seed=0)
    s = env.reset()
    print("Random walk from start:")
    for _ in range(20):
        a = env.rng.integers(N_ACTIONS)
        s2, r, done = env.step(a)
        print(f"  s={s:2d} a={ACTION_NAMES[a]} -> s'={s2:2d} r={r:+.2f}" + ("  [terminal]" if done else ""))
        if done:
            break
        s = s2
