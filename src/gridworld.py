"""The classic 4x3 gridworld MDP from the CS229 reinforcement learning lectures.

Layout (row 0 is the top):

    +----+----+----+----+
    | .  | .  | .  | +1 |
    +----+----+----+----+
    | .  | ## | .  | -1 |
    +----+----+----+----+
    | S  | .  | .  | .  |
    +----+----+----+----+

The agent moves N/S/E/W. Motion is noisy: the intended direction happens with
probability 0.8, and each perpendicular direction with probability 0.1. Moving
into the wall or off the edge leaves the state unchanged. The +1 and -1 cells
are terminal; every other cell carries a small negative living reward.

The MDP is exposed as dense NumPy arrays:
    P : (n_states, n_actions, n_states) transition probabilities
    R : (n_states,) state rewards

Terminal cells transition (for every action) to an absorbing zero-reward sink
state, so the standard Bellman formulas apply verbatim: V(terminal) equals the
terminal reward and the sink contributes nothing.
"""

import numpy as np

ROWS, COLS = 3, 4
WALLS = {(1, 1)}
TERMINALS = {(0, 3): +1.0, (1, 3): -1.0}
START = (2, 0)
LIVING_REWARD = -0.02

ACTIONS = ["N", "S", "E", "W"]
ARROWS = {"N": "^", "S": "v", "E": ">", "W": "<"}
_DELTAS = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
# Perpendicular slip directions for each intended direction.
_PERP = {"N": ("E", "W"), "S": ("E", "W"), "E": ("N", "S"), "W": ("N", "S")}
P_INTENDED, P_SLIP = 0.8, 0.1


class GridWorld:
    def __init__(self, gamma=0.95, living_reward=LIVING_REWARD):
        self.gamma = gamma
        self.cells = [
            (r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in WALLS
        ]
        self.sink = len(self.cells)  # absorbing zero-reward state
        self.n_states = len(self.cells) + 1
        self.n_actions = len(ACTIONS)
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.start = self.index[START]
        self.terminal = np.zeros(self.n_states, dtype=bool)
        for cell in TERMINALS:
            self.terminal[self.index[cell]] = True

        self.R = np.full(self.n_states, living_reward)
        self.R[self.sink] = 0.0
        for cell, reward in TERMINALS.items():
            self.R[self.index[cell]] = reward

        self.P = np.zeros((self.n_states, self.n_actions, self.n_states))
        for cell in self.cells:
            s = self.index[cell]
            if self.terminal[s]:
                self.P[s, :, self.sink] = 1.0
                continue
            for a, action in enumerate(ACTIONS):
                for direction, prob in [
                    (action, P_INTENDED),
                    (_PERP[action][0], P_SLIP),
                    (_PERP[action][1], P_SLIP),
                ]:
                    self.P[s, a, self.index[self._move(cell, direction)]] += prob
        self.P[self.sink, :, self.sink] = 1.0
        assert np.allclose(self.P.sum(axis=2), 1.0)

    @staticmethod
    def _move(cell, direction):
        dr, dc = _DELTAS[direction]
        nxt = (cell[0] + dr, cell[1] + dc)
        if nxt in WALLS or not (0 <= nxt[0] < ROWS and 0 <= nxt[1] < COLS):
            return cell
        return nxt

    def step(self, s, a, rng):
        """Sample one transition. Returns (s', reward-on-arrival, done).

        Rewards are credited on *arrival*, so an episodic learner sees the +1/-1
        exactly when it enters a terminal cell.
        """
        s_next = rng.choice(self.n_states, p=self.P[s, a])
        return s_next, self.R[s_next], bool(self.terminal[s_next])

    # ---- pretty-printing -------------------------------------------------

    def render_values(self, V, title="V"):
        lines = [f"{title}:"]
        for r in range(ROWS):
            row = []
            for c in range(COLS):
                if (r, c) in WALLS:
                    row.append("   ##  ")
                else:
                    row.append(f"{V[self.index[(r, c)]]:+.3f}".center(7))
            lines.append(" ".join(row))
        return "\n".join(lines)

    def render_policy(self, policy, title="policy"):
        lines = [f"{title}:"]
        for r in range(ROWS):
            row = []
            for c in range(COLS):
                if (r, c) in WALLS:
                    row.append("##")
                elif (r, c) in TERMINALS:
                    row.append("+1" if TERMINALS[(r, c)] > 0 else "-1")
                else:
                    row.append(f" {ARROWS[ACTIONS[policy[self.index[(r, c)]]]]}")
            lines.append("  ".join(row))
        return "\n".join(lines)
