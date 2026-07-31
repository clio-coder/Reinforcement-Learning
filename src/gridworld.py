"""A small gridworld MDP with an explicit tabular model.

The classic 4x3 world from the CS229 lectures (and Russell & Norvig):

    . . . +1
    . # . -1
    S . . .

'S' is the start, '#' is a wall, +1/-1 are absorbing terminal states.
Actions are N/S/E/W. With probability 0.8 the action succeeds; with
probability 0.1 each, the agent slips to one of the two perpendicular
directions. Bumping into a wall or the boundary leaves the state unchanged.

States are indexed 0..n-1 over free cells; the model is exposed as
    P : (n, n_actions, n) array,  P[s, a, s'] = P_sa(s')
    R : (n,) array of per-state rewards
so the planners in this package can stay purely matrix-based.
"""

import numpy as np

ACTIONS = ["N", "S", "E", "W"]
_DELTA = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
_PERP = {"N": ("E", "W"), "S": ("E", "W"), "E": ("N", "S"), "W": ("N", "S")}


class Gridworld:
    def __init__(self, living_reward=-0.02, slip_prob=0.1, gamma=0.99):
        self.layout = [
            list(". . . +"),
            list(". # . -"),
            list(". . . ."),
        ]
        self.grid = [[c for c in row if c != " "] for row in self.layout]
        self.n_rows, self.n_cols = len(self.grid), len(self.grid[0])
        self.gamma = gamma

        # Enumerate free (non-wall) cells.
        self.cells = [
            (r, c)
            for r in range(self.n_rows)
            for c in range(self.n_cols)
            if self.grid[r][c] != "#"
        ]
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.n_states = len(self.cells)
        self.n_actions = len(ACTIONS)
        self.start = self.index[(2, 0)]

        self.terminal = np.zeros(self.n_states, dtype=bool)
        self.R = np.full(self.n_states, living_reward)
        for (r, c), i in self.index.items():
            if self.grid[r][c] == "+":
                self.R[i], self.terminal[i] = 1.0, True
            elif self.grid[r][c] == "-":
                self.R[i], self.terminal[i] = -1.0, True

        self.P = self._build_transitions(slip_prob)

    def _move(self, cell, action):
        dr, dc = _DELTA[action]
        r, c = cell[0] + dr, cell[1] + dc
        if 0 <= r < self.n_rows and 0 <= c < self.n_cols and self.grid[r][c] != "#":
            return (r, c)
        return cell

    def _build_transitions(self, slip_prob):
        P = np.zeros((self.n_states, self.n_actions, self.n_states))
        for cell, s in self.index.items():
            if self.terminal[s]:
                P[s, :, s] = 1.0  # absorbing
                continue
            for a, action in enumerate(ACTIONS):
                outcomes = [(action, 1.0 - 2 * slip_prob)]
                outcomes += [(perp, slip_prob) for perp in _PERP[action]]
                for direction, prob in outcomes:
                    P[s, a, self.index[self._move(cell, direction)]] += prob
        assert np.allclose(P.sum(axis=2), 1.0)
        return P

    def step(self, s, a, rng):
        """Sample one transition; returns (s', reward at s', done)."""
        s2 = rng.choice(self.n_states, p=self.P[s, a])
        return s2, self.R[s2], self.terminal[s2]

    def render_policy(self, policy):
        """ASCII rendering of a policy (array of action indices)."""
        arrows = {"N": "^", "S": "v", "E": ">", "W": "<"}
        rows = []
        for r in range(self.n_rows):
            row = []
            for c in range(self.n_cols):
                if self.grid[r][c] == "#":
                    row.append("#")
                elif self.grid[r][c] in "+-":
                    row.append(self.grid[r][c])
                else:
                    row.append(arrows[ACTIONS[policy[self.index[(r, c)]]]])
            rows.append(" ".join(row))
        return "\n".join(rows)

    def render_values(self, V):
        rows = []
        for r in range(self.n_rows):
            row = []
            for c in range(self.n_cols):
                if self.grid[r][c] == "#":
                    row.append("  ##  ")
                else:
                    row.append(f"{V[self.index[(r, c)]]:+.3f}")
            rows.append(" ".join(row))
        return "\n".join(rows)


if __name__ == "__main__":
    env = Gridworld()
    print(f"{env.n_states} states, {env.n_actions} actions")
    rng = np.random.default_rng(0)
    s, total, steps = env.start, 0.0, 0
    while True:
        s, r, done = env.step(s, rng.integers(env.n_actions), rng)
        total += r
        steps += 1
        if done or steps > 500:
            break
    print(f"random walk: {steps} steps, total reward {total:+.2f}")
