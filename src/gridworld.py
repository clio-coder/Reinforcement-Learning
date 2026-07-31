"""The classic 4x3 Gridworld MDP from the CS229 lectures.

Layout (row 0 is the top):

    . . . +1
    . # . -1
    . . . .

Actions are north/south/east/west. Moves are noisy: the intended direction
happens with probability 0.8, and the agent slips to each perpendicular
direction with probability 0.1. Moving into the wall or off the grid leaves
the state unchanged. Non-terminal states carry a small living reward.
"""

from __future__ import annotations

import numpy as np

NORTH, SOUTH, EAST, WEST = 0, 1, 2, 3
ACTIONS = (NORTH, SOUTH, EAST, WEST)
ACTION_NAMES = {NORTH: "^", SOUTH: "v", EAST: ">", WEST: "<"}
_DELTAS = {NORTH: (-1, 0), SOUTH: (1, 0), EAST: (0, 1), WEST: (0, -1)}
# Perpendicular slips for each intended action.
_SLIPS = {NORTH: (EAST, WEST), SOUTH: (EAST, WEST), EAST: (NORTH, SOUTH), WEST: (NORTH, SOUTH)}


class Gridworld:
    def __init__(self, living_reward: float = -0.02, gamma: float = 0.99,
                 slip_prob: float = 0.1):
        self.rows, self.cols = 3, 4
        self.walls = {(1, 1)}
        self.terminals = {(0, 3): 1.0, (1, 3): -1.0}
        self.living_reward = living_reward
        self.gamma = gamma
        self.slip_prob = slip_prob
        self.start = (2, 0)

        self.states = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.walls
        ]
        self.n_states = len(self.states)
        self.n_actions = len(ACTIONS)
        self._index = {s: i for i, s in enumerate(self.states)}

        # Tabular model: P[s, a, s'] and R[s], for the DP algorithms.
        self.P = np.zeros((self.n_states, self.n_actions, self.n_states))
        self.R = np.zeros(self.n_states)
        for s, i in self._index.items():
            self.R[i] = self.reward(s)
            for a in ACTIONS:
                if s in self.terminals:
                    self.P[i, a, i] = 1.0  # absorbing; never actually left
                    continue
                for a_eff, p in self._effective_actions(a):
                    j = self._index[self._move(s, a_eff)]
                    self.P[i, a, j] += p

    def state_index(self, s: tuple[int, int]) -> int:
        return self._index[s]

    def is_terminal(self, s: tuple[int, int]) -> bool:
        return s in self.terminals

    def reward(self, s: tuple[int, int]) -> float:
        return self.terminals.get(s, self.living_reward)

    def _effective_actions(self, a: int):
        left, right = _SLIPS[a]
        return [(a, 1.0 - 2 * self.slip_prob), (left, self.slip_prob), (right, self.slip_prob)]

    def _move(self, s: tuple[int, int], a: int) -> tuple[int, int]:
        dr, dc = _DELTAS[a]
        nxt = (s[0] + dr, s[1] + dc)
        if (nxt in self.walls or not (0 <= nxt[0] < self.rows)
                or not (0 <= nxt[1] < self.cols)):
            return s
        return nxt

    def step(self, s: tuple[int, int], a: int, rng: np.random.Generator):
        """Sample one transition. Returns (next_state, reward, done).

        The reward returned is R(next_state), so an episode starting at s0
        accumulates R(s1) + gamma*R(s2) + ... ; the CS229 convention's R(s0)
        term is a constant offset that affects no comparison between policies.
        """
        actions, probs = zip(*self._effective_actions(a))
        a_eff = actions[np.searchsorted(np.cumsum(probs), rng.random())]
        nxt = self._move(s, a_eff)
        return nxt, self.reward(nxt), self.is_terminal(nxt)

    def render_values(self, V: np.ndarray) -> str:
        rows = []
        for r in range(self.rows):
            cells = []
            for c in range(self.cols):
                if (r, c) in self.walls:
                    cells.append("  ####  ")
                else:
                    cells.append(f"{V[self._index[(r, c)]]:8.3f}")
            rows.append(" ".join(cells))
        return "\n".join(rows)

    def render_policy(self, policy: np.ndarray) -> str:
        rows = []
        for r in range(self.rows):
            cells = []
            for c in range(self.cols):
                if (r, c) in self.walls:
                    cells.append("#")
                elif (r, c) in self.terminals:
                    cells.append("+" if self.terminals[(r, c)] > 0 else "-")
                else:
                    cells.append(ACTION_NAMES[int(policy[self._index[(r, c)]])])
            rows.append(" ".join(cells))
        return "\n".join(rows)


if __name__ == "__main__":
    env = Gridworld()
    print(f"{env.n_states} states, {env.n_actions} actions, gamma={env.gamma}")
    assert np.allclose(env.P.sum(axis=2), 1.0), "transition rows must sum to 1"
    rng = np.random.default_rng(0)
    s, total, steps = env.start, 0.0, 0
    done = False
    while not done and steps < 100:
        s, r, done = env.step(s, EAST, rng)
        total += r
        steps += 1
    print(f"random rollout (always EAST): {steps} steps, return {total:.2f}")
