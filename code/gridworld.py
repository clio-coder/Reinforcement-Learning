"""A small gridworld MDP, shared by the planning and learning scripts.

The classic 4x3 world from the CS229 / AIMA lectures:

    . . . +1        + : goal   (reward +1, terminal)
    . # . -1        - : trap   (reward -1, terminal)
    S . . .         # : wall,  S : start

Actions are up/down/left/right. Motion is noisy: with probability 0.8 the
agent moves as intended, with probability 0.1 each it slips to one of the
two perpendicular directions. Bumping into a wall or the border leaves the
state unchanged. Every non-terminal step costs `step_reward` (default
-0.02), so shorter safe paths are preferred.
"""

import numpy as np

ACTIONS = ["up", "down", "left", "right"]
# (row, col) deltas; row 0 is the top of the grid.
DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
PERPENDICULAR = {
    "up": ("left", "right"),
    "down": ("left", "right"),
    "left": ("up", "down"),
    "right": ("up", "down"),
}


class Gridworld:
    def __init__(self, step_reward=-0.02, slip_prob=0.1, seed=None):
        self.rows, self.cols = 3, 4
        self.walls = {(1, 1)}
        self.terminals = {(0, 3): 1.0, (1, 3): -1.0}
        self.start = (2, 0)
        self.step_reward = step_reward
        self.slip_prob = slip_prob
        self.rng = np.random.default_rng(seed)

        self.states = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.walls
        ]
        self.n_states = len(self.states)
        self.n_actions = len(ACTIONS)
        self.state_index = {s: i for i, s in enumerate(self.states)}

    def _move(self, state, action):
        dr, dc = DELTAS[action]
        nxt = (state[0] + dr, state[1] + dc)
        if (
            not 0 <= nxt[0] < self.rows
            or not 0 <= nxt[1] < self.cols
            or nxt in self.walls
        ):
            return state
        return nxt

    def transitions(self, state, action):
        """Return {next_state: probability} for taking `action` in `state`.

        Terminal states self-loop with probability 1 (their value is fixed
        by their reward).
        """
        if state in self.terminals:
            return {state: 1.0}
        probs = {}
        left, right = PERPENDICULAR[action]
        for a, p in [
            (action, 1.0 - 2 * self.slip_prob),
            (left, self.slip_prob),
            (right, self.slip_prob),
        ]:
            nxt = self._move(state, a)
            probs[nxt] = probs.get(nxt, 0.0) + p
        return probs

    def reward(self, state):
        return self.terminals.get(state, self.step_reward)

    def is_terminal(self, state):
        return state in self.terminals

    # --- sampling interface for model-free methods -------------------------

    def reset(self, state=None):
        self.current = state if state is not None else self.start
        return self.current

    def random_nonterminal_state(self):
        candidates = [s for s in self.states if not self.is_terminal(s)]
        return candidates[self.rng.integers(len(candidates))]

    def step(self, action):
        """Sample one transition; returns (next_state, reward, done)."""
        probs = self.transitions(self.current, action)
        nexts = list(probs)
        self.current = nexts[
            self.rng.choice(len(nexts), p=[probs[s] for s in nexts])
        ]
        return self.current, self.reward(self.current), self.is_terminal(self.current)

    # --- pretty-printing ---------------------------------------------------

    def render_values(self, V):
        lines = []
        for r in range(self.rows):
            cells = []
            for c in range(self.cols):
                if (r, c) in self.walls:
                    cells.append("  ####  ")
                else:
                    cells.append(f"{V[(r, c)]:+8.3f}")
            lines.append(" ".join(cells))
        return "\n".join(lines)

    def render_policy(self, policy):
        arrows = {"up": "^", "down": "v", "left": "<", "right": ">"}
        lines = []
        for r in range(self.rows):
            cells = []
            for c in range(self.cols):
                if (r, c) in self.walls:
                    cells.append("#")
                elif (r, c) in self.terminals:
                    cells.append("+" if self.terminals[(r, c)] > 0 else "-")
                else:
                    cells.append(arrows[policy[(r, c)]])
            lines.append(" ".join(cells))
        return "\n".join(lines)
