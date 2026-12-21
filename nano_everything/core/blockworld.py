"""BlockWorld: a tiny deterministic pixel environment shared by the JEPA world-model and
decision-model tutorials.

An agent block moves on an ``n x n`` grid with a few fixed wall cells. Observations are
rendered ``(3, 64, 64)`` uint8 images. Dynamics are deterministic, so every tutorial has
an exact oracle: BFS gives optimal action sequences, and the renderer gives the exact
future frame for any plan.

    env = BlockWorld(seed=0)
    obs = env.reset()                      # (3, 64, 64) uint8
    obs, pos = env.step(BlockWorld.RIGHT)  # pos = (row, col)
    goal_img = env.render(env.goal)        # image of the agent standing on the goal
    actions = env.shortest_path(env.pos, env.goal)   # BFS oracle, list[int]

Actions: 0 STAY, 1 UP, 2 DOWN, 3 LEFT, 4 RIGHT. Moving into a wall or off the grid leaves
the agent in place (so STAY and a blocked move are indistinguishable from pixels).
"""

from __future__ import annotations

from collections import deque

import numpy as np

CELL = 8          # pixels per cell
SIZE = 8          # cells per side -> 64x64 images
BG = (24, 24, 32)
WALL = (110, 110, 120)
AGENT = (230, 60, 60)
GOAL = (60, 200, 90)
DELTAS = {0: (0, 0), 1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
ACTION_NAMES = ["stay", "up", "down", "left", "right"]

# A fixed wall layout that forces detours (same in every tutorial).
DEFAULT_WALLS = frozenset({
    (1, 3), (2, 3), (3, 3),
    (4, 5), (5, 5), (6, 5), (5, 1), (6, 1),
    (2, 6), (0, 5),
})


class BlockWorld:
    STAY, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
    NUM_ACTIONS = 5

    def __init__(self, size: int = SIZE, walls: frozenset[tuple[int, int]] | None = DEFAULT_WALLS,
                 seed: int = 0, draw_goal: bool = False) -> None:
        self.size = size
        self.walls = frozenset(walls or ())
        self.rng = np.random.default_rng(seed)
        self.draw_goal = draw_goal  # if True the goal cell is painted in observations
        self.free_cells = [(r, c) for r in range(size) for c in range(size) if (r, c) not in self.walls]
        self.pos: tuple[int, int] = self.free_cells[0]
        self.goal: tuple[int, int] = self.free_cells[-1]

    # -- dynamics ---------------------------------------------------------------- #
    def transition(self, pos: tuple[int, int], action: int) -> tuple[int, int]:
        dr, dc = DELTAS[int(action)]
        nxt = (pos[0] + dr, pos[1] + dc)
        if not (0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size) or nxt in self.walls:
            return pos
        return nxt

    def reset(self, pos: tuple[int, int] | None = None, goal: tuple[int, int] | None = None) -> np.ndarray:
        if pos is None:
            pos = self.free_cells[self.rng.integers(len(self.free_cells))]
        if goal is None:
            goal = pos
            while goal == pos:
                goal = self.free_cells[self.rng.integers(len(self.free_cells))]
        self.pos, self.goal = tuple(pos), tuple(goal)
        return self.render(self.pos)

    def step(self, action: int) -> tuple[np.ndarray, tuple[int, int]]:
        self.pos = self.transition(self.pos, action)
        return self.render(self.pos), self.pos

    def at_goal(self) -> bool:
        return self.pos == self.goal

    # -- rendering ---------------------------------------------------------------- #
    def render(self, pos: tuple[int, int], goal: tuple[int, int] | None = None) -> np.ndarray:
        """Deterministic ``(3, 64, 64)`` uint8 image of the agent at ``pos``."""
        img = np.empty((3, self.size * CELL, self.size * CELL), dtype=np.uint8)
        img[:] = np.array(BG, dtype=np.uint8)[:, None, None]
        for (r, c) in self.walls:
            self._paint(img, (r, c), WALL)
        g = goal if goal is not None else (self.goal if self.draw_goal else None)
        if g is not None and g != pos:
            self._paint(img, g, GOAL)
        self._paint(img, pos, AGENT)
        return img

    @staticmethod
    def _paint(img: np.ndarray, cell: tuple[int, int], color: tuple[int, int, int]) -> None:
        r, c = cell
        img[:, r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = np.array(color, dtype=np.uint8)[:, None, None]

    def pos_from_image(self, img: np.ndarray) -> tuple[int, int]:
        """Inverse renderer (for probes and tests): locate the agent-coloured cell."""
        mask = (img[0] == AGENT[0]) & (img[1] == AGENT[1]) & (img[2] == AGENT[2])
        ys, xs = np.nonzero(mask)
        return int(ys.min() // CELL), int(xs.min() // CELL)

    # -- oracles ------------------------------------------------------------------ #
    def shortest_path(self, start: tuple[int, int], goal: tuple[int, int]) -> list[int]:
        """BFS over cells; returns an optimal action list (empty if start == goal)."""
        start, goal = tuple(start), tuple(goal)
        prev: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
        q = deque([start])
        seen = {start}
        while q:
            cur = q.popleft()
            if cur == goal:
                break
            for a in (1, 2, 3, 4):
                nxt = self.transition(cur, a)
                if nxt not in seen:
                    seen.add(nxt)
                    prev[nxt] = (cur, a)
                    q.append(nxt)
        if goal not in seen:
            raise ValueError("goal unreachable")
        actions: list[int] = []
        cur = goal
        while cur != start:
            cur, a = prev[cur]
            actions.append(a)
        return actions[::-1]

    def rollout(self, start: tuple[int, int], actions: list[int]) -> list[tuple[int, int]]:
        """Positions visited after each action (length = len(actions))."""
        out, pos = [], tuple(start)
        for a in actions:
            pos = self.transition(pos, a)
            out.append(pos)
        return out

    # -- data generation ---------------------------------------------------------- #
    def random_trajectories(self, num: int, horizon: int, expert_prob: float = 0.0
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``num`` episodes of ``horizon`` steps.

        Returns ``frames (num, horizon+1, 3, 64, 64) uint8``, ``actions (num, horizon) int64``,
        ``positions (num, horizon+1, 2) int64``, ``goals (num, 2) int64``. Each step follows
        the BFS action toward the episode goal with probability ``expert_prob`` and a
        uniformly random action otherwise (``expert_prob=1`` → clean expert data).
        """
        frames = np.empty((num, horizon + 1, 3, self.size * CELL, self.size * CELL), dtype=np.uint8)
        actions = np.empty((num, horizon), dtype=np.int64)
        positions = np.empty((num, horizon + 1, 2), dtype=np.int64)
        goals = np.empty((num, 2), dtype=np.int64)
        for i in range(num):
            self.reset()
            goals[i] = self.goal
            frames[i, 0] = self.render(self.pos)
            positions[i, 0] = self.pos
            for t in range(horizon):
                if self.rng.random() < expert_prob and self.pos != self.goal:
                    a = self.shortest_path(self.pos, self.goal)[0]
                elif self.rng.random() < expert_prob:
                    a = self.STAY
                else:
                    a = int(self.rng.integers(self.NUM_ACTIONS))
                frames[i, t + 1], _ = self.step(a)
                actions[i, t] = a
                positions[i, t + 1] = self.pos
        return frames, actions, positions, goals


def describe_action(action: int) -> str:
    return ACTION_NAMES[int(action)]


def ascii_map(env: BlockWorld, agent: tuple[int, int] | None = None, goal: tuple[int, int] | None = None,
              path: list[tuple[int, int]] | tuple = ()) -> str:
    """The grid as text, for the play scripts: ``#`` wall, ``.`` free, ``S`` agent, ``G`` goal,
    ``*`` cells visited along ``path``. Rows and columns are labelled 0..size-1 so a
    ``row,col`` argument can be read straight off the picture."""
    marks = {tuple(c): "*" for c in path}
    if goal is not None:
        marks[tuple(goal)] = "G"
    if agent is not None:
        marks[tuple(agent)] = "S"
    lines = ["     " + " ".join(str(c) for c in range(env.size))]
    for r in range(env.size):
        row = " ".join("#" if (r, c) in env.walls else marks.get((r, c), ".") for c in range(env.size))
        lines.append(f"  {r}  {row}")
    return "\n".join(lines)
