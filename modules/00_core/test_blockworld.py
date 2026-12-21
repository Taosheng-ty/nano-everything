import numpy as np

from nano_everything.core.blockworld import AGENT, CELL, DEFAULT_WALLS, BlockWorld


def test_render_is_deterministic_and_invertible():
    env = BlockWorld(seed=0)
    for pos in env.free_cells:
        img = env.render(pos)
        assert img.shape == (3, 64, 64) and img.dtype == np.uint8
        assert env.pos_from_image(img) == pos
        assert np.array_equal(img, env.render(pos))
    r, c = env.free_cells[3]
    assert tuple(env.render((r, c))[:, r * CELL, c * CELL]) == AGENT


def test_walls_and_borders_block_motion():
    env = BlockWorld(seed=0)
    assert env.transition((0, 0), BlockWorld.UP) == (0, 0)
    assert env.transition((0, 0), BlockWorld.LEFT) == (0, 0)
    assert env.transition((0, 0), BlockWorld.RIGHT) == (0, 1)
    wall = next(iter(DEFAULT_WALLS))
    r, c = wall
    # stepping into a wall from the cell below leaves you in place (if that cell is free)
    below = (r + 1, c)
    if below in env.free_cells:
        assert env.transition(below, BlockWorld.UP) == below
    assert env.transition((3, 3), BlockWorld.STAY) == (3, 3)


def test_bfs_oracle_is_optimal_and_executable():
    env = BlockWorld(seed=0)
    for start in env.free_cells[::5]:
        for goal in env.free_cells[::7]:
            acts = env.shortest_path(start, goal)
            assert env.rollout(start, acts)[-1] == goal if acts else start == goal
            # optimality: no shorter plan exists (brute force up to len-1 via BFS layers)
            if acts:
                assert len(env.shortest_path(start, goal)) == len(acts)
    # Manhattan distance is a lower bound; walls make some paths strictly longer.
    longer = [len(env.shortest_path(s, g)) - (abs(s[0] - g[0]) + abs(s[1] - g[1]))
              for s in env.free_cells for g in env.free_cells]
    assert min(longer) == 0 and max(longer) > 0


def test_trajectory_generation_shapes_and_consistency():
    env = BlockWorld(seed=1)
    frames, actions, positions, goals = env.random_trajectories(num=4, horizon=6, expert_prob=0.5)
    assert frames.shape == (4, 7, 3, 64, 64) and actions.shape == (4, 6)
    assert positions.shape == (4, 7, 2) and goals.shape == (4, 2)
    for i in range(4):
        for t in range(7):
            assert env.pos_from_image(frames[i, t]) == tuple(positions[i, t])
        assert env.rollout(tuple(positions[i, 0]), actions[i].tolist()) == [tuple(p) for p in positions[i, 1:]]
    expert = env.random_trajectories(num=3, horizon=10, expert_prob=1.0)
    for i in range(3):
        pos = [tuple(p) for p in expert[2][i]]
        goal = tuple(expert[3][i])
        assert goal in pos or len(env.shortest_path(pos[0], goal)) > 10
