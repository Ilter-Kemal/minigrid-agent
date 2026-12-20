"""MiniGrid's egocentric 7x7 view, reimplemented as a pure JAX function.

Navix's own `symbolic_first_person` is not what MiniGrid shows the agent: it
has no occlusion (walls are see-through) and hides the carried object. A
policy trained on it would not transfer to the real envs, so the view is
rebuilt here from the full grid and checked cell-for-cell against MiniGrid
(tests/test_view.py).

Nothing here indexes out of bounds: the experimental Apple-GPU backend does
not honour JAX's out-of-bounds gather/scatter semantics.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

VIEW = 7
WALL, DOOR = 2, 4
_WALL_CELL = (2, 5, 0)  # MiniGrid draws everything outside the grid as grey wall
_EMPTY_CELL = (1, 0, 0)


def _rotate_left(cells: Array) -> Array:
    """Grid.rotate_left for an [x, y, ...] array: new[j, H-1-i] = old[i, j]."""
    return jnp.swapaxes(cells, 0, 1)[:, ::-1]


def _visible(opaque: Array) -> Array:
    """Grid.process_vis: light spreads from the agent at (3, 6) row by row
    towards the far edge, stopping at walls and closed doors. Ported
    statement-for-statement because the result depends on its sweep order."""
    mask = [[jnp.asarray(i == VIEW // 2 and j == VIEW - 1) for j in range(VIEW)] for i in range(VIEW)]
    for j in reversed(range(VIEW)):
        for sweep, step in ((range(VIEW - 1), 1), (reversed(range(1, VIEW)), -1)):
            for i in sweep:
                lit = mask[i][j] & ~opaque[i, j]
                mask[i + step][j] = mask[i + step][j] | lit
                if j > 0:
                    mask[i + step][j - 1] = mask[i + step][j - 1] | lit
                    mask[i][j - 1] = mask[i][j - 1] | lit
    return jnp.stack([jnp.stack(column) for column in mask])


def minigrid_view(
    grid: Array, position: Array, direction: Array, carrying: Array, see_through_walls: bool = False
) -> Array:
    """What `MiniGridEnv.gen_obs()["image"]` would be.

    grid: u8[W, H, 3], `Grid.encode()` layout (x first, agent not drawn).
    position: (x, y). direction: 0=east 1=south 2=west 3=north.
    carrying: the held object's (type, colour, state), or the empty cell.
    see_through_walls: a few envs (Dynamic-Obstacles, DistShift, ...) disable occlusion.
    """
    width, height = grid.shape[0], grid.shape[1]
    half = VIEW // 2
    x, y = position[0], position[1]
    top_x = jnp.select(
        [direction == 0, direction == 1, direction == 2], [x, x - half, x - VIEW + 1], x - half
    )
    top_y = jnp.select(
        [direction == 0, direction == 1, direction == 2], [y - half, y, y - half], y - VIEW + 1
    )
    xs, ys = top_x + jnp.arange(VIEW), top_y + jnp.arange(VIEW)
    inside = ((xs >= 0) & (xs < width))[:, None] & ((ys >= 0) & (ys < height))[None, :]
    window = grid[jnp.clip(xs, 0, width - 1)[:, None], jnp.clip(ys, 0, height - 1)[None, :]]
    window = jnp.where(inside[..., None], window, jnp.asarray(_WALL_CELL, dtype=grid.dtype))

    once = _rotate_left(window)
    twice = _rotate_left(once)
    thrice = _rotate_left(twice)
    quarter_turns = direction + 1  # 1..4; four left turns is the identity
    rotated = jnp.select(
        [quarter_turns == 1, quarter_turns == 2, quarter_turns == 3], [once, twice, thrice], window
    )

    opaque = (rotated[..., 0] == WALL) | ((rotated[..., 0] == DOOR) & (rotated[..., 2] != 0))
    view = rotated if see_through_walls else jnp.where(_visible(opaque)[..., None], rotated, 0)
    agent_cell = (jnp.arange(VIEW) == half)[:, None] & (jnp.arange(VIEW) == VIEW - 1)[None, :]
    return jnp.where(agent_cell[..., None], carrying.astype(grid.dtype), view)


EMPTY_CELL = jnp.asarray(_EMPTY_CELL, dtype=jnp.uint8)
