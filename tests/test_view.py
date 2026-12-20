import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minigrid_agent.envs import all_env_ids, make_env
from minigrid_agent.jx.view import EMPTY_CELL, minigrid_view

# Every layout family, not every size: the view logic is size-independent
# beyond grid bounds, which the families already vary.
ENV_IDS = [e for e in all_env_ids() if "WFC" not in e][::4]


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_jax_view_is_cell_for_cell_what_minigrid_shows_the_agent(env_id):
    # Policies are trained on this view but judged on the real env: any
    # difference (occlusion, rotation, carried object) is silent train/test skew.
    env = make_env(env_id)
    view = jax.jit(lambda *a: minigrid_view(*a, see_through_walls=env.unwrapped.see_through_walls))
    rng = np.random.default_rng(0)
    observation, _ = env.reset(seed=0)
    for _ in range(150):
        core = env.unwrapped
        carrying = np.array(core.carrying.encode(), dtype=np.uint8) if core.carrying else EMPTY_CELL
        ours = view(
            jnp.asarray(core.grid.encode()),
            jnp.asarray(core.agent_pos),
            jnp.asarray(core.agent_dir),
            jnp.asarray(carrying),
        )
        np.testing.assert_array_equal(np.asarray(ours), observation["image"])
        action = rng.integers(env.action_space.n)
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            observation, _ = env.reset()
