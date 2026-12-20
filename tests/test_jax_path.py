import importlib.metadata
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minigrid_agent.jx.navix_env import NavixMiniGrid, navix_id
from minigrid_agent.jx.ppo import Novelty, novelty_bonus
from minigrid_agent.novelty import NoveltyBonus
from minigrid_agent.observation import WORDS


def test_every_non_wfc_minigrid_env_has_a_navix_counterpart():
    from minigrid_agent.envs import all_env_ids

    uncovered = [e for e in all_env_ids() if e.startswith("MiniGrid-") and navix_id(e) is None]
    assert all("WFC" in e for e in uncovered), uncovered
    assert navix_id("BabyAI-GoTo-v0") is None


def test_hashed_novelty_bonus_agrees_with_the_reference_implementation():
    # The compiled bonus swaps dicts for hash tables; on a handful of distinct
    # views (no collisions) it must pay exactly what the reference pays.
    # Views are distinct within a step: the batched version counts a step's
    # visits together, the reference one env at a time.
    rng = np.random.default_rng(0)
    # Object ids 0-4 only: loose objects (5-7) are deliberately ignored by
    # the compiled bonus and are covered by the test below.
    palette = rng.integers(0, 5, size=(6, 147), dtype=np.uint8)
    weights = jax.random.bits(jax.random.key(7), (147, 2), dtype=jnp.uint32) | 1
    reference = NoveltyBonus(3)
    novelty = Novelty(jnp.zeros(2**20, dtype=jnp.int32), jnp.zeros((3, 2**11), dtype=bool))
    for _ in range(40):
        views = palette[rng.choice(6, size=3, replace=False)]
        dones = rng.random(3) < 0.15
        novelty, ours = novelty_bonus(novelty, jnp.asarray(views), jnp.asarray(dones), weights)
        np.testing.assert_allclose(np.asarray(ours), reference(views, dones), rtol=1e-6)


def test_rearranging_loose_objects_is_not_novel_but_holding_one_is():
    # Otherwise the agent farms the bonus by carrying a ball around a room
    # instead of opening the door (seen on ObstructedMaze-1Dlhb).
    from minigrid_agent.jx.ppo import structural_view

    view = np.ones((7, 7, 3), dtype=np.uint8) * np.array([1, 0, 0], dtype=np.uint8)
    ball_left, ball_right, holding = view.copy(), view.copy(), view.copy()
    ball_left[1, 2] = (6, 2, 0)
    ball_right[5, 4] = (6, 2, 0)
    holding[3, 6] = (6, 2, 0)

    def flat(v):
        return np.asarray(structural_view(jnp.asarray(v.reshape(-1))))

    assert (flat(ball_left) == flat(ball_right)).all()
    assert (flat(holding) != flat(view)).any()


def _sentence(tokens) -> str:
    return " ".join(WORDS[t - 2] for t in np.asarray(tokens) if t > 1)


@pytest.mark.parametrize(
    ("env_id", "pattern"),
    [
        ("MiniGrid-GoToDoor-5x5-v0", "go to the {c} door"),
        ("MiniGrid-PutNear-6x6-N2-v0", "put the {c} {t} near the {c} {t}"),
        ("MiniGrid-Fetch-5x5-N2-v0", "{c} {t}"),
    ],
)
def test_rebuilt_missions_are_sentences_minigrid_could_have_written(env_id, pattern):
    import re

    env = NavixMiniGrid(env_id)
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.key(0), 16))
    regex = re.escape(pattern).replace(r"\{c\}", "(red|green|blue|purple|yellow|grey)")
    regex = regex.replace(r"\{t\}", "(key|ball|box)")
    for tokens in states.mission:
        assert re.search(regex + "$", _sentence(tokens)), _sentence(tokens)


_TRAJECTORY = """
import hashlib, sys, jax, numpy as np
from minigrid_agent.jx.navix_env import NavixMiniGrid
env = NavixMiniGrid(sys.argv[1]); N, T = 64, 200
def run(key):
    state, first = jax.vmap(env.reset)(jax.random.split(key, N))
    fresh = jax.vmap(env.reset)(jax.random.split(jax.random.key(1), N))
    actions = jax.random.randint(key, (T, N), 0, env.num_actions)
    return first, jax.lax.scan(lambda s, a: jax.vmap(env.step)(s, a, fresh), state, actions)[1]
digest = hashlib.md5()
for leaf in jax.tree.leaves(jax.jit(run)(jax.random.key(0))):
    digest.update(np.ascontiguousarray(np.asarray(leaf)).tobytes())
print("DIGEST", digest.hexdigest())
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple GPU only")
@pytest.mark.parametrize("env_id", ["MiniGrid-DoorKey-6x6-v0", "MiniGrid-Fetch-5x5-N2-v0"])
def test_apple_gpu_backend_reproduces_cpu_trajectories_exactly(env_id):
    # jax-mps is experimental and silently wrong on out-of-bounds indexing
    # (Navix's stock observation showed phantom keys). Guard the env code
    # against any regression into that territory: DoorKey and Fetch both pick
    # objects up, which is what parks them off-grid.
    try:
        importlib.metadata.distribution("jax-mps")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("jax-mps not installed")

    def digest(platform: str) -> str:
        out = subprocess.run(
            [sys.executable, "-c", _TRAJECTORY, env_id],
            env={**os.environ, "JAX_PLATFORMS": platform},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return next(line for line in out.splitlines() if line.startswith("DIGEST"))

    assert digest("cpu") == digest("mps")
