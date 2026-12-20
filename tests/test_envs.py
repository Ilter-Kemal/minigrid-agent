import numpy as np
import pytest

from minigrid_agent.envs import VecEnv, all_env_ids
from minigrid_agent.observation import IMAGE_SIZE, UNK
from minigrid_agent.train import Config, train


@pytest.mark.parametrize("env_id", all_env_ids())
def test_every_registered_env_fits_the_observation_encoding(env_id):
    # An UNK token or an out-of-range cell id would silently blind the agent.
    envs = VecEnv(env_id, 2, seed=0)
    observations = envs.reset()
    assert observations[:, :IMAGE_SIZE].max() < 16
    assert observations[:, IMAGE_SIZE].max() < 4
    assert not (observations[:, IMAGE_SIZE + 1 :] == UNK).any()
    step = envs.step(np.zeros(2, dtype=int))
    assert step.observations.shape == observations.shape


def test_agent_learns_the_simplest_env_end_to_end():
    result = train(Config("MiniGrid-Empty-5x5-v0", max_frames=150_000))
    assert result.solved, result
