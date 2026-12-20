"""Environment registry and an in-process vector env.

Vectorisation is in-process on purpose: a sweep trains many envs at once, one
OS process each, which uses the cores better than subprocess workers per env.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401  (registers the envs)
import numpy as np
from minigrid.envs.wfc.config import WFC_PRESETS

from minigrid_agent.observation import OBS_SIZE, encode_observation

# No goal and no reward: there is nothing to solve.
UNSOLVABLE = {"MiniGrid-Playground-v0": "sandbox env that never gives reward"}


# The minigrid 3.3.0 wheel (and its sdist) omit the pattern images its WFC
# presets load, so those envs crash on construction. The images are vendored
# here (Apache-2.0, from Farama-Foundation/Minigrid) and passed in explicitly.
_WFC_PATTERNS = Path(__file__).parent / "wfc_patterns"


def make_env(env_id: str) -> gym.Env:
    kwargs = {}
    preset = WFC_PRESETS.get(env_id.removeprefix("MiniGrid-WFC-").removesuffix("-v0"))
    if env_id.startswith("MiniGrid-WFC-") and preset is not None:
        pattern = _WFC_PATTERNS / preset.pattern_path.name
        kwargs["wfc_config"] = replace(preset, pattern_path=pattern)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gym.make(env_id, **kwargs)


def all_env_ids() -> list[str]:
    return sorted(
        env_id
        for env_id in gym.registry
        if env_id.startswith(("MiniGrid-", "BabyAI-")) and env_id not in UNSOLVABLE
    )


@dataclass(frozen=True)
class Step:
    observations: np.ndarray  # [N, OBS_SIZE] uint8, already reset where done
    rewards: np.ndarray  # [N] float32
    dones: np.ndarray  # [N] bool, terminated or truncated
    successes: np.ndarray  # [N] bool, episode ended with positive reward


class VecEnv:
    def __init__(self, env_id: str, num_envs: int, seed: int) -> None:
        self._envs = [make_env(env_id) for _ in range(num_envs)]
        self.num_envs = num_envs
        self.num_actions = int(self._envs[0].action_space.n)
        self.max_steps = int(self._envs[0].unwrapped.max_steps)
        self._seed = seed

    def _reset_one(self, index: int, seed: int | None = None) -> np.ndarray:
        # BabyAI prints every rejected level sample to stdout.
        with contextlib.redirect_stdout(io.StringIO()):
            observation, _ = self._envs[index].reset(seed=seed)
        return encode_observation(observation)

    def reset(self) -> np.ndarray:
        return np.stack([self._reset_one(i, self._seed + i) for i in range(self.num_envs)])

    def step(self, actions: np.ndarray) -> Step:
        observations = np.empty((self.num_envs, OBS_SIZE), dtype=np.uint8)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        successes = np.zeros(self.num_envs, dtype=bool)
        for index, env in enumerate(self._envs):
            observation, reward, terminated, truncated, _ = env.step(int(actions[index]))
            rewards[index] = reward
            if terminated or truncated:
                dones[index] = True
                successes[index] = reward > 0
                observations[index] = self._reset_one(index)
            else:
                observations[index] = encode_observation(observation)
        return Step(observations, rewards, dones, successes)
