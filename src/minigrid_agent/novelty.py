"""Count-based exploration bonus.

Sparse-reward MiniGrid tasks (KeyCorridor, ObstructedMaze, MultiRoom) give
plain PPO no gradient at all. The bonus pays for seeing an observation that is
(a) new within this episode and (b) rare across training:

    bonus = 1 / sqrt(lifetime_count)   on the first visit this episode, else 0

The episodic gate is what stops the agent farming one novel-looking spot; the
lifetime count makes the bonus fade as a behaviour becomes routine, so it does
not compete with the task reward once the task is being solved.

Counts are over the agent's own partial view, not privileged simulator state.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


class NoveltyBonus:
    def __init__(self, num_envs: int) -> None:
        self._lifetime: defaultdict[bytes, int] = defaultdict(int)
        self._episode: list[set[bytes]] = [set() for _ in range(num_envs)]

    def __call__(self, views: np.ndarray, dones: np.ndarray) -> np.ndarray:
        """views[i] is what env i sees after its step; dones[i] says that step
        ended the episode (so views[i] already belongs to the next one)."""
        bonus = np.zeros(len(views), dtype=np.float32)
        for index, view in enumerate(views):
            seen = self._episode[index]
            if dones[index]:
                seen.clear()
            key = view.tobytes()
            if key not in seen:
                seen.add(key)
                self._lifetime[key] += 1
                # The view that opens an episode is not something the agent
                # earned, so it is recorded but not paid for.
                if not dones[index]:
                    bonus[index] = self._lifetime[key] ** -0.5
        return bonus
