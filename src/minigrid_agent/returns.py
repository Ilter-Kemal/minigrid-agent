"""Generalised advantage estimation (pure)."""

from __future__ import annotations

import numpy as np


def gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (advantages, value targets) for a [T, N] rollout.

    dones[t] marks that the episode ended *on* step t, so nothing after t may
    leak into step t's return.
    """
    advantages = np.zeros_like(rewards, dtype=np.float32)
    next_value = last_value
    running = np.zeros_like(last_value, dtype=np.float32)
    for t in reversed(range(rewards.shape[0])):
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values
