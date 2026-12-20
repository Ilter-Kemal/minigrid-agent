"""The outcome of training one env, shared by the PyTorch and JAX paths."""

from __future__ import annotations

from dataclasses import dataclass

SOLVED_THRESHOLD = 0.9


@dataclass(frozen=True)
class Result:
    env_id: str
    frames: int
    train_success: float
    eval_success: float  # always measured on the real MiniGrid env
    eval_mean_steps: float
    solved: bool
    seconds: float
