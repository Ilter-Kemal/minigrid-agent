"""Train on Navix, judge on real MiniGrid."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from minigrid_agent.envs import VecEnv
from minigrid_agent.jx.navix_env import NavixMiniGrid
from minigrid_agent.jx.ppo import HIDDEN, Hyper, make_train, policy_step
from minigrid_agent.observation import IMAGE_SIZE
from minigrid_agent.results import SOLVED_THRESHOLD, Result


@dataclass(frozen=True)
class Config:
    env_id: str
    max_frames: int = 50_000_000
    seed: int = 0
    updates_per_call: int = 8  # compiled together; progress is only visible between calls
    # Success inside Navix is only a hint. Training stops when the policy
    # clears this bar on the real env, with margin over SOLVED_THRESHOLD.
    stop_success: float = 0.95
    eval_episodes: int = 100
    backend: str = "navix-jax"


def evaluate(params, env: NavixMiniGrid, episodes: int, seed: int) -> tuple[float, float]:
    """Success rate and mean episode length on the real MiniGrid env."""
    num_envs = min(50, episodes)
    per_env = episodes // num_envs
    envs = VecEnv(env.minigrid_id, num_envs, seed)

    @jax.jit
    def act(observation, hidden, key):
        logits, _, hidden = policy_step(params, observation, hidden, env.num_actions)
        return jax.random.categorical(key, logits), hidden

    def prepare(observations: np.ndarray) -> np.ndarray:
        if not env.uses_mission:  # trained without it; see navix_env
            observations[:, IMAGE_SIZE + 1 :] = 0
        return observations

    observations = prepare(envs.reset())
    hidden = jnp.zeros((num_envs, HIDDEN))
    finished = np.zeros(num_envs, dtype=int)
    successes, steps = 0, 0
    key = jax.random.key(seed)
    while (finished < per_env).any():
        key, step_key = jax.random.split(key)
        actions, hidden = act(jnp.asarray(observations), hidden, step_key)
        step = envs.step(np.asarray(actions))
        counted = finished < per_env
        steps += int(counted.sum())
        successes += int((step.successes & counted).sum())
        finished += step.dones & counted
        hidden = jnp.where(jnp.asarray(step.dones)[:, None], 0.0, hidden)
        observations = prepare(step.observations)
    total = per_env * num_envs
    return successes / total, steps / total


def _save_params(out_dir: Path, params) -> None:
    np.savez(out_dir / "params.npz", **{k: np.asarray(v) for k, v in params.items()})


def train(config: Config, out_dir: Path | None = None, hyper: Hyper = Hyper()) -> Result:
    started = time.time()
    env = NavixMiniGrid(config.env_id)
    init, update = make_train(env, hyper)

    @jax.jit
    def run_updates(runner):
        return jax.lax.scan(lambda r, _: update(r), runner, None, length=config.updates_per_call)

    runner = init(jax.random.key(config.seed))
    frames_per_call = hyper.num_envs * hyper.rollout * config.updates_per_call
    recent: deque[tuple[float, float]] = deque(maxlen=4)  # (episodes, successes) per call
    log = (out_dir / "log.jsonl").open("w") if out_dir else None
    frames, next_eval, eval_success, eval_steps = 0, 0, 0.0, 0.0

    def train_success() -> float:
        episodes = sum(e for e, _ in recent)
        return sum(s for _, s in recent) / episodes if episodes else 0.0

    while frames < config.max_frames:
        runner, metrics = run_updates(runner)
        frames += frames_per_call
        recent.append((float(metrics["episodes"].sum()), float(metrics["successes"].sum())))
        promising = train_success() >= config.stop_success and sum(e for e, _ in recent) >= 200
        if promising and frames >= next_eval:
            eval_success, eval_steps = evaluate(runner.params, env, config.eval_episodes, config.seed + 100_000)
            # If the real env disagrees with Navix, train on before asking again.
            next_eval = int(frames * 1.5)
        if out_dir and (frames // frames_per_call) % 20 == 0:
            # Keep the latest policy on disk so a run that is stopped early
            # still leaves something to evaluate or replay. (Not a resumable
            # checkpoint: optimiser and env state are not saved.)
            _save_params(out_dir, runner.params)
        if log:
            record = {
                "frames": frames,
                "navix_success": round(train_success(), 3),
                "minigrid_success": eval_success,
                "fps": round(frames / (time.time() - started)),
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
        if eval_success >= config.stop_success:
            break
    else:
        eval_success, eval_steps = evaluate(runner.params, env, config.eval_episodes, config.seed + 100_000)

    result = Result(
        env_id=config.env_id,
        frames=frames,
        train_success=train_success(),
        eval_success=eval_success,
        eval_mean_steps=eval_steps,
        solved=eval_success >= SOLVED_THRESHOLD,
        seconds=round(time.time() - started, 1),
    )
    if out_dir:
        _save_params(out_dir, runner.params)
        (out_dir / "result.json").write_text(
            json.dumps({"result": asdict(result), "config": asdict(config), "hyper": hyper._asdict()}, indent=2)
        )
    if log:
        log.close()
    return result
