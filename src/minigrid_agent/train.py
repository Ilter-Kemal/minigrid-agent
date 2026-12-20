"""Recurrent PPO training loop (the imperative shell around the pure pieces)."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from minigrid_agent.envs import VecEnv
from minigrid_agent.model import ActorCritic, RecurrentState
from minigrid_agent.novelty import NoveltyBonus
from minigrid_agent.observation import IMAGE_SIZE
from minigrid_agent.results import SOLVED_THRESHOLD, Result
from minigrid_agent.returns import gae



@dataclass(frozen=True)
class Config:
    env_id: str
    max_frames: int = 2_000_000
    seed: int = 0
    num_envs: int = 32
    rollout: int = 128
    recurrence: int = 16  # BPTT length; rollout must be a multiple of it
    epochs: int = 4
    minibatches: int = 4
    lr: float = 1e-3
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    # Deliberately small, and faded out as the task gets solved. In a freshly
    # generated level almost every view is new, so at 0.05 the bonus summed over
    # an episode outweighs the task reward (<= 1) and the agent prefers
    # wandering to finishing: GoToLocal fell from 0.94 to 0.28 success. At 0.01
    # with fading, KeyCorridorS3R2 goes from 0.00 (no bonus) to 1.00 in 190k frames.
    novelty_coef: float = 0.01
    novelty_fades: bool = True
    # Stop once training episodes succeed this often: more frames only cost time.
    stop_success: float = 0.97
    stop_window: int = 200
    eval_episodes: int = 100


def evaluate(model: ActorCritic, env_id: str, episodes: int, seed: int) -> tuple[float, float]:
    """Success rate and mean episode length, sampling from the policy.

    Sampling rather than argmax: a greedy recurrent policy can lock into a
    two-action loop it would otherwise jitter out of. Each env contributes the
    same number of episodes so short (successful) episodes are not
    over-represented.
    """
    num_envs = min(10, episodes)
    per_env = episodes // num_envs
    envs = VecEnv(env_id, num_envs, seed)
    observations = torch.from_numpy(envs.reset())
    state = model.initial_state(num_envs)
    finished = np.zeros(num_envs, dtype=int)
    successes, steps = 0, 0
    with torch.no_grad():
        while (finished < per_env).any():
            policy, _, state = model(observations, state)
            step = envs.step(policy.sample().numpy())
            counted = finished < per_env
            steps += int(counted.sum())
            successes += int((step.successes & counted).sum())
            finished += step.dones & counted
            keep = torch.from_numpy(~step.dones).float()[:, None]
            state = (state[0] * keep, state[1] * keep)
            observations = torch.from_numpy(step.observations)
    total = per_env * num_envs
    return successes / total, steps / total


def _ppo_update(
    model: ActorCritic,
    optimiser: torch.optim.Optimizer,
    config: Config,
    batch: dict[str, torch.Tensor],
    states: RecurrentState,
) -> None:
    """batch tensors are [T, N, ...]; states are the memory at each chunk start
    as recorded during the rollout ([T / recurrence, N, HIDDEN])."""
    length = config.recurrence
    chunks = states[0].shape[0]
    num_envs = states[0].shape[1]
    # A chunk is identified by (which slice of time, which env).
    chunk_ids = [(c, n) for c in range(chunks) for n in range(num_envs)]
    for _ in range(config.epochs):
        order = np.random.permutation(len(chunk_ids))
        for indices in np.array_split(order, config.minibatches):
            starts = torch.tensor([chunk_ids[i][0] for i in indices])
            envs = torch.tensor([chunk_ids[i][1] for i in indices])
            hidden, cell = states[0][starts, envs], states[1][starts, envs]
            loss = torch.zeros(())
            for offset in range(length):
                t = starts * length + offset
                keep = 1 - batch["episode_start"][t, envs][:, None]
                policy, value, (hidden, cell) = model(
                    batch["observations"][t, envs], (hidden * keep, cell * keep)
                )
                advantage = batch["advantages"][t, envs]
                ratio = (policy.log_prob(batch["actions"][t, envs]) - batch["log_probs"][t, envs]).exp()
                policy_loss = -torch.min(
                    ratio * advantage,
                    ratio.clamp(1 - config.clip, 1 + config.clip) * advantage,
                ).mean()
                value_loss = (value - batch["returns"][t, envs]).pow(2).mean()
                loss = loss + (
                    policy_loss
                    + config.value_coef * value_loss
                    - config.entropy_coef * policy.entropy().mean()
                )
            optimiser.zero_grad()
            (loss / length).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimiser.step()


def train(config: Config, out_dir: Path | None = None) -> Result:
    assert config.rollout % config.recurrence == 0
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    started = time.time()
    envs = VecEnv(config.env_id, config.num_envs, config.seed)
    model = ActorCritic(envs.num_actions)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-5)
    novelty = NoveltyBonus(config.num_envs)
    T, N = config.rollout, config.num_envs
    log = (out_dir / "log.jsonl").open("w") if out_dir else None

    observations = envs.reset()
    novelty(observations[:, :IMAGE_SIZE], np.ones(N, dtype=bool))
    state = model.initial_state(N)
    episode_start = np.ones(N, dtype=np.float32)
    recent: deque[bool] = deque(maxlen=config.stop_window)
    frames, update = 0, 0

    def train_success() -> float:
        return float(np.mean(recent)) if recent else 0.0

    while frames < config.max_frames:
        buffer_obs = np.empty((T, N, observations.shape[1]), dtype=np.uint8)
        actions = np.empty((T, N), dtype=np.int64)
        log_probs = np.empty((T, N), dtype=np.float32)
        values = np.empty((T, N), dtype=np.float32)
        rewards = np.empty((T, N), dtype=np.float32)
        dones = np.empty((T, N), dtype=np.float32)
        starts = np.empty((T, N), dtype=np.float32)
        chunk_hidden, chunk_cell = [], []
        novelty_coef = config.novelty_coef * (1 - train_success() if config.novelty_fades else 1)
        with torch.no_grad():
            for t in range(T):
                keep = torch.from_numpy(1 - episode_start)[:, None]
                state = (state[0] * keep, state[1] * keep)
                if t % config.recurrence == 0:
                    chunk_hidden.append(state[0])
                    chunk_cell.append(state[1])
                policy, value, next_state = model(torch.from_numpy(observations), state)
                action = policy.sample()
                step = envs.step(action.numpy())
                buffer_obs[t], starts[t] = observations, episode_start
                actions[t], log_probs[t] = (
                    action.numpy(),
                    policy.log_prob(action).numpy(),
                )
                values[t], dones[t] = value.numpy(), step.dones
                bonus = novelty(step.observations[:, :IMAGE_SIZE], step.dones)
                rewards[t] = step.rewards + novelty_coef * bonus
                recent.extend(step.successes[step.dones].tolist())
                observations, state = step.observations, next_state
                episode_start = step.dones.astype(np.float32)
            keep = torch.from_numpy(1 - episode_start)[:, None]
            _, last_value, _ = model(torch.from_numpy(observations), (state[0] * keep, state[1] * keep))
        advantages, returns = gae(rewards, values, dones, last_value.numpy(), config.gamma, config.lam)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batch = {
            "observations": torch.from_numpy(buffer_obs),
            "actions": torch.from_numpy(actions),
            "log_probs": torch.from_numpy(log_probs),
            "advantages": torch.from_numpy(advantages),
            "returns": torch.from_numpy(returns),
            "episode_start": torch.from_numpy(starts),
        }
        _ppo_update(
            model,
            optimiser,
            config,
            batch,
            (torch.stack(chunk_hidden), torch.stack(chunk_cell)),
        )
        frames += T * N
        update += 1
        if log and update % 5 == 0:
            record = {
                "frames": frames,
                "success": round(train_success(), 3),
                "episodes": len(recent),
                "fps": round(frames / (time.time() - started)),
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
        if len(recent) == config.stop_window and train_success() >= config.stop_success:
            break

    eval_success, eval_steps = evaluate(model, config.env_id, config.eval_episodes, config.seed + 100_000)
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
        torch.save(model.state_dict(), out_dir / "model.pt")
        (out_dir / "result.json").write_text(
            json.dumps({"result": asdict(result), "config": asdict(config)}, indent=2)
        )
    if log:
        log.close()
    return result
