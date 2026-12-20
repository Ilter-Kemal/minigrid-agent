# minigrid-agent

One RL recipe for every registered [MiniGrid](https://minigrid.farama.org) and BabyAI env:
recurrent PPO (LSTM), a mission-conditioned (FiLM) encoder over the symbolic 7x7 view,
and a small episodic novelty bonus for the sparse-reward tasks. One agent is trained per env.

```bash
uv run minigrid-agent train MiniGrid-DoorKey-8x8-v0
uv run minigrid-agent sweep --frames 1000000   # every env not yet solved; resumable
uv run minigrid-agent report                   # runs/ -> RESULTS.md
uv run pytest
```

"Solved" means >= 90% success over 100 held-out episodes (success = episode ends with positive reward).

## Layout

| Module | Role |
|---|---|
| `observation.py` | boundary: gym dict obs -> one uint8 vector (view, direction, mission tokens) |
| `returns.py`, `novelty.py` | pure core: GAE, count-based bonus |
| `model.py` | actor-critic |
| `envs.py` | env registry + in-process vector env |
| `train.py` | PPO loop, evaluation |
| `cli.py` | train / sweep / report |

## Things that were not obvious

- **The novelty bonus must be small and fade.** See the comment on `Config.novelty_coef`.
- **minigrid 3.3.0 ships without its WFC pattern images**; they are vendored in `wfc_patterns/`.
- `MiniGrid-Playground-v0` is excluded: it has no goal or reward.
