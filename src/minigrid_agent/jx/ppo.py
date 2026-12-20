"""Recurrent PPO compiled end to end (rollout, GAE, update) with JAX.

Structure follows purejaxrl's ppo_rnn (Lu et al., 2022): the whole
rollout-and-update step is one jitted function over thousands of envs.
The network is hand-rolled from matmuls on purpose - the Apple-GPU backend
is experimental, and plain dense algebra is the part of it that is safe.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import Array

from minigrid_agent.jx.navix_env import NavixMiniGrid
from minigrid_agent.observation import IMAGE_SIZE, VOCAB_SIZE

HIDDEN = 256
MISSION_TOKENS = 12  # the longest mission that carries information is 8 tokens
_FEATURES = 49 * (11 + 6 + 3) + 4 + MISSION_TOKENS * VOCAB_SIZE
_COUNT_BITS, _EPISODE_BITS = 20, 11


class Hyper(NamedTuple):
    # 1024 x 16 minimised wall-clock to solve DoorKey-8x8 / KeyCorridorS3R2 on
    # the M4 Pro GPU (~20 s); 2048 x 64 took ~55 s despite 2x the frames/s.
    num_envs: int = 1024
    rollout: int = 16
    reset_every: int = 16  # steps between batches of freshly generated levels
    epochs: int = 4
    minibatches: int = 4
    lr: float = 5e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    novelty_coef: float = 0.01


def init_params(key: Array, num_actions: int = 7) -> dict[str, Array]:
    keys = jax.random.split(key, 6)
    ortho = jax.nn.initializers.orthogonal
    return {
        "w1": ortho(2**0.5)(keys[0], (_FEATURES, HIDDEN)),
        "b1": jnp.zeros(HIDDEN),
        "w2": ortho(2**0.5)(keys[1], (HIDDEN, HIDDEN)),
        "b2": jnp.zeros(HIDDEN),
        "gru_x": ortho()(keys[2], (HIDDEN, 3 * HIDDEN)),
        "gru_h": ortho()(keys[3], (HIDDEN, 3 * HIDDEN)),
        "gru_b": jnp.zeros(3 * HIDDEN),
        "actor": ortho(0.01)(keys[4], (HIDDEN, num_actions)),
        "critic": ortho(1.0)(keys[5], (HIDDEN, 1)),
    }


def _features(observation: Array) -> Array:
    """One-hot everything: the view is categorical ids, not intensities."""
    view = observation[..., :IMAGE_SIZE].reshape(*observation.shape[:-1], 49, 3)
    parts = [
        jax.nn.one_hot(view[..., 0], 11).reshape(*observation.shape[:-1], -1),
        jax.nn.one_hot(view[..., 1], 6).reshape(*observation.shape[:-1], -1),
        jax.nn.one_hot(view[..., 2], 3).reshape(*observation.shape[:-1], -1),
        jax.nn.one_hot(observation[..., IMAGE_SIZE], 4),
        jax.nn.one_hot(
            observation[..., IMAGE_SIZE + 1 : IMAGE_SIZE + 1 + MISSION_TOKENS], VOCAB_SIZE
        ).reshape(*observation.shape[:-1], -1),
    ]
    return jnp.concatenate(parts, axis=-1)


def policy_step(
    params: dict[str, Array], observation: Array, hidden: Array, num_actions: int
) -> tuple[Array, Array, Array]:
    """(action logits, value, next hidden) for a batch of observations."""
    x = jax.nn.relu(_features(observation) @ params["w1"] + params["b1"])
    x = jax.nn.relu(x @ params["w2"] + params["b2"])
    gx = x @ params["gru_x"] + params["gru_b"]
    gh = hidden @ params["gru_h"]
    reset_gate = jax.nn.sigmoid(gx[..., :HIDDEN] + gh[..., :HIDDEN])
    update_gate = jax.nn.sigmoid(gx[..., HIDDEN : 2 * HIDDEN] + gh[..., HIDDEN : 2 * HIDDEN])
    candidate = jnp.tanh(gx[..., 2 * HIDDEN :] + reset_gate * gh[..., 2 * HIDDEN :])
    hidden = (1 - update_gate) * candidate + update_gate * hidden
    logits = hidden @ params["actor"]
    # Dynamic-Obstacles has 3 actions in MiniGrid; never learn to rely on the rest.
    logits = jnp.where(jnp.arange(logits.shape[-1]) < num_actions, logits, -1e9)
    return logits, (hidden @ params["critic"])[..., 0], hidden


_AGENT_CELL = 3 * 7 + 6  # the view is [x, y]; the agent stands at (3, 6)


def structural_view(view: Array) -> Array:
    """The view with loose objects (keys, balls, boxes) on the floor erased,
    keeping walls, doors and their state, and whatever the agent is holding.

    Novelty is counted on this, not the raw view. Counting raw views paid the
    agent for every new arrangement of movable objects, and on
    ObstructedMaze-1Dlhb it learned to carry the box and ball around the first
    room for the whole episode (28 pickups and drops, door never opened, 0%
    after 100M steps). Structure only changes by going somewhere new or
    opening something, which is the exploration the bonus is for.
    """
    cells = view.reshape(*view.shape[:-1], 49, 3)
    kind = cells[..., 0]
    loose = (kind >= 5) & (kind <= 7) & (jnp.arange(49) != _AGENT_CELL)
    empty = jnp.asarray([1, 0, 0], dtype=view.dtype)
    return jnp.where(loose[..., None], empty, cells).reshape(view.shape)


class Novelty(NamedTuple):
    lifetime: Array  # i32[2**_COUNT_BITS] hashed visit counts
    episode: Array  # bool[N, 2**_EPISODE_BITS] hashed "seen this episode"


def _hashes(view: Array, weights: Array) -> tuple[Array, Array]:
    mixed = (view.astype(jnp.uint32)[..., None] * weights).sum(axis=-2)  # wraps mod 2**32
    return (
        (mixed[..., 0] >> (32 - _COUNT_BITS)).astype(jnp.int32),
        (mixed[..., 1] >> (32 - _EPISODE_BITS)).astype(jnp.int32),
    )


def novelty_bonus(novelty: Novelty, view: Array, done: Array, weights: Array) -> tuple[Novelty, Array]:
    """Same rule as `minigrid_agent.novelty.NoveltyBonus` - 1/sqrt(lifetime
    count) on the first sight of a view in an episode - with hash tables in
    place of dicts so it can live inside the compiled rollout. Collisions make
    the bonus slightly stingy, never generous, as does counting all of a
    step's visits before paying (envs that see the same new view at once
    share the post-step count)."""
    count_index, episode_index = _hashes(structural_view(view), weights)
    slots = jnp.arange(novelty.episode.shape[1])
    this_slot = slots[None, :] == episode_index[:, None]
    episode = novelty.episode & ~done[:, None]
    first_sight = ~(episode & this_slot).any(axis=1)
    episode = episode | this_slot
    lifetime = novelty.lifetime.at[count_index].add(first_sight.astype(jnp.int32))
    bonus = first_sight * ~done / jnp.sqrt(jnp.maximum(lifetime[count_index], 1))
    return Novelty(lifetime, episode), bonus


class Runner(NamedTuple):
    params: dict[str, Array]
    opt_state: optax.OptState
    env_state: object
    observation: Array
    episode_start: Array
    hidden: Array
    novelty: Novelty
    success_rate: Array  # running estimate; fades the novelty bonus
    key: Array


def make_train(env: NavixMiniGrid, hyper: Hyper):
    """Returns (init, update): `update(runner) -> (runner, metrics)` is one
    rollout plus PPO update, jittable and scannable."""
    num_envs, num_actions = hyper.num_envs, env.num_actions
    optimiser = optax.chain(optax.clip_by_global_norm(hyper.max_grad_norm), optax.adam(hyper.lr, eps=1e-5))
    hash_weights = jax.random.bits(jax.random.key(7), (IMAGE_SIZE, 2), dtype=jnp.uint32) | 1
    reset_batch = jax.vmap(env.reset)
    step_batch = jax.vmap(env.step)

    def init(key: Array) -> Runner:
        key, params_key, reset_key = jax.random.split(key, 3)
        params = init_params(params_key)
        env_state, observation = reset_batch(jax.random.split(reset_key, num_envs))
        novelty = Novelty(
            jnp.zeros(2**_COUNT_BITS, dtype=jnp.int32),
            jnp.zeros((num_envs, 2**_EPISODE_BITS), dtype=bool),
        )
        return Runner(
            params,
            optimiser.init(params),
            env_state,
            observation,
            jnp.ones(num_envs, dtype=bool),
            jnp.zeros((num_envs, HIDDEN)),
            novelty,
            jnp.zeros(()),
            key,
        )

    def rollout_chunk(carry, key):
        """`reset_every` steps sharing one batch of pre-generated levels."""
        params, novelty_coef = carry[-2:]
        fresh = reset_batch(jax.random.split(key, num_envs))

        def one_step(carry, key):
            env_state, observation, episode_start, hidden, novelty = carry
            hidden = jnp.where(episode_start[:, None], 0.0, hidden)
            logits, value, next_hidden = policy_step(params, observation, hidden, num_actions)
            action = jax.random.categorical(key, logits)
            log_prob = jax.nn.log_softmax(logits)[jnp.arange(num_envs), action]
            env_state, transition = step_batch(env_state, action, fresh)
            novelty, bonus = novelty_bonus(
                novelty, transition.observation[:, :IMAGE_SIZE], transition.done, hash_weights
            )
            stored = {
                "observation": observation,
                "episode_start": episode_start,
                "action": action,
                "log_prob": log_prob,
                "value": value,
                "reward": transition.reward + novelty_coef * bonus,
                "done": transition.done,
                "success": transition.success,
            }
            return (env_state, transition.observation, transition.done, next_hidden, novelty), stored

        inner, stored = jax.lax.scan(one_step, carry[:-2], jax.random.split(key, hyper.reset_every))
        return (*inner, params, novelty_coef), stored

    def loss_fn(params, batch, initial_hidden):
        def unroll(hidden, step):
            hidden = jnp.where(step["episode_start"][:, None], 0.0, hidden)
            logits, value, hidden = policy_step(params, step["observation"], hidden, num_actions)
            return hidden, (logits, value)

        _, (logits, value) = jax.lax.scan(unroll, initial_hidden, batch)
        log_probs = jax.nn.log_softmax(logits)
        taken = jnp.take_along_axis(log_probs, batch["action"][..., None], axis=-1)[..., 0]
        ratio = jnp.exp(taken - batch["log_prob"])
        advantage = batch["advantage"]
        policy_loss = -jnp.minimum(
            ratio * advantage, jnp.clip(ratio, 1 - hyper.clip, 1 + hyper.clip) * advantage
        ).mean()
        value_loss = jnp.square(value - batch["target"]).mean()
        entropy = -(jnp.exp(log_probs) * jnp.where(log_probs > -1e8, log_probs, 0.0)).sum(-1).mean()
        return policy_loss + hyper.value_coef * value_loss - hyper.entropy_coef * entropy

    def update(runner: Runner) -> tuple[Runner, dict[str, Array]]:
        key, rollout_key, update_key = jax.random.split(runner.key, 3)
        initial_hidden = jnp.where(runner.episode_start[:, None], 0.0, runner.hidden)
        novelty_coef = hyper.novelty_coef * (1 - runner.success_rate)
        carry = (
            runner.env_state,
            runner.observation,
            runner.episode_start,
            runner.hidden,
            runner.novelty,
            runner.params,
            novelty_coef,
        )
        chunks = hyper.rollout // hyper.reset_every
        carry, batch = jax.lax.scan(rollout_chunk, carry, jax.random.split(rollout_key, chunks))
        env_state, observation, episode_start, hidden, novelty = carry[:5]
        batch = jax.tree.map(lambda x: x.reshape(hyper.rollout, *x.shape[2:]), batch)

        bootstrap_hidden = jnp.where(episode_start[:, None], 0.0, hidden)
        _, last_value, _ = policy_step(runner.params, observation, bootstrap_hidden, num_actions)

        def gae_step(carry, step):
            running, next_value = carry
            alive = 1.0 - step["done"]
            delta = step["reward"] + hyper.gamma * next_value * alive - step["value"]
            running = delta + hyper.gamma * hyper.lam * alive * running
            return (running, step["value"]), running

        _, advantage = jax.lax.scan(gae_step, (jnp.zeros(num_envs), last_value), batch, reverse=True)
        batch["target"] = advantage + batch["value"]
        batch["advantage"] = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        def epoch(carry, key):
            # Minibatches are whole env trajectories, so each keeps its true
            # starting memory and backpropagates through the full rollout.
            groups = jax.random.permutation(key, num_envs).reshape(hyper.minibatches, -1)

            def minibatch(carry, envs):
                params, opt_state = carry
                grads = jax.grad(loss_fn)(
                    params, jax.tree.map(lambda x: x[:, envs], batch), initial_hidden[envs]
                )
                updates, opt_state = optimiser.update(grads, opt_state)
                return (optax.apply_updates(params, updates), opt_state), None

            return jax.lax.scan(minibatch, carry, groups)[0], None

        (params, opt_state), _ = jax.lax.scan(
            epoch, (runner.params, runner.opt_state), jax.random.split(update_key, hyper.epochs)
        )
        episodes = batch["done"].sum()
        successes = batch["success"].sum()
        rate = successes / jnp.maximum(episodes, 1)
        success_rate = jnp.where(episodes > 0, 0.5 * runner.success_rate + 0.5 * rate, runner.success_rate)
        runner = Runner(
            params, opt_state, env_state, observation, episode_start, hidden, novelty, success_rate, key
        )
        return runner, {"episodes": episodes, "successes": successes}

    return init, update
