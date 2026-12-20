"""Navix envs presented exactly as the real MiniGrid env would present them.

Navix supplies the dynamics; this module supplies the observation, in the
same uint8 layout as `minigrid_agent.observation` ([view | direction |
mission tokens]) so a policy trained here can be run unchanged on MiniGrid.

Navix has no text missions. For the families where the mission carries
information the view does not (which door, which object) the MiniGrid
sentence is rebuilt from Navix's mission target. Elsewhere the mission is
redundant, so it is zeroed here *and* at evaluation (`uses_mission`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import navix as nx
from jax import Array
from navix import observations
from navix.environments.registry import registry

from minigrid_agent.envs import make_env
from minigrid_agent.jx.view import EMPTY_CELL, minigrid_view
from minigrid_agent.observation import MISSION_LEN, VOCAB, tokenise

_COLOUR_TOKENS = jnp.asarray([VOCAB[c] for c in ("red", "green", "blue", "purple", "yellow", "grey")])
# Indexed by MiniGrid object id (4 door, 5 key, 6 ball, 7 box).
_TYPE_TOKENS = jnp.asarray([0, 0, 0, 0, VOCAB["door"], VOCAB["key"], VOCAB["ball"], VOCAB["box"]])
_PICKABLE = ("key", "ball", "box")
_FETCH_SYNTAXES = ("get a", "go get a", "fetch a", "go fetch a", "you must fetch a")
_C, _T = "<colour>", "<type>"


def navix_id(minigrid_id: str) -> str | None:
    """The Navix env implementing a MiniGrid id, if there is one."""
    name = minigrid_id.removeprefix("MiniGrid-").rsplit("-v", 1)[0]
    if name.startswith("Dynamic-Obstacles-Random-"):
        name = name.replace("Random-", "") + "-Random"
    candidate = f"Navix-{name}-v0"
    return candidate if minigrid_id.startswith("MiniGrid-") and candidate in registry() else None


def _templates(minigrid_id: str) -> list[str] | None:
    if "GoToDoor" in minigrid_id:
        return [f"go to the {_C} door"]
    if "GoToObject" in minigrid_id:
        return [f"go to the {_C} {_T}"]
    if "Fetch" in minigrid_id:
        return [f"{syntax} {_C} {_T}" for syntax in _FETCH_SYNTAXES]
    if "PutNear" in minigrid_id:
        return [f"put the {_C} {_T} near the {_C} {_T}"]
    if "ObstructedMaze" in minigrid_id:
        return [f"pick up the {_C} ball"]
    return None


def _compile(template: str) -> tuple[Array, Array, Array]:
    """A template as (fixed tokens, colour-slot index per position, type-slot
    index per position); slot index -1 means 'not a slot'. The n-th colour and
    n-th type slot both refer to the n-th mission target."""
    words = template.split()
    fixed = tokenise(" ".join("a" if w in (_C, _T) else w for w in words))
    colour_slot = -jnp.ones(MISSION_LEN, dtype=jnp.int32)
    type_slot = -jnp.ones(MISSION_LEN, dtype=jnp.int32)
    seen = {_C: 0, _T: 0}
    for position, word in enumerate(words):
        if word == _C:
            colour_slot = colour_slot.at[position].set(seen[_C])
        elif word == _T:
            type_slot = type_slot.at[position].set(seen[_T])
        if word in seen:
            seen[word] += 1
    return jnp.asarray(fixed, dtype=jnp.int32), colour_slot, type_slot


def _symbols(entity) -> Array:
    colour = entity.colour if hasattr(entity, "colour") else jnp.zeros(entity.shape)
    return jnp.stack([entity.tag, colour, entity.symbolic_state], axis=-1).astype(jnp.uint8)


def full_grid(state) -> Array:
    """`Grid.encode()` for a Navix state: u8[W, H, 3], agent not drawn.

    Written with comparisons rather than scatters: Navix parks picked-up
    objects at an off-grid position, and relying on out-of-bounds writes being
    dropped is exactly what the Apple-GPU backend gets wrong.
    """
    height, width = state.grid.shape
    cells = jnp.where(
        state.grid[..., None] == -1,
        jnp.asarray([2, 5, 0], dtype=jnp.uint8),
        jnp.asarray([1, 0, 0], dtype=jnp.uint8),
    )
    rows = jnp.arange(height)[None, :, None]
    columns = jnp.arange(width)[None, None, :]
    for name, entity in state.entities.items():
        if name == "player":
            continue
        here = (entity.position[:, 0, None, None] == rows) & (entity.position[:, 1, None, None] == columns)
        symbols = _symbols(entity)
        if name == "door":
            # Navix's KeyCorridor pads its door list with never-openable
            # placeholders where MiniGrid simply has wall.
            wall = jnp.asarray([2, 5, 0], dtype=jnp.uint8)
            symbols = jnp.where((entity.requires == _NEVER_OPENS)[:, None], wall, symbols)
        symbol = (here[..., None] * symbols[:, None, None, :]).max(axis=0)
        cells = jnp.where(here.any(axis=0)[..., None], symbol, cells)
    return jnp.swapaxes(cells, 0, 1)


def _carrying(state) -> Array:
    pocket = state.entities["player"].pocket[0]
    carried = EMPTY_CELL
    for name in _PICKABLE:
        if name in state.entities:
            entity = state.entities[name]
            held = (entity.id == pocket) & (pocket >= 0)
            symbol = (held[:, None] * _symbols(entity)).max(axis=0)
            carried = jnp.where(held.any(), symbol, carried)
    return carried


_FORWARD, _PICKUP, _DROP, _NO_OP = 2, 3, 4, 6  # MiniGrid action ids; 6 is `done`
_NEVER_OPENS = -2
# (row, column) step for Navix directions east, south, west, north.
_AHEAD = jnp.asarray([[0, 1], [1, 0], [0, -1], [-1, 0]])


def _keep_key_after_unlock(before: nx.Timestep, after: nx.Timestep, action: Array) -> nx.Timestep:
    """Undo Navix's one departure from MiniGrid's rules that matters here:
    unlocking a door consumes the key. In MiniGrid the agent is still holding
    it, and so has to drop it before it can pick anything else up. A policy
    trained without this scored 100% on Navix's ObstructedMaze-1Dl and 0% on
    MiniGrid's: it walked up to the ball and could not take it.

    A pocket can only empty by dropping or by this consumption, and a consumed
    key stays parked off-grid exactly as a carried one is, so restoring the
    pocket id is all it takes.
    """
    held = before.state.entities["player"].pocket
    player = after.state.entities["player"]
    consumed = (held >= 0) & (player.pocket < 0) & (action != _DROP)
    player = player.replace(pocket=jnp.where(consumed, held, player.pocket))
    return after.replace(state=after.state.replace(entities={**after.state.entities, "player": player}))


class EnvState(NamedTuple):
    timestep: nx.Timestep
    mission: Array  # u8[MISSION_LEN], fixed for the episode
    palette: Array  # i32[6]: the colour each Navix colour is shown as this episode


def _recolour(cells: Array, palette: Array) -> Array:
    """Apply the episode's palette to doors, keys, balls and boxes (never to
    walls, goals or lava, whose colours are fixed in MiniGrid)."""
    kind, colour = cells[..., 0], cells[..., 1]
    shown = jnp.where((kind >= 4) & (kind <= 7), palette[jnp.clip(colour, 0, 5)], colour)
    return jnp.stack([kind, shown.astype(cells.dtype), cells[..., 2]], axis=-1)


class Transition(NamedTuple):
    observation: Array  # of the state the agent acts in next (post-reset if done)
    reward: Array
    done: Array
    success: Array


@dataclass(frozen=True)
class NavixMiniGrid:
    """`reset` / `step` for one env; vmap them for a batch."""

    minigrid_id: str

    def __post_init__(self) -> None:
        reference = make_env(self.minigrid_id).unwrapped
        templates = _templates(self.minigrid_id)
        set_ = object.__setattr__
        set_(
            self,
            "env",
            nx.make(
                navix_id(self.minigrid_id),
                observation_fn=observations.none,
                max_steps=int(reference.max_steps),  # Navix's own limits are shorter
            ),
        )
        # Navix's KeyCorridor hides a goal square behind the locked door;
        # MiniGrid's hides a ball that must be picked up. Same layout, so the
        # goal is shown as a ball and success is redefined as picking it up.
        set_(self, "goal_is_ball", "KeyCorridor" in self.minigrid_id)
        set_(self, "see_through_walls", bool(reference.see_through_walls))
        set_(self, "num_actions", int(reference.action_space.n))
        set_(self, "uses_mission", templates is not None)
        # Navix's ObstructedMaze always uses a red key and door with a ball of
        # random colour; MiniGrid uses a blue ball with a key and door of
        # random colour. A policy trained on the former scored 0% on the
        # latter. Colour names do not affect dynamics (keys match doors by id),
        # so showing each episode through a random colour permutation covers
        # MiniGrid's colouring without touching Navix.
        set_(self, "randomise_colours", "ObstructedMaze" in self.minigrid_id or self.goal_is_ball)
        set_(self, "_templates", [_compile(t) for t in templates] if templates else [])

    def _mission(self, state, palette: Array) -> Array:
        if not self._templates:
            return jnp.zeros(MISSION_LEN, dtype=jnp.uint8)
        targets = state.mission
        colours = jnp.stack([jnp.asarray(t.colour).reshape(()) for t in targets]).astype(jnp.int32)
        colours = palette[colours]
        types = []
        for target in targets:
            kind = jnp.asarray(4)  # a target that is not a pickable object is a door
            for name in _PICKABLE:
                if name in state.entities:
                    at_target = (state.entities[name].position == target.position).all(axis=-1).any()
                    kind = jnp.where(at_target, state.entities[name].tag[0].astype(jnp.int32), kind)
            types.append(kind)
        types = jnp.stack(types)
        # MiniGrid picks a phrasing at random; any value fixed for the episode will do.
        choice = (jnp.sum(targets[0].position) + colours[0]) % len(self._templates)
        fixed = jnp.stack([t[0] for t in self._templates])[choice]
        colour_slot = jnp.stack([t[1] for t in self._templates])[choice]
        type_slot = jnp.stack([t[2] for t in self._templates])[choice]
        last = len(targets) - 1
        tokens = jnp.where(
            colour_slot >= 0, _COLOUR_TOKENS[colours[jnp.clip(colour_slot, 0, last)]], fixed
        )
        tokens = jnp.where(type_slot >= 0, _TYPE_TOKENS[types[jnp.clip(type_slot, 0, last)]], tokens)
        return tokens.astype(jnp.uint8)

    def _observe(self, state, mission: Array, palette: Array) -> Array:
        player = state.entities["player"]
        position = player.position[0][::-1]  # Navix is (row, column); MiniGrid is (x, y)
        direction = player.direction[0]
        grid = full_grid(state)
        if self.goal_is_ball:
            ball = jnp.asarray([6, 1, 0], dtype=jnp.uint8)  # recoloured by the palette below
            grid = jnp.where((grid[..., 0] == 8)[..., None], ball, grid)
        grid = _recolour(grid, palette)
        carrying = _recolour(_carrying(state), palette)
        view = minigrid_view(grid, position, direction, carrying, self.see_through_walls)
        return jnp.concatenate([view.reshape(-1), direction[None].astype(jnp.uint8), mission])

    def reset(self, key: Array) -> tuple[EnvState, Array]:
        level_key, palette_key = jax.random.split(key)
        timestep = self.env.reset(level_key)
        palette = jax.random.permutation(palette_key, 6) if self.randomise_colours else jnp.arange(6)
        mission = self._mission(timestep.state, palette)
        return EnvState(timestep, mission, palette), self._observe(timestep.state, mission, palette)

    def step(
        self, env_state: EnvState, action: Array, fresh: tuple[EnvState, Array]
    ) -> tuple[EnvState, Transition]:
        """One transition; when it ends the episode, continue from `fresh`
        (a `reset` output) in the same call.

        The fresh episode is passed in rather than generated here because
        under vmap a conditional reset is computed for every env on every
        step, and level generation (MultiRoom's rejection sampling) costs far
        more than a step: generating in-step ran at 2k frames/s. The caller
        generates a batch of resets once per several steps instead.

        (Navix's own autoreset is not used: it spends a whole extra step on
        the reset and ignores that step's action, feeding PPO junk transitions.)
        """
        # MiniGrid's hands hold one thing: picking up with full hands does
        # nothing. Navix lets it succeed, so its ObstructedMaze policy never
        # learned to put the key down and, on MiniGrid, stood at the ball
        # pressing pickup until the episode timed out.
        hands_full = env_state.timestep.state.entities["player"].pocket[0] >= 0
        state = env_state.timestep.state
        player = state.entities["player"]
        ahead = player.position[0] + _AHEAD[player.direction[0]]  # (row, column)
        # MiniGrid only lets you put something down on an empty floor cell.
        # Navix accepts any walkable cell, and its KeyCorridorS6R3 policy
        # learned to leave the key in the doorway it had just unlocked: 100%
        # in Navix, 59% on MiniGrid, every failure a refused drop.
        height, width = state.grid.shape
        on_grid = (ahead[0] >= 0) & (ahead[0] < height) & (ahead[1] >= 0) & (ahead[1] < width)
        cell_ahead = full_grid(state)[jnp.clip(ahead[1], 0, width - 1), jnp.clip(ahead[0], 0, height - 1), 0]
        action = jnp.where((action == _DROP) & ~(on_grid & (cell_ahead == 1)), _NO_OP, action)
        took_ball = jnp.asarray(False)
        if self.goal_is_ball:
            facing_ball = (ahead == state.entities["goal"].position[0]).all()
            took_ball = facing_ball & (action == _PICKUP) & ~hands_full
            # A ball cannot be walked onto, and Navix must never see its goal
            # "reached". (Dropping the key on the goal square used to count as
            # reaching it; the drop rule above now rules that out too.)
            action = jnp.where(facing_ball & (action == _FORWARD), _NO_OP, action)
        action = jnp.where((action == _PICKUP) & hands_full, _NO_OP, action)
        stepped = _keep_key_after_unlock(env_state.timestep, self.env._step(env_state.timestep, action), action)
        if self.goal_is_ball:  # Navix's own notion of success no longer applies
            stepped = stepped.replace(step_type=jnp.where(stepped.step_type == 2, 0, stepped.step_type))
        done = (stepped.step_type > 0) | took_ball
        reward = jnp.where(took_ball, 1 - 0.9 * stepped.t / self.env.max_steps, stepped.reward)
        fresh_state, fresh_observation = fresh
        continuing = EnvState(stepped, env_state.mission, env_state.palette)
        next_state = jax.tree.map(lambda new, old: jnp.where(done, new, old), fresh_state, continuing)
        ongoing = self._observe(stepped.state, env_state.mission, env_state.palette)
        observation = jnp.where(done, fresh_observation, ongoing)
        success = took_ball | ((stepped.step_type == 2) & (stepped.reward > 0))
        return next_state, Transition(observation, reward, done, success)
