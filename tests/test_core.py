import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from minigrid_agent.novelty import NoveltyBonus
from minigrid_agent.observation import (
    MISSION_LEN,
    OBS_SIZE,
    UNK,
    encode_observation,
    tokenise,
)
from minigrid_agent.returns import gae


def test_gae_with_lambda_one_is_the_discounted_return_minus_value():
    rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    values = np.zeros((3, 1), dtype=np.float32)
    dones = np.zeros((3, 1), dtype=np.float32)
    _, returns = gae(rewards, values, dones, np.array([10.0], dtype=np.float32), 0.5, 1.0)
    assert np.allclose(
        returns[:, 0],
        [1 + 0.5 * 2 + 0.25 * 3 + 0.125 * 10, 2 + 0.5 * 3 + 0.25 * 10, 3 + 5],
    )


def test_gae_does_not_leak_reward_across_an_episode_boundary():
    # Otherwise an agent is credited for reward earned by the *next* episode.
    rewards = np.array([[0.0], [0.0], [100.0]], dtype=np.float32)
    dones = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
    values = np.zeros((3, 1), dtype=np.float32)
    _, returns = gae(rewards, values, dones, np.array([50.0], dtype=np.float32), 0.99, 0.95)
    assert returns[0, 0] == 0 and returns[1, 0] == 0


@given(
    st.lists(st.floats(-1, 1, width=32), min_size=1, max_size=20),
    st.floats(0, 1),
    st.floats(0, 1),
)
def test_gae_is_zero_when_the_critic_is_exactly_right(rewards, gamma, lam):
    # With a perfect value function there is nothing left to learn from.
    r = np.array(rewards, dtype=np.float64)[:, None]
    true = np.zeros(len(r) + 1)
    for t in reversed(range(len(r))):
        true[t] = r[t, 0] + gamma * true[t + 1]
    advantages, _ = gae(r, true[:-1, None], np.zeros_like(r), true[-1:], gamma, lam)
    assert np.allclose(advantages, 0, atol=1e-5)


def view(value: int) -> np.ndarray:
    return np.full((1, 4), value, dtype=np.uint8)


NOT_DONE, DONE = np.array([False]), np.array([True])


def test_novelty_pays_once_per_episode_so_it_cannot_be_farmed():
    bonus = NoveltyBonus(1)
    assert bonus(view(1), NOT_DONE)[0] == 1.0
    assert bonus(view(1), NOT_DONE)[0] == 0.0


def test_novelty_fades_for_views_that_have_become_routine():
    bonus = NoveltyBonus(1)
    paid = []
    for _ in range(4):
        paid.append(bonus(view(1), NOT_DONE)[0])
        bonus(view(0), DONE)  # new episode
    assert np.allclose(paid, [1, 2**-0.5, 3**-0.5, 0.5])


def test_novelty_does_not_pay_for_the_view_a_reset_hands_out():
    bonus = NoveltyBonus(1)
    assert bonus(view(7), DONE)[0] == 0.0
    # ...but that view now counts as seen in the new episode.
    assert bonus(view(7), NOT_DONE)[0] == 0.0


def test_unknown_words_map_to_unk_and_long_missions_truncate():
    tokens = tokenise("go to the zorblax " + "then " * 100)
    assert tokens[3] == UNK and len(tokens) == MISSION_LEN and tokens.all()


def test_encoding_distinguishes_missions_that_differ_only_in_colour():
    def obs(mission):
        return {
            "image": np.zeros((7, 7, 3), dtype=np.uint8),
            "direction": 2,
            "mission": mission,
        }

    red, blue = (
        encode_observation(obs("go to the red door")),
        encode_observation(obs("go to the blue door")),
    )
    assert red.shape == (OBS_SIZE,) and (red != blue).sum() == 1
