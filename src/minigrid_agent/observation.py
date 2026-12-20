"""Boundary parsing: MiniGrid's dict observation -> one fixed-size uint8 vector.

Everything past this module (novelty counts, rollout storage, the network)
deals only in that vector, so no component needs to know about gymnasium dicts
or free-text missions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

VIEW = 7
IMAGE_SIZE = VIEW * VIEW * 3
MISSION_LEN = 48  # longest mission seen across all registered envs is 37 tokens
OBS_SIZE = IMAGE_SIZE + 1 + MISSION_LEN

PAD, UNK = 0, 1
# Frozen rather than grown at runtime: token ids must be identical across the
# independent training processes of a sweep and across checkpoints.
WORDS = [
    ",",
    "a",
    "after",
    "and",
    "at",
    "avoid",
    "ball",
    "behind",
    "blue",
    "box",
    "door",
    "end",
    "fetch",
    "find",
    "from",
    "front",
    "get",
    "go",
    "goal",
    "green",
    "grey",
    "hallway",
    "in",
    "key",
    "lava",
    "left",
    "matching",
    "must",
    "near",
    "next",
    "object",
    "of",
    "on",
    "open",
    "opening",
    "pick",
    "purple",
    "put",
    "reach",
    "red",
    "right",
    "room",
    "rooms",
    "square",
    "the",
    "then",
    "to",
    "traverse",
    "unlock",
    "up",
    "use",
    "yellow",
    "you",
    "your",
    "maze",
]
VOCAB = {word: index + 2 for index, word in enumerate(WORDS)}
VOCAB_SIZE = len(WORDS) + 2


def tokenise(mission: str) -> np.ndarray:
    words = mission.lower().replace(",", " , ").split()[:MISSION_LEN]
    tokens = np.zeros(MISSION_LEN, dtype=np.uint8)
    tokens[: len(words)] = [VOCAB.get(word, UNK) for word in words]
    return tokens


def encode_observation(observation: dict[str, Any]) -> np.ndarray:
    """Layout: [image (147) | direction (1) | mission tokens (48)]."""
    encoded = np.empty(OBS_SIZE, dtype=np.uint8)
    encoded[:IMAGE_SIZE] = observation["image"].reshape(-1)
    encoded[IMAGE_SIZE] = observation["direction"]
    encoded[IMAGE_SIZE + 1 :] = tokenise(observation["mission"])
    return encoded
