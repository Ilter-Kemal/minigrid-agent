"""Actor-critic: symbolic view encoder, mission-conditioned (FiLM), LSTM memory."""

from __future__ import annotations

import torch
from torch import nn

from minigrid_agent.observation import IMAGE_SIZE, VIEW, VOCAB_SIZE

HIDDEN = 256
RecurrentState = tuple[torch.Tensor, torch.Tensor]


class FiLM(nn.Module):
    """Mission-dependent per-channel scale and shift: lets the instruction
    decide which objects/colours the visual features attend to (BabyAI)."""

    def __init__(self, mission_dim: int, channels: int) -> None:
        super().__init__()
        self.scale_shift = nn.Linear(mission_dim, 2 * channels)

    def forward(self, features: torch.Tensor, mission: torch.Tensor) -> torch.Tensor:
        scale, shift = self.scale_shift(mission).chunk(2, dim=-1)
        return features * (1 + scale[..., None, None]) + shift[..., None, None]


class ActorCritic(nn.Module):
    def __init__(self, num_actions: int) -> None:
        super().__init__()
        self.num_actions = num_actions
        # The view is categorical (object id, colour id, state id), not pixels:
        # embed each channel instead of treating ids as intensities.
        self.object_embed = nn.Embedding(16, 16)
        self.colour_embed = nn.Embedding(8, 8)
        self.state_embed = nn.Embedding(4, 8)
        self.word_embed = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)
        self.mission_gru = nn.GRU(32, 64, batch_first=True)
        # Kept small: on CPU the convolutions dominate the cost of a PPO update.
        self.conv1 = nn.Conv2d(32, 32, 3, padding=1)
        self.film1 = FiLM(64, 32)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2)
        self.film2 = FiLM(64, 64)
        self.project = nn.Linear(64 * 3 * 3 + 4 + 64, HIDDEN)
        self.memory = nn.LSTMCell(HIDDEN, HIDDEN)
        self.actor = nn.Linear(HIDDEN, num_actions)
        self.critic = nn.Linear(HIDDEN, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.orthogonal_(self.critic.weight, 1.0)

    def initial_state(self, batch: int) -> RecurrentState:
        zeros = torch.zeros(batch, HIDDEN)
        return zeros, zeros.clone()

    def _encode_mission(self, tokens: torch.Tensor) -> torch.Tensor:
        lengths = (tokens != 0).sum(dim=1).clamp(min=1)
        tokens = tokens[:, : int(lengths.max())]
        outputs, _ = self.mission_gru(self.word_embed(tokens))
        last = (lengths - 1)[:, None, None].expand(-1, 1, outputs.shape[-1])
        return outputs.gather(1, last).squeeze(1)

    def _encode(self, observations: torch.Tensor) -> torch.Tensor:
        observations = observations.long()
        image = observations[:, :IMAGE_SIZE].view(-1, VIEW, VIEW, 3)
        direction = nn.functional.one_hot(observations[:, IMAGE_SIZE] % 4, 4).float()
        mission = self._encode_mission(observations[:, IMAGE_SIZE + 1 :])
        cells = torch.cat(
            [
                self.object_embed(image[..., 0]),
                self.colour_embed(image[..., 1]),
                self.state_embed(image[..., 2]),
            ],
            dim=-1,
        ).permute(0, 3, 1, 2)
        features = torch.relu(self.film1(self.conv1(cells), mission))
        features = torch.relu(self.film2(self.conv2(features), mission)).flatten(1)
        return torch.relu(self.project(torch.cat([features, direction, mission], dim=1)))

    def forward(
        self, observations: torch.Tensor, state: RecurrentState
    ) -> tuple[torch.distributions.Categorical, torch.Tensor, RecurrentState]:
        hidden, cell = self.memory(self._encode(observations), state)
        policy = torch.distributions.Categorical(logits=self.actor(hidden))
        return policy, self.critic(hidden).squeeze(-1), (hidden, cell)
