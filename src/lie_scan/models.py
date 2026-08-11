"""Learned baselines and link encoders used in the controlled experiments."""

from __future__ import annotations

import torch
from torch import nn

from lie_scan.groups import normalize_rotation, se2_log


class GRUPoseIntegrator(nn.Module):
    """Generic recurrent baseline that maps local links to every cumulative pose.

    The model receives the same valid local group elements as Lie-Scan but is not given the group
    law.  Its larger capacity makes it a deliberately strong comparison rather than a
    parameter-matched one; Lie-Scan's pose aggregator has no trainable parameters.
    """

    def __init__(self, hidden_size: int = 64, num_layers: int = 1) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.recurrence = nn.GRU(
            input_size=3,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.pose_head = nn.Linear(hidden_size, 4)
        nn.init.normal_(self.pose_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.pose_head.bias)
        with torch.no_grad():
            self.pose_head.bias[0] = 1.0

    def forward(self, links: torch.Tensor) -> torch.Tensor:
        """Predict inclusive cumulative poses for links shaped ``(batch, time, 4)``."""

        if links.ndim != 3 or links.shape[-1] != 4:
            raise ValueError(f"links must have shape (batch, time, 4), got {links.shape}")
        hidden, _ = self.recurrence(se2_log(links))
        return normalize_rotation(self.pose_head(hidden))


class LearnedPoseComposer(nn.Module):
    """Sequential MLP baseline that learns the binary state-transition operation.

    The current predicted pose and next link are concatenated at every step.  This baseline can in
    principle learn noncommutative composition, but associativity and closure are not enforced.
    """

    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 4),
        )
        final_layer = self.network[-1]
        assert isinstance(final_layer, nn.Linear)
        nn.init.normal_(final_layer.weight, mean=0.0, std=0.01)
        nn.init.zeros_(final_layer.bias)
        with torch.no_grad():
            final_layer.bias[0] = 1.0

    def forward(self, links: torch.Tensor) -> torch.Tensor:
        """Predict inclusive cumulative poses for links shaped ``(batch, time, 4)``."""

        if links.ndim != 3 or links.shape[-1] != 4:
            raise ValueError(f"links must have shape (batch, time, 4), got {links.shape}")
        batch, length, _ = links.shape
        pose = links.new_zeros((batch, 4))
        pose[:, 0] = 1.0
        prefixes: list[torch.Tensor] = []
        for step in range(length):
            proposal = self.network(torch.cat((pose, links[:, step]), dim=-1))
            pose = normalize_rotation(proposal)
            prefixes.append(pose)
        if not prefixes:
            return links.clone()
        return torch.stack(prefixes, dim=1)


class IndependentFlowGRU(nn.Module):
    """Learn rotation and translation recurrences in separate, noninteracting channels.

    This controlled ablation is not the published FERNN: it isolates the consequence of learning
    angular and translational flows independently while matching inputs, supervision, and output
    representation to the other pose aggregators.
    """

    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.rotation_recurrence = nn.GRU(1, hidden_size, batch_first=True)
        self.translation_recurrence = nn.GRU(2, hidden_size, batch_first=True)
        self.rotation_head = nn.Linear(hidden_size, 1)
        self.translation_head = nn.Linear(hidden_size, 2)

    def forward(self, links: torch.Tensor) -> torch.Tensor:
        """Predict pose prefixes without sharing state between generator families."""

        if links.ndim != 3 or links.shape[-1] != 4:
            raise ValueError(f"links must have shape (batch, time, 4), got {links.shape}")
        twists = se2_log(links)
        rotation_hidden, _ = self.rotation_recurrence(twists[..., :1])
        translation_hidden, _ = self.translation_recurrence(twists[..., 1:3])
        angle = self.rotation_head(rotation_hidden).squeeze(-1)
        translation = self.translation_head(translation_hidden)
        return torch.stack(
            (torch.cos(angle), torch.sin(angle), translation[..., 0], translation[..., 1]),
            dim=-1,
        )


def pose_regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    translation_scale: float = 1.0,
) -> torch.Tensor:
    """Combine a circular rotation loss with scale-normalized translation MSE."""

    if prediction.shape != target.shape or prediction.shape[-1] != 4:
        raise ValueError(
            f"prediction and target must have matching (..., 4) shapes, got "
            f"{prediction.shape} and {target.shape}"
        )
    if translation_scale <= 0:
        raise ValueError("translation_scale must be positive")
    rotation_similarity = (prediction[..., :2] * target[..., :2]).sum(dim=-1)
    rotation_loss = 1.0 - rotation_similarity
    translation_loss = (
        ((prediction[..., 2:4] - target[..., 2:4]) / translation_scale).square().sum(dim=-1)
    )
    return (rotation_loss + translation_loss).mean()


def trainable_parameter_count(model: nn.Module) -> int:
    """Return the number of parameters updated by optimization."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
