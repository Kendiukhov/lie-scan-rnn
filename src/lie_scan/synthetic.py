"""Leakage-audited synthetic ``SE(2)`` programs.

Programs are written in temporal order.  If their links are ``a_1, ..., a_T``, the inclusive
target at time ``t`` is ``a_t ... a_1``.  Targets in this module are deliberately evaluated with
float64 homogeneous matrices rather than the composition routines used by the models.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from functools import cache
from itertools import permutations
from typing import Literal

import torch


class Primitive(IntEnum):
    """The six inverse-paired primitive motions."""

    R_POS = 0
    R_NEG = 1
    TX_POS = 2
    TX_NEG = 3
    TY_POS = 4
    TY_NEG = 5


PRIMITIVE_LABELS: tuple[str, ...] = ("R+", "R-", "Tx+", "Tx-", "Ty+", "Ty-")
PRIMITIVES: tuple[Primitive, ...] = tuple(Primitive)
DEFAULT_SEEDS: tuple[int, ...] = (11, 23, 47)
Word = tuple[Primitive, ...]

_INVERSE: dict[Primitive, Primitive] = {
    Primitive.R_POS: Primitive.R_NEG,
    Primitive.R_NEG: Primitive.R_POS,
    Primitive.TX_POS: Primitive.TX_NEG,
    Primitive.TX_NEG: Primitive.TX_POS,
    Primitive.TY_POS: Primitive.TY_NEG,
    Primitive.TY_NEG: Primitive.TY_POS,
}


@dataclass(frozen=True)
class VelocityRegime:
    """Finite sets from which each word's rotation and translation magnitudes are sampled."""

    rotation_degrees: tuple[float, ...]
    translation_magnitudes: tuple[float, ...]


VELOCITY_REGIMES: dict[str, VelocityRegime] = {
    "train": VelocityRegime((5.0, 10.0, 15.0), (0.5, 1.0, 1.5)),
    "interpolation": VelocityRegime((7.5, 12.5), (0.75, 1.25)),
    "extrapolation": VelocityRegime((20.0, 25.0), (2.0, 2.5)),
}


@dataclass(frozen=True)
class SyntheticBatch:
    """A reproducible batch of programs and their inclusive pose targets.

    ``rotation_degrees`` and ``translation_magnitudes`` have one entry per sampled word (or
    control loop).  ``twists`` use coordinates ``(omega, vx, vy)`` and make the zero-additive-sum
    construction directly auditable.  ``links`` and ``targets`` both have pose coordinates
    ``(cos(theta), sin(theta), tx, ty)`` and dtype ``float64``.
    """

    token_ids: torch.Tensor
    twists: torch.Tensor
    links: torch.Tensor
    targets: torch.Tensor
    rotation_degrees: torch.Tensor
    translation_magnitudes: torch.Tensor


def permutation_parity(word: Sequence[int | Primitive]) -> Literal[0, 1]:
    """Return zero for an even primitive permutation and one for an odd permutation."""

    values = tuple(int(token) for token in word)
    expected = tuple(range(len(PRIMITIVES)))
    if len(values) != len(expected) or tuple(sorted(values)) != expected:
        raise ValueError("word must contain each of the six primitives exactly once")
    inversions = sum(
        values[left] > values[right]
        for left in range(len(values))
        for right in range(left + 1, len(values))
    )
    return inversions % 2  # type: ignore[return-value]


@cache
def enumerate_words() -> tuple[Word, ...]:
    """Enumerate all ``6! = 720`` inverse-paired primitive words."""

    return tuple(tuple(Primitive(token) for token in word) for word in permutations(PRIMITIVES))


@cache
def split_words_by_parity() -> tuple[tuple[Word, ...], tuple[Word, ...]]:
    """Return the even and odd permutation templates, in deterministic lexicographic order."""

    even: list[Word] = []
    odd: list[Word] = []
    for word in enumerate_words():
        (odd if permutation_parity(word) else even).append(word)
    return tuple(even), tuple(odd)


def token_position_counts(words: Iterable[Sequence[int | Primitive]]) -> Counter[tuple[int, int]]:
    """Count every ``(position, primitive)`` occurrence in a collection of equal-length words."""

    normalized = _normalize_words(words)
    return Counter((position, token) for word in normalized for position, token in enumerate(word))


def contiguous_ngram_counts(
    words: Iterable[Sequence[int | Primitive]], n: int
) -> Counter[tuple[int, ...]]:
    """Count contiguous, position-agnostic token ``n``-grams."""

    normalized = _normalize_words(words)
    word_length = len(normalized[0]) if normalized else 0
    if n < 1 or n > word_length:
        raise ValueError(f"n must be between 1 and the word length ({word_length}), got {n}")
    return Counter(
        tuple(word[start : start + n])
        for word in normalized
        for start in range(word_length - n + 1)
    )


def audit_matched_token_positions(
    first: Iterable[Sequence[int | Primitive]],
    second: Iterable[Sequence[int | Primitive]],
) -> bool:
    """Report whether two template sets have exactly matched token-position counts."""

    return token_position_counts(first) == token_position_counts(second)


def audit_matched_contiguous_ngrams(
    first: Iterable[Sequence[int | Primitive]],
    second: Iterable[Sequence[int | Primitive]],
    *,
    max_n: int = 4,
) -> dict[int, bool]:
    """Report exact contiguous ``n``-gram balance for every order from one through ``max_n``."""

    if max_n < 1:
        raise ValueError(f"max_n must be positive, got {max_n}")
    first_words = _normalize_words(first)
    second_words = _normalize_words(second)
    return {
        n: contiguous_ngram_counts(first_words, n) == contiguous_ngram_counts(second_words, n)
        for n in range(1, max_n + 1)
    }


def audit_parity_split(*, max_n: int = 4) -> dict[str, bool]:
    """Run the leakage audit used for the fixed even/odd ordering split."""

    even, odd = split_words_by_parity()
    ngram_matches = audit_matched_contiguous_ngrams(even, odd, max_n=max_n)
    return {
        "token_position": audit_matched_token_positions(even, odd),
        **{f"contiguous_{n}_gram": matched for n, matched in ngram_matches.items()},
    }


def commutator_words() -> tuple[Word, ...]:
    """Return rotation/translation loops ``R, T, R^-1, T^-1`` in temporal order."""

    return tuple(
        (rotation, translation, _INVERSE[rotation], _INVERSE[translation])
        for rotation in (Primitive.R_POS, Primitive.R_NEG)
        for translation in (
            Primitive.TX_POS,
            Primitive.TX_NEG,
            Primitive.TY_POS,
            Primitive.TY_NEG,
        )
    )


def commuting_control_words(
    subgroup: Literal["rotation", "translation"],
) -> tuple[Word, ...]:
    """Return inverse-paired four-step loops drawn from a commuting subgroup."""

    if subgroup == "rotation":
        generators = (Primitive.R_POS, Primitive.R_NEG)
    elif subgroup == "translation":
        generators = (
            Primitive.TX_POS,
            Primitive.TX_NEG,
            Primitive.TY_POS,
            Primitive.TY_NEG,
        )
    else:
        raise ValueError(f"unknown commuting subgroup: {subgroup!r}")
    return tuple(
        (first, second, _INVERSE[first], _INVERSE[second])
        for first in generators
        for second in generators
    )


def sample_repeated_word_batch(
    batch_size: int,
    num_words: int,
    *,
    parity: Literal["even", "odd"],
    velocity_regime: str | VelocityRegime = "train",
    seed: int,
) -> SyntheticBatch:
    """Sample programs made by concatenating independently selected six-token words.

    Rotation and translation magnitudes are sampled independently for every word, covering the
    Cartesian (joint-velocity) regime rather than tying the two magnitude indices together.
    """

    even, odd = split_words_by_parity()
    if parity == "even":
        templates = even
    elif parity == "odd":
        templates = odd
    else:
        raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}")
    return _sample_template_batch(
        templates,
        batch_size=batch_size,
        num_blocks=num_words,
        velocity_regime=_resolve_velocity_regime(velocity_regime),
        seed=seed,
    )


def sample_control_batch(
    batch_size: int,
    num_loops: int,
    *,
    control: Literal["commutator", "rotation", "translation"],
    velocity_regime: str | VelocityRegime = "train",
    seed: int,
) -> SyntheticBatch:
    """Sample commutator loops or matched rotation-only/translation-only commuting controls."""

    if control == "commutator":
        templates = commutator_words()
    elif control in ("rotation", "translation"):
        templates = commuting_control_words(control)
    else:
        raise ValueError(f"unknown control: {control!r}")
    return _sample_template_batch(
        templates,
        batch_size=batch_size,
        num_blocks=num_loops,
        velocity_regime=_resolve_velocity_regime(velocity_regime),
        seed=seed,
    )


def adjacent_rotation_translation_swap(
    batch: SyntheticBatch,
    *,
    seed: int,
) -> tuple[SyntheticBatch, torch.Tensor]:
    """Swap one adjacent rotation/translation pair inside every program block.

    The partner program preserves every local transition and magnitude; only temporal order
    changes.  For six-token permutation words, one adjacent transposition flips word parity.
    Returned positions have shape ``(batch, blocks)`` and identify the first index of each swap in
    the full sequence.  Targets are recomputed independently from the reordered links.
    """

    if batch.links.ndim != 3 or batch.token_ids.shape != batch.links.shape[:2]:
        raise ValueError("batch must contain token ids and links with shapes (batch, time[, 4])")
    if batch.rotation_degrees.ndim != 2:
        raise ValueError("rotation_degrees must have shape (batch, blocks)")
    batch_size, sequence_length = batch.token_ids.shape
    block_count = batch.rotation_degrees.shape[1]
    if block_count < 1 or sequence_length % block_count:
        raise ValueError("sequence length must be divisible by the number of blocks")
    block_length = sequence_length // block_count
    if block_length < 2:
        raise ValueError("blocks must contain at least two transitions")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    partner_tokens = batch.token_ids.clone()
    partner_twists = batch.twists.clone()
    partner_links = batch.links.clone()
    swap_positions = torch.empty((batch_size, block_count), dtype=torch.int64)
    for sequence_index in range(batch_size):
        for block_index in range(block_count):
            start = block_index * block_length
            tokens = batch.token_ids[sequence_index, start : start + block_length]
            is_rotation = tokens < int(Primitive.TX_POS)
            candidates = torch.nonzero(
                is_rotation[:-1] != is_rotation[1:],
                as_tuple=False,
            ).squeeze(-1)
            if candidates.numel() == 0:
                raise ValueError("every block must contain an adjacent rotation/translation pair")
            candidate_index = int(torch.randint(candidates.numel(), (), generator=generator).item())
            position = start + int(candidates[candidate_index].item())
            swap_positions[sequence_index, block_index] = position
            for values in (partner_tokens, partner_twists, partner_links):
                first = values[sequence_index, position].clone()
                values[sequence_index, position] = values[sequence_index, position + 1]
                values[sequence_index, position + 1] = first

    partner = SyntheticBatch(
        token_ids=partner_tokens,
        twists=partner_twists,
        links=partner_links,
        targets=homogeneous_matrix_prefix_targets(partner_links),
        rotation_degrees=batch.rotation_degrees.clone(),
        translation_magnitudes=batch.translation_magnitudes.clone(),
    )
    return partner, swap_positions


def homogeneous_matrix_prefix_targets(links: torch.Tensor) -> torch.Tensor:
    """Compute inclusive left/world prefixes with independent float64 ``3 x 3`` matrices.

    This implementation intentionally does not call :func:`lie_scan.groups.compose` or any scan
    implementation, so it can serve as an independent oracle for both.
    """

    if links.ndim < 2 or links.shape[-1] != 4:
        raise ValueError(f"links must have shape (..., time, 4), got {tuple(links.shape)}")
    links64 = links.to(dtype=torch.float64)
    cosine, sine, tx, ty = links64.unbind(dim=-1)
    zero = torch.zeros_like(cosine)
    one = torch.ones_like(cosine)
    matrices = torch.stack(
        (
            torch.stack((cosine, -sine, tx), dim=-1),
            torch.stack((sine, cosine, ty), dim=-1),
            torch.stack((zero, zero, one), dim=-1),
        ),
        dim=-2,
    )

    running = torch.eye(3, dtype=torch.float64, device=links.device).expand(*links.shape[:-2], 3, 3)
    prefixes: list[torch.Tensor] = []
    for step in range(links.shape[-2]):
        # The new world-frame link acts after the previous prefix and therefore multiplies left.
        running = matrices[..., step, :, :] @ running
        prefixes.append(
            torch.stack(
                (running[..., 0, 0], running[..., 1, 0], running[..., 0, 2], running[..., 1, 2]),
                dim=-1,
            )
        )
    if not prefixes:
        return links64.clone()
    return torch.stack(prefixes, dim=-2)


def _sample_template_batch(
    templates: Sequence[Word],
    *,
    batch_size: int,
    num_blocks: int,
    velocity_regime: VelocityRegime,
    seed: int,
) -> SyntheticBatch:
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_blocks < 1:
        raise ValueError(f"number of words/loops must be positive, got {num_blocks}")
    if not templates:
        raise ValueError("templates must not be empty")
    block_length = len(templates[0])
    if block_length == 0 or any(len(template) != block_length for template in templates):
        raise ValueError("templates must be nonempty and have a common length")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    template_tensor = torch.tensor(templates, dtype=torch.int64)
    template_indices = torch.randint(len(templates), (batch_size, num_blocks), generator=generator)
    token_ids = template_tensor[template_indices].reshape(batch_size, num_blocks * block_length)

    rotation_choices = torch.tensor(velocity_regime.rotation_degrees, dtype=torch.float64)
    translation_choices = torch.tensor(velocity_regime.translation_magnitudes, dtype=torch.float64)
    rotation_indices = torch.randint(
        len(rotation_choices), (batch_size, num_blocks), generator=generator
    )
    translation_indices = torch.randint(
        len(translation_choices), (batch_size, num_blocks), generator=generator
    )
    rotation_degrees = rotation_choices[rotation_indices]
    translation_magnitudes = translation_choices[translation_indices]

    repeated_angles = torch.deg2rad(rotation_degrees).repeat_interleave(block_length, dim=-1)
    repeated_translations = translation_magnitudes.repeat_interleave(block_length, dim=-1)
    zero = torch.zeros_like(repeated_angles)
    omega = torch.where(
        token_ids == Primitive.R_POS,
        repeated_angles,
        torch.where(token_ids == Primitive.R_NEG, -repeated_angles, zero),
    )
    vx = torch.where(
        token_ids == Primitive.TX_POS,
        repeated_translations,
        torch.where(token_ids == Primitive.TX_NEG, -repeated_translations, zero),
    )
    vy = torch.where(
        token_ids == Primitive.TY_POS,
        repeated_translations,
        torch.where(token_ids == Primitive.TY_NEG, -repeated_translations, zero),
    )
    twists = torch.stack((omega, vx, vy), dim=-1)
    links = torch.stack((torch.cos(omega), torch.sin(omega), vx, vy), dim=-1)
    targets = homogeneous_matrix_prefix_targets(links)
    return SyntheticBatch(
        token_ids=token_ids,
        twists=twists,
        links=links,
        targets=targets,
        rotation_degrees=rotation_degrees,
        translation_magnitudes=translation_magnitudes,
    )


def _resolve_velocity_regime(regime: str | VelocityRegime) -> VelocityRegime:
    if isinstance(regime, str):
        try:
            regime = VELOCITY_REGIMES[regime]
        except KeyError as error:
            choices = ", ".join(sorted(VELOCITY_REGIMES))
            raise ValueError(
                f"unknown velocity regime {regime!r}; choose from {choices}"
            ) from error
    if not regime.rotation_degrees or not regime.translation_magnitudes:
        raise ValueError(
            "velocity regimes must contain at least one rotation and translation value"
        )
    values = (*regime.rotation_degrees, *regime.translation_magnitudes)
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("velocity magnitudes must be finite and strictly positive")
    return regime


def _normalize_words(
    words: Iterable[Sequence[int | Primitive]],
) -> tuple[tuple[int, ...], ...]:
    normalized = tuple(tuple(int(token) for token in word) for word in words)
    if normalized and any(len(word) != len(normalized[0]) for word in normalized):
        raise ValueError("all words must have equal length")
    if any(token < 0 or token >= len(PRIMITIVES) for word in normalized for token in word):
        raise ValueError("word contains an unknown primitive token")
    return normalized
