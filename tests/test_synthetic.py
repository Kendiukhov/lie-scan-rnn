from __future__ import annotations

import torch

from lie_scan.scan import serial_prefix
from lie_scan.synthetic import (
    PRIMITIVES,
    Primitive,
    adjacent_rotation_translation_swap,
    audit_matched_contiguous_ngrams,
    audit_matched_token_positions,
    audit_parity_split,
    commutator_words,
    commuting_control_words,
    enumerate_words,
    permutation_parity,
    sample_control_batch,
    sample_repeated_word_batch,
    split_words_by_parity,
)


def test_all_permutations_split_evenly_by_exact_parity() -> None:
    words = enumerate_words()
    even, odd = split_words_by_parity()

    assert len(words) == 720
    assert len(set(words)) == 720
    assert len(even) == len(odd) == 360
    assert all(permutation_parity(word) == 0 for word in even)
    assert all(permutation_parity(word) == 1 for word in odd)
    assert all(set(word) == set(PRIMITIVES) for word in words)


def test_parity_split_matches_positions_and_contiguous_ngrams_through_four() -> None:
    even, odd = split_words_by_parity()

    assert audit_matched_token_positions(even, odd)
    assert all(audit_matched_contiguous_ngrams(even, odd, max_n=4).values())
    assert all(audit_parity_split(max_n=4).values())


def test_each_sampled_word_has_zero_additive_twist_sum() -> None:
    batch = sample_repeated_word_batch(
        batch_size=19,
        num_words=7,
        parity="odd",
        velocity_regime="extrapolation",
        seed=23,
    )

    per_word = batch.twists.reshape(19, 7, 6, 3).sum(dim=-2)
    torch.testing.assert_close(per_word, torch.zeros_like(per_word), atol=0.0, rtol=0.0)
    assert batch.links.dtype == torch.float64
    assert batch.targets.dtype == torch.float64


def test_matrix_oracle_targets_match_serial_group_product() -> None:
    batch = sample_repeated_word_batch(
        batch_size=13,
        num_words=4,
        parity="odd",
        velocity_regime="interpolation",
        seed=47,
    )

    torch.testing.assert_close(
        batch.targets,
        serial_prefix(batch.links),
        atol=2e-14,
        rtol=2e-14,
    )


def test_sampling_is_deterministic_and_seed_local() -> None:
    kwargs = {
        "batch_size": 8,
        "num_words": 3,
        "parity": "even",
        "velocity_regime": "train",
        "seed": 11,
    }
    first = sample_repeated_word_batch(**kwargs)
    second = sample_repeated_word_batch(**kwargs)
    different = sample_repeated_word_batch(**{**kwargs, "seed": 12})

    for field in (
        "token_ids",
        "twists",
        "links",
        "targets",
        "rotation_degrees",
        "translation_magnitudes",
    ):
        assert torch.equal(getattr(first, field), getattr(second, field))
    assert not torch.equal(first.token_ids, different.token_ids)


def test_control_catalogues_are_inverse_paired_and_commuting_controls_close() -> None:
    assert len(commutator_words()) == 8
    assert all(len(word) == 4 for word in commutator_words())
    assert len(commuting_control_words("rotation")) == 4
    assert len(commuting_control_words("translation")) == 16

    for control in ("rotation", "translation"):
        batch = sample_control_batch(
            batch_size=9,
            num_loops=3,
            control=control,
            velocity_regime="train",
            seed=11,
        )
        final_per_loop = batch.targets[:, 3::4]
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        torch.testing.assert_close(
            final_per_loop[:, 0], identity.expand(9, 4), atol=2e-14, rtol=2e-14
        )

    commutator = sample_control_batch(
        batch_size=9,
        num_loops=1,
        control="commutator",
        velocity_regime="train",
        seed=11,
    )
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).expand(9, 4)
    assert not torch.allclose(commutator.targets[:, -1], identity, atol=1e-12, rtol=0.0)


def test_joint_velocity_sampling_uses_independent_magnitude_indices() -> None:
    batch = sample_repeated_word_batch(
        batch_size=64,
        num_words=8,
        parity="even",
        velocity_regime="train",
        seed=11,
    )

    observed_pairs = set(
        zip(
            batch.rotation_degrees.flatten().tolist(),
            batch.translation_magnitudes.flatten().tolist(),
            strict=True,
        )
    )
    assert len(observed_pairs) == 9
    assert any(rotation != 10.0 * translation for rotation, translation in observed_pairs)


def test_named_tokens_have_the_declared_order() -> None:
    assert tuple(Primitive) == (
        Primitive.R_POS,
        Primitive.R_NEG,
        Primitive.TX_POS,
        Primitive.TX_NEG,
        Primitive.TY_POS,
        Primitive.TY_NEG,
    )


def test_adjacent_swap_partner_changes_only_order_and_flips_each_word_parity() -> None:
    original = sample_repeated_word_batch(
        batch_size=17,
        num_words=3,
        parity="even",
        velocity_regime="extrapolation",
        seed=101,
    )
    partner, positions = adjacent_rotation_translation_swap(original, seed=202)

    assert positions.shape == (17, 3)
    assert torch.equal(partner.rotation_degrees, original.rotation_degrees)
    assert torch.equal(partner.translation_magnitudes, original.translation_magnitudes)
    for sequence_index in range(17):
        for block_index in range(3):
            start = block_index * 6
            original_word = original.token_ids[sequence_index, start : start + 6]
            partner_word = partner.token_ids[sequence_index, start : start + 6]
            assert permutation_parity(original_word.tolist()) == 0
            assert permutation_parity(partner_word.tolist()) == 1
            assert torch.equal(original_word.sort().values, partner_word.sort().values)
            changed = torch.nonzero(original_word != partner_word).squeeze(-1)
            assert changed.numel() == 2
            assert int(changed[1] - changed[0]) == 1
            assert int(positions[sequence_index, block_index]) == start + int(changed[0])

    torch.testing.assert_close(
        partner.targets,
        serial_prefix(partner.links),
        atol=2e-14,
        rtol=2e-14,
    )
