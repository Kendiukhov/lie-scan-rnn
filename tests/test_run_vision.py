"""Regression tests for the vision experiment orchestration layer."""

import pandas as pd

from lie_scan.vision_experiment import tag_evaluation_records


def test_tag_evaluation_records_separates_encoder_and_sampling_seeds() -> None:
    records = pd.DataFrame({"seed": [11_000_039, 11_000_039], "method": ["lie_scan", "bch2"]})

    tagged = tag_evaluation_records(
        records,
        encoder_seed=11,
        evaluation_condition="joint_ood",
        sample_seed=11_000_039,
    )

    assert tagged["seed"].tolist() == [11, 11]
    assert tagged["sample_seed"].tolist() == [11_000_039, 11_000_039]
    assert tagged["evaluation_condition"].tolist() == ["joint_ood", "joint_ood"]
    assert records.columns.tolist() == ["seed", "method"]
