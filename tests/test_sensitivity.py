"""Tests for declared landmark-radius sensitivity calculations."""

import math

import pandas as pd
import pytest

from lie_scan.sensitivity import landmark_radius_errors


def test_landmark_radius_errors_match_closed_form_and_translation_limit() -> None:
    records = pd.DataFrame(
        {
            "method": ["example"],
            "final_rotation_error_rad": [math.pi / 3.0],
            "final_translation_error": [0.4],
        }
    )

    derived = landmark_radius_errors(records, radii=(0.0, 0.5, 1.0))

    assert derived["method"].tolist() == ["example"] * 3
    assert derived["final_landmark_rmse_at_radius"].tolist() == pytest.approx(
        [
            0.4,
            math.hypot(0.4, 0.5),
            math.hypot(0.4, 1.0),
        ]
    )


@pytest.mark.parametrize("radii", [(), (-0.1,), (0.5, 0.5)])
def test_landmark_radius_errors_reject_invalid_radii(radii: tuple[float, ...]) -> None:
    records = pd.DataFrame(
        {
            "final_rotation_error_rad": [0.1],
            "final_translation_error": [0.2],
        }
    )

    with pytest.raises(ValueError):
        landmark_radius_errors(records, radii=radii)
