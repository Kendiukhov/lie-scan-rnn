"""Derived landmark-scale sensitivity metrics for planar pose errors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def landmark_radius_errors(
    records: pd.DataFrame,
    *,
    radii: Sequence[float] = (0.25, 0.5, 1.0),
    rotation_column: str = "final_rotation_error_rad",
    translation_column: str = "final_translation_error",
) -> pd.DataFrame:
    r"""Return one derived final-landmark error per input row and requested radius.

    For any zero-mean set of points on a circle of radius :math:`r`, the pose-induced root mean
    squared displacement is
    :math:`\sqrt{e_u^2 + 4r^2\sin^2(e_R/2)}`.  The function preserves every input column and adds
    ``landmark_radius`` and ``final_landmark_rmse_at_radius`` in long form.
    """

    missing = {rotation_column, translation_column} - set(records)
    if missing:
        raise ValueError(f"records are missing component error columns: {sorted(missing)}")
    normalized_radii = tuple(float(radius) for radius in radii)
    if not normalized_radii:
        raise ValueError("radii must not be empty")
    if any(not np.isfinite(radius) or radius < 0.0 for radius in normalized_radii):
        raise ValueError("radii must be finite and nonnegative")
    if len(set(normalized_radii)) != len(normalized_radii):
        raise ValueError("radii must not contain duplicates")

    rotation = pd.to_numeric(records[rotation_column], errors="coerce").to_numpy(dtype=np.float64)
    translation = pd.to_numeric(records[translation_column], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("component errors must be finite")
    if (rotation < 0.0).any() or (translation < 0.0).any():
        raise ValueError("component errors must be nonnegative")

    outputs: list[pd.DataFrame] = []
    for radius in normalized_radii:
        derived = records.copy()
        derived["landmark_radius"] = radius
        derived["final_landmark_rmse_at_radius"] = np.hypot(
            translation,
            2.0 * radius * np.sin(rotation / 2.0),
        )
        outputs.append(derived)
    return pd.concat(outputs, ignore_index=True)
