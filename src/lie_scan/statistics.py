"""Deterministic percentile-bootstrap intervals for paired research comparisons.

The routines report estimates and confidence intervals only.  They intentionally do not turn a
bootstrap interval into a null-hypothesis p-value: the pre-registered analysis emphasizes paired
effect sizes in raw units, and a percentile interval is not itself a calibrated permutation test.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

Statistic = Callable[[np.ndarray], float]
ClusterInput = (
    np.ndarray
    | torch.Tensor
    | Sequence[Sequence[float] | np.ndarray | torch.Tensor]
    | Mapping[Hashable, Sequence[float] | np.ndarray | torch.Tensor]
)


@dataclass(frozen=True)
class BootstrapCI:
    """A percentile-bootstrap point estimate and confidence interval."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    n_resamples: int

    def to_dict(self) -> dict[str, float | int]:
        """Return a flat representation suitable for a results table or JSON record."""

        return asdict(self)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    statistic: Statistic = np.mean,
    n_resamples: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Return a deterministic percentile interval for one sequence-level sample."""

    observations = _as_finite_vector(values, name="values")
    rng = _validated_rng(seed, n_resamples, confidence_level)
    estimate = _scalar_statistic(statistic, observations)
    replicates = np.empty(n_resamples, dtype=np.float64)
    for replicate_index in range(n_resamples):
        indices = rng.integers(0, observations.size, size=observations.size)
        replicates[replicate_index] = _scalar_statistic(statistic, observations[indices])
    return _make_interval(estimate, replicates, confidence_level, n_resamples)


def paired_bootstrap_ci(
    first: Sequence[float] | np.ndarray | torch.Tensor,
    second: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    statistic: Statistic = np.mean,
    n_resamples: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Return a paired interval for ``statistic(first) - statistic(second)``.

    A single index sample is applied to both arrays on every replicate, preserving the sequence
    pairing.  For error metrics, a negative estimate means that ``first`` has lower error.
    """

    first_values = _as_finite_vector(first, name="first")
    second_values = _as_finite_vector(second, name="second")
    if first_values.shape != second_values.shape:
        raise ValueError(
            "paired samples must have identical shapes, "
            f"got {first_values.shape} and {second_values.shape}"
        )
    rng = _validated_rng(seed, n_resamples, confidence_level)
    estimate = _paired_effect(statistic, first_values, second_values)
    replicates = np.empty(n_resamples, dtype=np.float64)
    for replicate_index in range(n_resamples):
        indices = rng.integers(0, first_values.size, size=first_values.size)
        replicates[replicate_index] = _paired_effect(
            statistic,
            first_values[indices],
            second_values[indices],
        )
    return _make_interval(estimate, replicates, confidence_level, n_resamples)


def hierarchical_bootstrap_ci(
    first: ClusterInput,
    second: ClusterInput | None = None,
    *,
    statistic: Statistic = np.mean,
    n_resamples: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Bootstrap equally weighted clusters, then paired observations within clusters.

    Rows/clusters represent independent encoder seeds and observations within a cluster represent
    sequences.  ``first`` may be a rectangular ``(n_seeds, n_sequences)`` array, a sequence of
    one-dimensional arrays (allowing unequal cluster sizes), or a mapping from seed identifiers to
    arrays.  When ``second`` is supplied, cluster labels and sequence positions must align and the
    returned estimand is the across-seed mean of paired within-seed effects.  With no ``second``,
    it is the across-seed mean of the supplied statistic.
    """

    first_labels, first_clusters = _as_clusters(first, name="first")
    second_clusters: list[np.ndarray] | None = None
    if second is not None:
        second_labels, second_clusters = _as_clusters(second, name="second")
        if first_labels != second_labels:
            raise ValueError("paired hierarchical samples must have identical cluster labels/order")
        for label, first_cluster, second_cluster in zip(
            first_labels,
            first_clusters,
            second_clusters,
            strict=True,
        ):
            if first_cluster.shape != second_cluster.shape:
                raise ValueError(
                    f"paired observations in cluster {label!r} must have identical shapes, "
                    f"got {first_cluster.shape} and {second_cluster.shape}"
                )

    rng = _validated_rng(seed, n_resamples, confidence_level)
    estimate = _mean_cluster_effect(statistic, first_clusters, second_clusters)
    cluster_count = len(first_clusters)
    replicates = np.empty(n_resamples, dtype=np.float64)
    for replicate_index in range(n_resamples):
        sampled_cluster_indices = rng.integers(0, cluster_count, size=cluster_count)
        sampled_effects = np.empty(cluster_count, dtype=np.float64)
        for output_index, cluster_index in enumerate(sampled_cluster_indices):
            first_cluster = first_clusters[cluster_index]
            sequence_indices = rng.integers(0, first_cluster.size, size=first_cluster.size)
            if second_clusters is None:
                sampled_effects[output_index] = _scalar_statistic(
                    statistic,
                    first_cluster[sequence_indices],
                )
            else:
                sampled_effects[output_index] = _paired_effect(
                    statistic,
                    first_cluster[sequence_indices],
                    second_clusters[cluster_index][sequence_indices],
                )
        replicates[replicate_index] = sampled_effects.mean()
    return _make_interval(estimate, replicates, confidence_level, n_resamples)


def paired_hierarchical_bootstrap_ci(
    first: ClusterInput,
    second: ClusterInput,
    **kwargs: Any,
) -> BootstrapCI:
    """Explicitly named wrapper for a paired :func:`hierarchical_bootstrap_ci`."""

    return hierarchical_bootstrap_ci(first, second, **kwargs)


def _mean_cluster_effect(
    statistic: Statistic,
    first: list[np.ndarray],
    second: list[np.ndarray] | None,
) -> float:
    if second is None:
        effects = [_scalar_statistic(statistic, cluster) for cluster in first]
    else:
        effects = [
            _paired_effect(statistic, first_cluster, second_cluster)
            for first_cluster, second_cluster in zip(first, second, strict=True)
        ]
    return float(np.mean(effects))


def _paired_effect(
    statistic: Statistic,
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    return _scalar_statistic(statistic, first) - _scalar_statistic(statistic, second)


def _make_interval(
    estimate: float,
    replicates: np.ndarray,
    confidence_level: float,
    n_resamples: int,
) -> BootstrapCI:
    tail_probability = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(replicates, [tail_probability, 1.0 - tail_probability])
    return BootstrapCI(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        confidence_level=float(confidence_level),
        n_resamples=n_resamples,
    )


def _validated_rng(
    seed: int,
    n_resamples: int,
    confidence_level: float,
) -> np.random.Generator:
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError(f"n_resamples must be a positive integer, got {n_resamples!r}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be between zero and one, got {confidence_level}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    return np.random.default_rng(int(seed))


def _scalar_statistic(statistic: Statistic, values: np.ndarray) -> float:
    statistic_value = np.asarray(statistic(values))
    if statistic_value.ndim != 0:
        raise ValueError("statistic must return a scalar")
    scalar = float(statistic_value)
    if not np.isfinite(scalar):
        raise ValueError("statistic returned a non-finite value")
    return scalar


def _as_finite_vector(
    values: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    name: str,
) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sample, got {array.shape}")
    try:
        vector = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must contain numeric values") from error
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _as_clusters(
    values: ClusterInput,
    *,
    name: str,
) -> tuple[tuple[Hashable, ...], list[np.ndarray]]:
    if isinstance(values, Mapping):
        if not values:
            raise ValueError(f"{name} must contain at least one cluster")
        labels = tuple(values.keys())
        clusters = [
            _as_finite_vector(cluster, name=f"{name}[{label!r}]")
            for label, cluster in values.items()
        ]
        return labels, clusters

    raw = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
    # NumPy 1.24+ raises instead of constructing an object array for ragged sequences.  Ragged
    # seed groups are valid here, so defer those inputs to the sequence branch below.
    try:
        array = np.asarray(raw)
    except ValueError:
        array = np.asarray(raw, dtype=object)
    if array.ndim == 2 and array.dtype != object:
        if array.shape[0] == 0:
            raise ValueError(f"{name} must contain at least one cluster")
        labels = tuple(range(array.shape[0]))
        clusters = [
            _as_finite_vector(array[index], name=f"{name}[{index}]")
            for index in range(array.shape[0])
        ]
        return labels, clusters
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(
            f"{name} must be a two-dimensional array, a sequence of vectors, or a mapping"
        )
    if len(raw) == 0:
        raise ValueError(f"{name} must contain at least one cluster")
    labels = tuple(range(len(raw)))
    clusters = [
        _as_finite_vector(cluster, name=f"{name}[{index}]") for index, cluster in enumerate(raw)
    ]
    return labels, clusters
