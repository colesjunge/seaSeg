from collections.abc import Callable

import numpy as np


def sum_by_cluster(per_image: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapses images to clusters, so resampling picks rows of a K-row array
    In: per_image (N, ...), array of per-image counts (e.g. Nx3x3 confusion matrices);
        clusters  (N,), array containing the cluster label for each image (e.g. sequence_id strings)
    Out: cluster_ids (K,), unique cluster labels;
        per_cluster (K, ...), counts summed within each cluster
    """

    per_image = np.asarray(per_image)
    clusters = np.asarray(clusters)

    if per_image.ndim < 1:
        raise ValueError("per_image must have at least one dimension")

    if clusters.ndim != 1:
        raise ValueError("clusters must be one-dimensional")

    if len(clusters) != len(per_image):
        raise ValueError("clusters and per_image must have the same length")

    if not np.issubdtype(per_image.dtype, np.integer) and per_image.dtype != np.bool_:
        raise ValueError("per_image must contain integer counts")

    if np.any(per_image < 0):
        raise ValueError("per_image counts must be nonnegative")

    if np.issubdtype(per_image.dtype, np.unsignedinteger):
        if np.any(per_image > np.iinfo(np.int64).max):
            raise ValueError("per_image contains values too large for int64")

    # Assign each image an integer cluster index
    cluster_ids, inverse = np.unique(clusters, return_inverse=True)

    # Allocate one count array per unique cluster
    per_cluster = np.zeros((len(cluster_ids),) + per_image.shape[1:], dtype=np.int64)

    # Add each image's counts to its corresponding cluster
    np.add.at(per_cluster, inverse, per_image)

    return cluster_ids, per_cluster


def cluster_bootstrap(
    per_image: np.ndarray,
    clusters: np.ndarray,
    metric_fn: Callable,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Estimate = metric_fn(sum of all images);
    Each of n_boot times, draw K clusters with replacement,
    sum their counts, apply metric_fn; percentile CI over the non-NaN draws.
    In: per_image (N, ...), array of per-image counts (e.g. Nx3x3 confusion matrices);
        clusters  (N,), array containing the cluster label for each image (e.g. sequence_id strings);
        metric_fn, function accepting a summed count array and returning a scalar metric. (e.g. mean_iou);
        n_boot, number of bootstrap replicates;
        seed, for reproducibility;
        alpha, significance level for the two-sided percentile confidence interval;
    Out: bootstrap_stats {"estimate": float,
                    "ci_low": float,
                    "ci_high": float,
                    "boot": (n_boot,) float64,
                    "n_clusters": int,
                    "n_nan": int}
    """

    per_image = np.asarray(per_image)
    clusters = np.asarray(clusters)

    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, (bool, np.bool_)) or n_boot < 1:
        raise ValueError("n_boot must be an integer >= 1")

    if not 0 < alpha < 1:
        raise ValueError("alpha must satisfy 0 < alpha < 1")

    # Aggregate image counts into K cluster-level arrays
    cluster_ids, per_cluster = sum_by_cluster(per_image, clusters)

    K = len(cluster_ids)

    if K == 0:
        raise ValueError("at least one cluster is required")

    # Point estimate (pool all original counts)
    estimate = float(metric_fn(per_cluster.sum(axis=0)))

    # Create rng
    rng = np.random.default_rng(seed)

    # Draw K cluster indices for each of B bootstrap replicates
    idx = rng.integers(low=0, high=K, size=(n_boot, K))

    # Gather sampled clusters and sum their counts
    # Shape before sum (n_boot, K, ...)
    # Shape after sum (n_boot, ...)
    sampled_counts = per_cluster[idx].sum(axis=1)

    # Apply metric to each bootstrap replicate
    boot = np.array([metric_fn(counts) for counts in sampled_counts], dtype=np.float64)

    # Identify valid bootstrap estimates
    valid_boot = boot[~np.isnan(boot)]

    n_nan = int(np.isnan(boot).sum())

    # Calculate percentile confidence interval
    if valid_boot.size == 0:
        ci_low = float("nan")
        ci_high = float("nan")
    else:
        ci_low, ci_high = np.percentile(valid_boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    bootstrap_stats = {
        "estimate": estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "boot": boot,
        "n_clusters": K,
        "n_nan": n_nan,
    }

    return bootstrap_stats
