import numpy as np
import pytest

from seaseg.metrics.segmentation import mean_iou
from seaseg.stats.bootstrap import cluster_bootstrap, sum_by_cluster


def test_sum_by_cluster_hand_example():
    """Assert clusters sorted and their arrays summed correctly"""
    per_image = np.array(
        [
            [[1, 2], [3, 4]],  # b
            [[10, 20], [30, 40]],  # a
            [[5, 6], [7, 8]],  # b
            [[50, 60], [70, 80]],  # a
        ]
    )
    clusters = np.array(["b", "a", "b", "a"])

    cluster_ids, per_cluster = sum_by_cluster(per_image, clusters)

    np.testing.assert_array_equal(cluster_ids, ["a", "b"])
    np.testing.assert_array_equal(
        per_cluster,
        np.array(
            [
                [[60, 80], [100, 120]],
                [[6, 8], [10, 12]],
            ],
            dtype=np.int64,
        ),
    )


def test_sum_by_cluster_preserves_total():
    """Assert summing cluster totals preserves the original total"""
    rng = np.random.default_rng(0)
    per_image = rng.integers(0, 100, size=(12, 3, 3))
    clusters = np.array(["a", "b", "c"] * 4)

    _, per_cluster = sum_by_cluster(per_image, clusters)

    np.testing.assert_array_equal(
        per_cluster.sum(axis=0),
        per_image.sum(axis=0),
    )


def test_sum_by_cluster_no_overflow():
    """Assert uint8 inputs accumulate into int64 without overflowing"""
    per_image = np.array(
        [
            [[200]],
            [[200]],
        ],
        dtype=np.uint8,
    )
    clusters = np.array(["a", "a"])

    cluster_ids, per_cluster = sum_by_cluster(per_image, clusters)

    np.testing.assert_array_equal(cluster_ids, ["a"])
    assert per_cluster[0, 0, 0] == 400
    assert per_cluster.dtype == np.int64


@pytest.mark.parametrize(
    ("per_image", "clusters"),
    [
        # Number of cluster labels does not match number of images
        (
            np.ones((2, 3, 3), dtype=np.int64),
            np.array(["a"]),
        ),
        # Counts must be integer-valued
        (
            np.ones((2, 3, 3), dtype=np.float64),
            np.array(["a", "b"]),
        ),
        # Counts cannot be negative
        (
            -np.ones((2, 3, 3), dtype=np.int64),
            np.array(["a", "b"]),
        ),
        # Cluster labels must be one-dimensional
        (
            np.ones((2, 3, 3), dtype=np.int64),
            np.array([["a"], ["b"]]),
        ),
    ],
)
def test_sum_by_cluster_bad_inputs(per_image, clusters):
    """Assert invalid counts or cluster labels raise ValueError"""
    with pytest.raises(ValueError):
        sum_by_cluster(per_image, clusters)


def test_estimate_is_pooled():
    """Assert the point estimate uses pooled counts, not averaged image metrics"""
    rng = np.random.default_rng(0)
    per_image = rng.integers(0, 100, size=(8, 3, 3))
    clusters = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])

    result = cluster_bootstrap(
        per_image,
        clusters,
        metric_fn=mean_iou,
        n_boot=100,
        seed=42,
    )

    expected = mean_iou(per_image.sum(axis=0))

    assert result["estimate"] == pytest.approx(expected)


def test_output_keys_and_shapes():
    """Assert result contains the expected fields and bootstrap draws"""
    rng = np.random.default_rng(0)
    per_image = rng.integers(0, 100, size=(8, 3, 3))
    clusters = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    n_boot = 200

    result = cluster_bootstrap(
        per_image,
        clusters,
        metric_fn=mean_iou,
        n_boot=n_boot,
        seed=42,
    )

    expected_keys = {
        "estimate",
        "ci_low",
        "ci_high",
        "boot",
        "n_clusters",
        "n_nan",
    }
    assert expected_keys.issubset(result.keys())

    assert result["boot"].shape == (n_boot,)
    assert result["boot"].dtype == np.float64
    assert result["n_clusters"] == 4


def test_deterministic_with_seed():
    """Assert the same seed reproduces the same bootstrap draws"""
    rng = np.random.default_rng(0)
    per_image = rng.integers(0, 100, size=(8, 3, 3))
    clusters = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])

    result_1 = cluster_bootstrap(per_image, clusters, mean_iou, n_boot=200, seed=42)
    result_2 = cluster_bootstrap(per_image, clusters, mean_iou, n_boot=200, seed=42)
    result_3 = cluster_bootstrap(per_image, clusters, mean_iou, n_boot=200, seed=43)

    np.testing.assert_array_equal(result_1["boot"], result_2["boot"])
    assert not np.array_equal(result_1["boot"], result_3["boot"])


def test_identical_clusters_zero_width():
    """Assert identical clusters produce no bootstrap variation in mIoU"""
    matrix = np.array(
        [
            [80, 10, 5],
            [5, 90, 10],
            [5, 10, 85],
        ],
        dtype=np.int64,
    )
    per_image = np.repeat(matrix[np.newaxis, :, :], 5, axis=0)
    clusters = np.array(["a", "b", "c", "d", "e"])

    result = cluster_bootstrap(
        per_image,
        clusters,
        metric_fn=mean_iou,
        n_boot=500,
        seed=42,
    )

    assert result["ci_low"] == pytest.approx(result["estimate"])
    assert result["ci_high"] == pytest.approx(result["estimate"])


def test_ci_contains_estimate():
    """Assert the percentile confidence interval contain the point estimate"""
    rng = np.random.default_rng(0)
    per_image = rng.integers(1, 100, size=(20, 3, 3))
    clusters = np.array([f"clip_{i}" for i in range(20)])

    result = cluster_bootstrap(
        per_image,
        clusters,
        metric_fn=mean_iou,
        n_boot=2000,
        seed=42,
    )

    assert result["ci_low"] <= result["estimate"]
    assert result["estimate"] <= result["ci_high"]


def test_clustering_widens_ci():
    """Assert treating repeated images as independent produces a narrower CI
    than treating their shared source clusters as the independent units
    """
    rng = np.random.default_rng(0)

    n_clusters = 8
    repeats_per_cluster = 5

    # Each cluster has its own distinct confusion matrix
    cluster_matrices = rng.integers(1, 100, size=(n_clusters, 3, 3))

    # Repeat each matrix five times
    per_image = np.repeat(
        cluster_matrices,
        repeats_per_cluster,
        axis=0,
    )

    # Correct (all repeated images share their original cluster label)
    cluster_labels = np.repeat(
        np.arange(n_clusters),
        repeats_per_cluster,
    )

    # Incorrect comparison (treat every image as an independent cluster)
    unique_labels = np.arange(n_clusters * repeats_per_cluster)

    clustered_result = cluster_bootstrap(
        per_image,
        cluster_labels,
        metric_fn=mean_iou,
        n_boot=2000,
        seed=42,
    )

    independent_result = cluster_bootstrap(
        per_image,
        unique_labels,
        metric_fn=mean_iou,
        n_boot=2000,
        seed=42,
    )

    clustered_width = clustered_result["ci_high"] - clustered_result["ci_low"]
    independent_width = independent_result["ci_high"] - independent_result["ci_low"]

    assert clustered_width > independent_width


def test_nan_draws_counted():
    """Assert bootstrap draws missing a required cluster are counted as NaN"""
    per_image = np.array(
        [
            [[1, 0], [0, 0]],  # Only cluster a contributes to [0, 0]
            [[0, 0], [0, 1]],
            [[0, 0], [0, 2]],
        ],
        dtype=np.int64,
    )
    clusters = np.array(["a", "b", "c"])

    def metric_fn(counts):
        # If cluster a was not sampled, this count is zero
        if counts[0, 0] == 0:
            return float("nan")

        return float(counts[0, 0] / counts.sum())

    result = cluster_bootstrap(
        per_image,
        clusters,
        metric_fn=metric_fn,
        n_boot=1000,
        seed=42,
    )

    assert result["n_nan"] > 0
    assert np.isfinite(result["ci_low"])
    assert np.isfinite(result["ci_high"])
    assert result["ci_low"] <= result["ci_high"]


def test_all_nan_draws():
    """Assert that if every bootstrap draw is NaN, the confidence interval is NaN"""
    per_image = np.ones((3, 3, 3), dtype=np.int64)
    clusters = np.array(["a", "b", "c"])

    def metric_fn(counts):
        return float("nan")

    result = cluster_bootstrap(
        per_image,
        clusters,
        metric_fn=metric_fn,
        n_boot=100,
        seed=42,
    )

    assert result["n_nan"] == 100
    assert np.isnan(result["ci_low"])
    assert np.isnan(result["ci_high"])


@pytest.mark.parametrize(
    ("n_boot", "alpha", "clusters"),
    [
        # n_boot must be positive
        (0, 0.05, np.array(["a", "b"])),
        # bool is technically an integer subclass, but should be rejected
        (True, 0.05, np.array(["a", "b"])),
        # alpha must be strictly greater than zero
        (100, 0.0, np.array(["a", "b"])),
        # alpha must be strictly less than one
        (100, 1.5, np.array(["a", "b"])),
        # Cluster-label length must match the number of images
        (100, 0.05, np.array(["a"])),
    ],
)
def test_bootstrap_bad_inputs(n_boot, alpha, clusters):
    """Assert invalid bootstrap parameters or cluster labels raise ValueError."""
    per_image = np.ones((2, 3, 3), dtype=np.int64)

    with pytest.raises(ValueError):
        cluster_bootstrap(
            per_image,
            clusters,
            metric_fn=mean_iou,
            n_boot=n_boot,
            alpha=alpha,
        )
