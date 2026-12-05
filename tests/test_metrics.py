"""Checks on the agreement measures and on the resampling used for scaling."""

import numpy as np
import pytest

from cellmeans import benchmark, metrics


def test_identical_partitions_agree_perfectly():
    labels = np.repeat(np.arange(5), 20)
    assert metrics.adjusted_rand_index(labels, labels) == pytest.approx(1.0)
    assert metrics.normalised_mutual_information(labels, labels) == pytest.approx(1.0)


def test_relabelling_does_not_change_agreement():
    truth = np.repeat(np.arange(4), 25)
    renamed = (truth + 2) % 4
    assert metrics.adjusted_rand_index(truth, renamed) == pytest.approx(1.0)


def test_independent_partitions_score_about_zero():
    rng = np.random.default_rng(0)
    truth = np.repeat(np.arange(4), 250)
    assert abs(metrics.adjusted_rand_index(truth, rng.permutation(truth))) < 0.01


def test_pairwise_ari_is_symmetric_with_ones_on_the_diagonal():
    rng = np.random.default_rng(1)
    partitions = [rng.integers(0, 3, 60) for _ in range(4)]
    matrix = metrics.pairwise_ari(partitions)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(np.diag(matrix), 1.0)


def test_resampling_keeps_the_shape_of_the_cloud():
    rng = np.random.default_rng(2)
    source = rng.normal(0, 1, (2000, 8)).astype(np.float32)
    bigger, _ = benchmark.resample_embedding(source, 20000, noise=0.05, seed=0)
    assert bigger.shape == (20000, 8)
    np.testing.assert_allclose(bigger.mean(0), source.mean(0), atol=0.05)
    np.testing.assert_allclose(bigger.std(0), source.std(0), rtol=0.05)
