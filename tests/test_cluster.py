"""Checks on the clustering code: the loss it reports, and e-means itself."""

import numpy as np
import pytest

from cellmeans import cluster, metrics


@pytest.fixture(scope="module")
def blobs() -> np.ndarray:
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]])
    return np.repeat(centres, 250, axis=0) + rng.normal(0, 0.4, (1000, 2)).astype(np.float32)


def test_loss_matches_a_direct_computation(blobs):
    centroids = blobs[:4].astype(np.float64)
    labels = metrics.assign(blobs, centroids)
    direct = np.mean(np.sum((blobs - centroids[labels]) ** 2, axis=1, dtype=np.float64))
    assert metrics.loss_given_labels(blobs, centroids, labels) == pytest.approx(direct, rel=1e-12)


def _loss(x, fit):
    return metrics.kmeans_loss(x, fit.centroids)[0]


def test_kmeanspp_finds_the_four_blobs(blobs):
    """With a careful start the four blobs are found; the noise is 0.4 per axis."""
    fit = cluster.kmeanspp_sklearn(blobs, 4, seed=0)
    assert _loss(blobs, fit) < 0.5
    assert metrics.cluster_sizes(metrics.assign(blobs, fit.centroids), 4)["min_size"] > 200


def test_random_rows_can_start_lloyd_in_a_bad_place(blobs):
    """Random-row starts are what the benchmark uses; they do get stuck."""
    losses = [_loss(blobs, cluster.lloyd_faiss(blobs, 4, seed=s)) for s in range(8)]
    assert min(losses) < 0.5
    assert max(losses) > 1.0


def test_emeans_is_deterministic_for_a_seed(blobs):
    first = cluster.emeans_faiss(blobs, 4, seed=3)
    second = cluster.emeans_faiss(blobs, 4, seed=3)
    assert _loss(blobs, first) == _loss(blobs, second)
    np.testing.assert_allclose(first.centroids, second.centroids)


def test_emeans_from_the_same_start_as_lloyd_ends_close_to_it(blobs):
    init = cluster.initial_centroids(blobs, 4, seed=1)
    lloyd = cluster.lloyd_faiss(blobs, 4, seed=1, init=init)
    emeans = cluster.emeans_faiss(blobs, 4, seed=1, init=init)
    assert _loss(blobs, emeans) < 1.05 * _loss(blobs, lloyd)


@pytest.mark.parametrize("budget", [1, 2.5, 5])
def test_emeans_reports_the_work_it_did(blobs, budget):
    fit = cluster.emeans_faiss(blobs, 4, seed=0, nepochs=budget)
    assert fit.epochs == pytest.approx(budget, rel=0.35)


def test_more_centroids_cannot_raise_the_loss(blobs):
    losses = [_loss(blobs, cluster.lloyd_faiss(blobs, k, seed=0)) for k in (2, 4, 8)]
    assert losses[0] > losses[1] > losses[2]
