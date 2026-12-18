import numpy as np
import pytest
import scipy as sp

from cait.versatile.analysisobjects.helper import gauss_smoothing

@pytest.mark.parametrize("width", [0.3, 1.0, 100.0])
def test_gauss_smoothing(width):
    # Regression test: the last data point was never included in the smoothed
    # values of the other data points.
    rng = np.random.default_rng(137)
    x = np.sort(rng.uniform(0, 10, 50))
    y = rng.standard_normal(50)

    # Brute force: Gaussian-weighted mean of all points closer than 3 sigma
    dist = x[:, None] - x[None, :]
    weights = sp.stats.norm.pdf(dist, scale=width)*(np.abs(dist) < 3*width)
    expected = np.sum(weights*y[None, :], axis=1)/np.sum(weights, axis=1)

    assert np.allclose(gauss_smoothing(x, y, width), expected)

    # For a very wide kernel, all smoothed values are (almost) the plain mean
    assert np.allclose(gauss_smoothing(np.arange(5.), np.array([0., 0., 0., 0., 1.]), 1e6), 0.2)
