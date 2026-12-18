import pickle

import numpy as np
import pytest

from cait.serialize.serialize import all_subclasses
from cait.versatile import AggMedian, AggPoly, AggSlidingMedian, AggZero
from cait.versatile.analysisobjects.aggregation import Aggregation

SEED = 137
HOUR_US = 3600*1e6 # one hour in microseconds
START_US = 1426321613000000

RNG = np.random.default_rng(SEED)
TEST_X = START_US + RNG.uniform(0, 3*HOUR_US, 500) # shape (500,), unsorted
TEST_X[::50] = TEST_X[1::50] # include duplicate x-values
# Linear drift + Gaussian noise
TEST_Y = 1.3 + 0.1*(TEST_X - START_US)/(3*HOUR_US) + 0.05*RNG.standard_normal(TEST_X.shape)
TEST_EVAL_X = np.linspace(START_US - HOUR_US, START_US + 4*HOUR_US, 279) # shape (279,), extends beyond data

# Dynamically load all children classes of Aggregation for general sanity checks.
# Detailed tests (e.g. for specific input arguments) are done in dedicated test functions.
all_aggs = all_subclasses(Aggregation)

@pytest.mark.parametrize("agg_obj", all_aggs)
def test_sanity_check_aggregation(agg_obj):
    # Test for default arguments
    agg = agg_obj()
    prepared_instance = agg.prepare(x=TEST_X, y=TEST_Y)

    assert isinstance(prepared_instance, agg.__class__), f"The 'prepare' method of {agg.__class__.__name__} must return the class instance, i.e. its last line has to be 'return self'."

    for eval_x in [
        TEST_EVAL_X, # test 1d input
        TEST_EVAL_X[0], # test scalar input
        list(TEST_EVAL_X), # test list input
        ]:
        values = prepared_instance(eval_x)
        assert isinstance(values, np.ndarray), f"Calling the {agg.__class__.__name__} instance must return a numpy array. Not {type(values)}."
        assert values.shape == np.shape(eval_x), f"Calling the {agg.__class__.__name__} instance must return a numpy array with the same shape as the input array 'x'. Got shapes {values.shape} and {np.shape(eval_x)}."
        assert np.all(np.isfinite(values)), f"{agg.__class__.__name__} returned non-finite values."

    # The order of the data points must not matter
    inds = RNG.permutation(len(TEST_X))
    assert np.allclose(agg_obj().prepare(TEST_X[inds], TEST_Y[inds])(TEST_EVAL_X), prepared_instance(TEST_EVAL_X))

    # Objects have to be picklable (for multiprocessing) and serializable
    assert np.allclose(pickle.loads(pickle.dumps(prepared_instance))(TEST_EVAL_X), prepared_instance(TEST_EVAL_X))
    reconstructed = agg_obj.from_dict(agg.to_dict())
    assert isinstance(reconstructed, agg_obj)
    assert np.allclose(reconstructed.prepare(TEST_X, TEST_Y)(TEST_EVAL_X), prepared_instance(TEST_EVAL_X))

    agg.preview(x=TEST_X, y=TEST_Y, backend="plotly")

    # Test if errors are raised in case of invalid inputs:
    with pytest.raises(ValueError):
        # Unequal lengths of input
        agg_obj().prepare(x=TEST_X[1:], y=TEST_Y)

    with pytest.raises(ValueError):
        # Input not 1d
        agg_obj().prepare(x=[[1,2,3], [3,4,5]], y=[[6,7,8], [9,10,11]])

    with pytest.raises(ValueError):
        # Empty input
        agg_obj().prepare(x=[], y=[])

    with pytest.raises(ValueError):
        # Non-finite input
        agg_obj().prepare(x=[1, 2, 3], y=[1, np.nan, 3])

    with pytest.raises(ValueError):
        # Prepare fine but wrong shape for __call__
        agg_obj().prepare(x=TEST_X, y=TEST_Y)([TEST_EVAL_X[:10], TEST_EVAL_X[:10]])

    # Calling before 'prepare' is an error for all aggregations which store a state
    if agg_obj is not AggZero:
        with pytest.raises(RuntimeError):
            agg_obj()(TEST_EVAL_X)

def test_agg_zero():
    assert np.array_equal(AggZero().prepare(TEST_X, TEST_Y)(TEST_EVAL_X), np.zeros_like(TEST_EVAL_X))

def test_agg_median():
    agg = AggMedian().prepare(TEST_X, TEST_Y)
    assert np.allclose(agg(TEST_EVAL_X), np.median(TEST_Y))

@pytest.mark.parametrize("window", [0.1, 0.5, 2.0])
def test_agg_sliding_median(window):
    agg = AggSlidingMedian(window=window).prepare(TEST_X, TEST_Y)

    # At the data points, compare to a brute-force calculation
    # (median of all points within +-window/2, inclusive)
    x_sorted = np.sort(TEST_X)
    expected = np.array([
        np.median(TEST_Y[np.abs(TEST_X - x) <= window/2*HOUR_US])
        for x in x_sorted
    ])
    assert np.allclose(agg(x_sorted), expected)

    # Outside of the data range, the aggregate is held constant
    assert agg(START_US - 10*HOUR_US) == agg(np.min(TEST_X))
    assert agg(START_US + 10*HOUR_US) == agg(np.max(TEST_X))

def test_agg_sliding_median_param_scale():
    # Window specified in seconds instead of hours must give the same result
    agg_h = AggSlidingMedian(window=0.5).prepare(TEST_X, TEST_Y)
    agg_s = AggSlidingMedian(window=1800, param_scale=1e-6).prepare(TEST_X, TEST_Y)
    assert np.allclose(agg_h(TEST_EVAL_X), agg_s(TEST_EVAL_X))

def test_agg_sliding_median_single_point():
    assert np.array_equal(AggSlidingMedian().prepare([5.], [2.])([0., 5., 9.]), [2., 2., 2.])

@pytest.mark.parametrize("window", [0, -1])
def test_agg_sliding_median_invalid_window(window):
    with pytest.raises(ValueError):
        AggSlidingMedian(window=window)

@pytest.mark.parametrize("poly_order", [0, 1, 2, 3])
def test_agg_poly(poly_order):
    agg = AggPoly(poly_order=poly_order).prepare(TEST_X, TEST_Y)

    # Compare to a least-squares fit in hours (numerically well-conditioned)
    coeffs = np.polyfit((TEST_X - START_US)/HOUR_US, TEST_Y, poly_order)
    assert np.allclose(agg(TEST_EVAL_X), np.polyval(coeffs, (TEST_EVAL_X - START_US)/HOUR_US))

def test_agg_poly_exact():
    # Data exactly on a polynomial is reproduced exactly (also when extrapolating)
    x = np.linspace(START_US, START_US + HOUR_US, 20)
    t = (x - START_US)/HOUR_US
    agg = AggPoly(poly_order=2).prepare(x, 1 + 2*t - 3*t**2)
    t_eval = (TEST_EVAL_X - START_US)/HOUR_US
    assert np.allclose(agg(TEST_EVAL_X), 1 + 2*t_eval - 3*t_eval**2)

@pytest.mark.parametrize("poly_order", [-1, 1.5, True, "1"])
def test_agg_poly_invalid_order(poly_order):
    with pytest.raises(ValueError):
        AggPoly(poly_order=poly_order)

def test_agg_poly_too_few_points():
    with pytest.raises(ValueError):
        # Only 2 distinct x-values for a polynomial of order 2
        AggPoly(poly_order=2).prepare([1, 2, 2], [1, 2, 3])

def test_data_plot_dict():
    # Without flag: a single scatter
    d = Aggregation._get_data_plot_dict(TEST_X, TEST_Y)
    assert list(d["scatter"].keys()) == [Aggregation._PLOT_NAME_DATA]
    assert np.array_equal(d["scatter"][Aggregation._PLOT_NAME_DATA][0], TEST_X)

    # With flag: stable and instable scatters, which together contain all points
    flag = TEST_Y < np.median(TEST_Y)
    d = Aggregation._get_data_plot_dict(TEST_X, TEST_Y, flag=flag)
    stable = d["scatter"][Aggregation._PLOT_NAME_STABLE]
    instable = d["scatter"][Aggregation._PLOT_NAME_INSTABLE]
    assert np.array_equal(stable[1], TEST_Y[flag])
    assert np.array_equal(instable[1], TEST_Y[~flag])

    # Both scatters are present even if one of them is empty
    d = Aggregation._get_data_plot_dict(TEST_X, TEST_Y, flag=np.ones_like(TEST_X, dtype=bool))
    assert len(d["scatter"][Aggregation._PLOT_NAME_INSTABLE][0]) == 0

    # Downsampling applies to data and flag consistently
    d = Aggregation._get_data_plot_dict(TEST_X, TEST_Y, flag=flag, downsample_factor=3)
    assert np.array_equal(d["scatter"][Aggregation._PLOT_NAME_STABLE][1], TEST_Y[::3][flag[::3]])

    with pytest.raises(ValueError):
        Aggregation._get_data_plot_dict(TEST_X, TEST_Y, flag=flag[1:])
    with pytest.raises(TypeError):
        Aggregation._get_data_plot_dict(TEST_X, TEST_Y, flag=flag.astype(int))
    with pytest.raises(ValueError):
        Aggregation._get_data_plot_dict(TEST_X, TEST_Y, downsample_factor=0)

def test_preview_backend():
    with pytest.raises(NotImplementedError):
        AggPoly().preview(TEST_X, TEST_Y, backend="mpl")

def _preview_parts(box):
    """Return the first input widget and the plotted aggregate line of a preview."""
    widget = box.children[0].children[0]
    figure = box.children[1].children[0]
    line = [t for t in figure.data if t.name == Aggregation._PLOT_NAME_AGGREGATE][0]
    return widget, line

def test_preview_uses_init_arguments():
    # Regression test: the preview must use the arguments the object was created with,
    # including those without a widget (here 'param_scale').
    x = np.linspace(0, 10, 100)
    y = np.sin(x) + 10
    x_grid = np.linspace(0, 10, 1000)

    agg = AggSlidingMedian(window=1, param_scale=1)
    widget, line = _preview_parts(agg.preview(x, y, backend="plotly"))
    assert widget.value == 1
    assert np.allclose(line.y, AggSlidingMedian(window=1, param_scale=1).prepare(x, y)(x_grid))

    # Changing the widget re-calculates the aggregate (keeping 'param_scale') ...
    widget.value = 3.0
    assert np.allclose(line.y, AggSlidingMedian(window=3, param_scale=1).prepare(x, y)(x_grid))
    # ... without modifying the original object
    assert agg._init_kwargs == dict(window=1, param_scale=1)

def test_preview_on_class():
    # Called on the class, the preview starts at the default parameters
    widget, line = _preview_parts(AggSlidingMedian.preview(TEST_X, TEST_Y, backend="plotly"))
    assert widget.value == AggSlidingMedian._PREVIEW_INPUTS["window"]["default"]
    x_grid = np.linspace(np.min(TEST_X), np.max(TEST_X), 1000)
    assert np.allclose(line.y, AggSlidingMedian().prepare(TEST_X, TEST_Y)(x_grid))

@pytest.mark.parametrize("poly_order", [3, 6])
def test_preview_initial_widget_value(poly_order):
    # Regression test: widgets start at the initial values, also outside of the default domain
    widget, _ = _preview_parts(AggPoly(poly_order=poly_order).preview(TEST_X, TEST_Y, backend="plotly"))
    assert widget.value == poly_order
