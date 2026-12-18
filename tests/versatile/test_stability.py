import pickle

import numba as nb
import numpy as np
import pytest

from cait.versatile import AggPoly, AggSlidingMedian, Stability
from cait.versatile.analysisobjects.aggregation import AggZero
from cait.versatile.analysisobjects.stability import _find_instable_intervals

SEED = 137
HOUR_US = 3600*1e6 # one hour in microseconds
START_US = 1426321613000000

@nb.njit
def reference_flag_bad_periods(control_timestamps, control_values, timestamps_to_check, lower_limit, upper_limit):
    """
    Reference algorithm which Stability is based on. Within the range of the control
    timestamps (and for sorted 'timestamps_to_check'), Stability has to give the same
    result for cut_method='fixed' and aggregation=None.
    """
    n = len(control_values)
    m = len(timestamps_to_check)
    bad_mask = np.zeros(m, dtype=np.bool_)
    i = 0
    while i < n:
        if lower_limit <= control_values[i] <= upper_limit:
            i += 1
            continue
        first_bad = i
        while i < n and (control_values[i] < lower_limit or control_values[i] > upper_limit):
            i += 1
        start_time = timestamps_to_check[0] if first_bad == 0 else control_timestamps[first_bad - 1]
        end_time = timestamps_to_check[-1] if i == n else control_timestamps[i]
        for j in range(m):
            if start_time <= timestamps_to_check[j] <= end_time:
                bad_mask[j] = True
    return bad_mask

def make_data(seed=SEED, n=300, bad_fraction=0.05):
    """Control pulse-like data: sorted timestamps, values ~1 with some outliers (some in runs)."""
    rng = np.random.default_rng(seed)
    x = np.sort(START_US + rng.uniform(0, 3*HOUR_US, n))
    y = 1 + 0.01*rng.standard_normal(n)
    bad = rng.random(n) < bad_fraction
    bad |= np.roll(bad, 1) & (rng.random(n) < 0.5) # make some runs longer
    y[bad] += rng.choice([-1, 1], size=np.sum(bad))*0.5
    return x, y

@pytest.mark.parametrize("seed", range(20))
def test_matches_reference_algorithm(seed):
    x, y = make_data(seed)
    lower, upper = 0.9, 1.1
    stability = Stability(x, y, "fixed", None, (lower, upper))

    # Sorted timestamps inside the data range (including the data points themselves)
    rng = np.random.default_rng(seed)
    x_check = np.sort(np.concatenate([x, rng.uniform(x[0], x[-1], 2000)]))
    expected_bad = reference_flag_bad_periods(x, y, x_check, lower, upper)

    assert np.array_equal(stability(x_check), ~expected_bad)

def test_intervals_by_hand():
    x = np.arange(10, dtype=float)
    #                 0     1      2      3     4     5      6     7     8      9
    flag = np.array([True, False, False, True, True, False, True, True, True, False])

    # Bad run [1, 2] -> from x=0 to x=3; bad point 5 -> from 4 to 6; bad point 9 at the end -> from 8 to 9
    assert np.array_equal(_find_instable_intervals(x, flag), [[0, 3], [4, 6], [8, 9]])

    # Bad point at the beginning: interval starts at the first data point
    assert np.array_equal(_find_instable_intervals(x, ~np.eye(10, dtype=bool)[0]), [[0, 1]])

    # All good / all bad
    assert _find_instable_intervals(x, np.ones(10, dtype=bool)).shape == (0, 2)
    assert np.array_equal(_find_instable_intervals(x, np.zeros(10, dtype=bool)), [[0, 9]])

    # A single good point between two bad runs does not make anything stable (intervals touch and are merged)
    flag = np.array([True, False, True, False, True, True, True, True, True, True])
    assert np.array_equal(_find_instable_intervals(x, flag), [[0, 4]])

def test_gaps():
    x = np.array([0, 1, 2, 5, 6, 7, 20, 21], dtype=float)
    y = np.ones_like(x)

    # Without max_x_gap, everything (within the data range) is stable
    assert Stability(x, y, "fixed", None, (0, 2)).instable_intervals.shape == (0, 2)

    # Gaps > 2 (here in units of x, i.e. param_scale=1) are instable
    stability = Stability(x, y, "fixed", None, (0, 2), max_x_gap=2, param_scale=1)
    assert np.array_equal(stability.instable_intervals, [[2, 5], [7, 20]])
    assert np.array_equal(stability([1, 3, 6, 10, 20.5]), [True, False, True, False, True])

    # Gaps and bad points are merged
    y[3] = 10 # bad point at x=5 -> interval [2, 6], overlaps with gap [2, 5]
    stability = Stability(x, y, "fixed", None, (0, 2), max_x_gap=2, param_scale=1)
    assert np.array_equal(stability.instable_intervals, [[2, 6], [7, 20]])

    # Same in hours for microsecond timestamps (default param_scale)
    x_us = START_US + x*HOUR_US
    stability = Stability(x_us, y, "fixed", None, (0, 2), max_x_gap=2)
    assert np.array_equal(stability.instable_intervals, START_US + np.array([[2, 6], [7, 20]])*HOUR_US)

def test_outside_data_range():
    x, y = make_data()
    stability = Stability(x, y, "fixed", None, (0, 2)) # all points good
    assert stability.instable_intervals.shape == (0, 2)
    assert np.array_equal(stability([x[0] - 1, x[0], x[-1], x[-1] + 1]), [False, True, True, False])

def test_call_shapes():
    x, y = make_data()
    stability = Stability(x, y, "fixed", None, (0.9, 1.1))
    for x_check in [x, x[0], list(x[:10]), x[::-1]]:
        out = stability(x_check)
        assert isinstance(out, np.ndarray) and out.dtype == bool
        assert out.shape == np.shape(x_check)
    # Order of the inputs does not matter
    assert np.array_equal(stability(x[::-1]), stability(x)[::-1])
    with pytest.raises(ValueError):
        stability(np.ones((2, 2)))

def test_quantile():
    x, y = make_data(bad_fraction=0)
    stability = Stability(x, y, "quantile", None, (0.05, 0.95))
    assert np.allclose(stability.limits, np.quantile(y, (0.05, 0.95)))
    assert abs(np.mean(stability.flag) - 0.9) < 0.01

    # Without an aggregation, a quantile cut is the same as a quantile cut around the global median
    from cait.versatile import AggMedian
    assert np.array_equal(Stability(x, y, "quantile", AggMedian(), (0.05, 0.95)).flag, stability.flag)

def test_sigma():
    rng = np.random.default_rng(SEED)
    x = np.arange(100000, dtype=float)
    y = rng.normal(5, 0.1, x.size)
    y[:500] += 3 # outliers, which must not inflate the (robust) sigma estimate

    stability = Stability(x, y, "sigma", None, (-3, 3))
    median = np.median(y)
    sigma = 1.4826*np.median(np.abs(y - median))
    assert np.allclose(stability.limits, (median - 3*sigma, median + 3*sigma))
    assert np.allclose(stability.limits, (4.7, 5.3), atol=0.01)

    # All outliers and ~0.27% of the Gaussian points are bad
    assert np.all(~stability.flag[:500])
    assert abs(np.mean(~stability.flag[500:]) - 0.0027) < 0.001

    # Asymmetric bounds
    assert np.allclose(Stability(x, y, "sigma", None, (-1, 2)).limits, (median - sigma, median + 2*sigma))

    # Residuals with respect to an aggregation: sigma is estimated around the trend
    drift = Stability(x, y + 1e-4*x, "sigma", AggPoly(poly_order=1), (-3, 3))
    assert np.array_equal(drift.flag[:500], stability.flag[:500])
    assert abs(np.mean(~drift.flag[500:]) - 0.0027) < 0.001

def test_aggregation_is_used():
    # A drifting signal with a single spike: absolute bounds cannot find the spike
    # without flagging the drift, but residual bounds around a sliding median can.
    x = np.linspace(0, 100, 1001)
    y = 0.1*x
    y[500] += 1

    stability = Stability(x, y, "fixed", AggSlidingMedian(window=5, param_scale=1), (-0.5, 0.5))
    assert np.array_equal(np.nonzero(~stability.flag)[0], [500])
    assert np.array_equal(stability.instable_intervals, [[x[499], x[501]]])

    # The same with a polynomial drift
    stability = Stability(x, y, "fixed", AggPoly(poly_order=1), (-0.5, 0.5))
    assert np.array_equal(np.nonzero(~stability.flag)[0], [500])

def test_flag_in_input_order():
    x, y = make_data()
    inds = np.random.default_rng(SEED).permutation(len(x))
    sorted_stability = Stability(x, y, "fixed", None, (0.9, 1.1))
    shuffled_stability = Stability(x[inds], y[inds], "fixed", None, (0.9, 1.1))

    assert np.array_equal(shuffled_stability.flag, sorted_stability.flag[inds])
    assert np.array_equal(shuffled_stability.flag, (y[inds] >= 0.9) & (y[inds] <= 1.1))
    assert np.array_equal(shuffled_stability.instable_intervals, sorted_stability.instable_intervals)

def test_aggregation_object_not_modified():
    x, y = make_data()
    agg = AggPoly(poly_order=2)
    Stability(x, y, "quantile", agg, (0.01, 0.99))
    with pytest.raises(RuntimeError):
        agg(x) # still not prepared

@pytest.mark.parametrize("kwargs, error", [
    (dict(cut_method="unknown"), ValueError),
    (dict(aggregation="median"), TypeError),
    (dict(bounds=(1.1, 0.9)), ValueError),
    (dict(bounds=(0.9, 1.0, 1.1)), ValueError),
    (dict(bounds=(-np.inf, 1.1)), ValueError),
    (dict(cut_method="quantile", bounds=(0.5, 1.5)), ValueError),
    (dict(cut_method="sigma", bounds=(-np.inf, 3)), ValueError),
    (dict(max_x_gap=0), ValueError),
    (dict(param_scale=-1), ValueError),
    (dict(y=np.ones(10)), ValueError),
])
def test_invalid_inputs(kwargs, error):
    x, y = make_data()
    inputs = dict(x=x, y=y, cut_method="fixed", aggregation=None, bounds=(0.9, 1.1))
    inputs.update(kwargs)
    with pytest.raises(error):
        Stability(**inputs)

@pytest.mark.parametrize("aggregation", [None, AggSlidingMedian(window=0.2)])
def test_serialization(tmp_path, aggregation):
    x, y = make_data()
    stability = Stability(x, y, "quantile", aggregation, (0.01, 0.99), max_x_gap=0.1)

    fname = str(tmp_path / "stability")
    stability.to_file(fname)
    reconstructed = Stability.from_file(fname)
    assert np.array_equal(reconstructed(x), stability(x))
    assert np.array_equal(reconstructed.instable_intervals, stability.instable_intervals)

    assert np.array_equal(pickle.loads(pickle.dumps(stability))(x), stability(x))

@pytest.mark.parametrize("backend", ["plotly", "mpl"])
def test_plot(backend):
    x, y = make_data()
    Stability(x, y, "fixed", AggSlidingMedian(window=0.5), (-0.1, 0.1)).plot(backend=backend)
    # Also without any instable intervals
    Stability(x, y, "fixed", None, (0, 2)).plot(backend=backend)

def test_preview():
    x, y = make_data()
    stability = Stability(x, y, "fixed", AggSlidingMedian(window=0.5), (-0.1, 0.1))
    flag_before = stability.flag

    box = stability.preview()
    agg_row, cut_row, status, figure_row = box.children
    window_input = agg_row.children[0]
    method_input, lower_input, upper_input = cut_row.children
    figure = figure_row.children[0]
    traces = lambda: {t.name: t for t in figure.data}

    # Widgets start at the initial values
    assert window_input.value == 0.5
    assert (method_input.value, lower_input.value, upper_input.value) == ("fixed", -0.1, 0.1)
    assert len(traces()["Instable"].x) == np.sum(~flag_before)

    # Changing the bounds updates the plot
    lower_input.value, upper_input.value = -1, 1
    assert len(traces()["Instable"].x) == 0

    # Invalid bounds are reported (and the plot is kept)
    lower_input.value = 2
    assert status.value.startswith("Invalid input")
    assert len(traces()["Instable"].x) == 0

    # Changing method and aggregation works as well
    method_input.value = "quantile"
    lower_input.value, upper_input.value = 0.1, 0.9
    window_input.value = 1.0
    assert not status.value.startswith("Invalid input")
    assert len(traces()["Instable"].x) > 0

    # The original object is not modified
    assert np.array_equal(stability.flag, flag_before)

    with pytest.raises(NotImplementedError):
        stability.preview(backend="mpl")
