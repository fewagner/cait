import numpy as np
import pytest
import scipy as sp

from cait.serialize.serialize import all_subclasses
from cait.versatile import EnergyCalibration, MockData
from cait.versatile.analysisobjects.testpulseresponse import TestpulseResponse
from cait.versatile.analysisobjects.transferfunction import TransferFunction

SEED = 137

TEST_TS = MockData(n_events=137).get_event_iterator().timestamps # shape (137,)
TEST_TPAS = np.array([1.2, 3.4, 5.8, 9.4]) # shape (4,)
TEST_TPH = sp.stats.norm.rvs(loc=np.array([TEST_TPAS]).T, 
                             scale=0.2, 
                             size=(4,len(TEST_TS)),
                             random_state=SEED,
                             ) # shape (4, 137)
TEST_EVAL_TS = MockData(n_events=279).get_event_iterator().timestamps # shape (279,)
TEST_EVAL_TPES = np.linspace(np.linspace(0, 8, 31), 
                             np.linspace(1, 9, 31), 
                             len(TEST_TS)
                             ) # shape (137, 31)
TEST_EVAL_PHS = np.linspace(np.linspace(0, 8, 31), 
                             np.linspace(1, 9, 31), 
                             len(TEST_TS)
                             ) # shape (137, 31)

# Dynamically load all children classes for TestpulseResponse and TransferFunction
# for general sanity checks. Detailed tests (e.g. for different input arguments)
# have to be checked separately in dedicated test functions.
all_tprs = all_subclasses(TestpulseResponse)
all_tfs = all_subclasses(TransferFunction)

@pytest.mark.parametrize("tpr_obj", all_tprs)
def test_sanity_check_testpulse_response(tpr_obj):
    # Test for default arguments
    tpr = tpr_obj()
    prepared_instance = tpr.prepare(x=TEST_TS, tp_phs=TEST_TPH[0])
    
    assert isinstance(prepared_instance, tpr.__class__), f"The 'prepare' method of {tpr.__class__.__name__} must return the class instance, i.e. its last line has to be 'return self'."

    for eval_ts in [
        TEST_EVAL_TS, # test 1d input
        TEST_EVAL_TS[0], # test scalar input
        ]:
        tpe_values = prepared_instance(eval_ts)
        assert isinstance(tpe_values, np.ndarray), f"Calling the {tpr.__class__.__name__} instance must return a numpy array. Not {type(tpe_values)}."
        assert tpe_values.shape == np.shape(eval_ts), f"Calling the {tpr.__class__.__name__} instance must return a numpy array with the same shape as the input array 'x'. Got shapes {tpe_values.shape} and {np.shape(eval_ts)}."

    tpr.preview(x=TEST_TS, tp_phs=TEST_TPH[0], backend="plotly")

    # Test if errors are raised in case of shape mismatch:
    with pytest.raises(ValueError):
        # Unequal lengths of input
        tpr_obj().prepare(x=TEST_TS[1:], tp_phs=TEST_TPH[0])

    with pytest.raises(ValueError):
        # Input not 1d
        tpr_obj().prepare(x=[[1,2,3], [3,4,5]], tp_phs=[[6,7,8], [9,10,11]])

    with pytest.raises(ValueError):
        # Prepare fine but wrong shape for __call__
        tpr_obj().prepare(x=TEST_TS, tp_phs=TEST_TPH[0])([TEST_EVAL_TS[:10], TEST_EVAL_TS[:10]])

    with pytest.warns(UserWarning):
        # Warning when < 10 data points
        tpr_obj().prepare(x=[0, 1, 2, 3], tp_phs=[1, 2, 1, 1])

    with pytest.warns(UserWarning):
        # Warning when outliers present
        tpr_obj().prepare(x=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 
                          tp_phs=[1, 1, 1, 1, 2, 1, 0, 100, 2, 1, 1, 1])

@pytest.mark.parametrize("tf_obj", all_tfs)
def test_sanity_check_transfer_function(tf_obj):
    # Test for default arguments
    tf = tf_obj()

    # Test different pairs of input shapes
    for input_tp_phs, input_tpes, input_phs in [
        (
            TEST_TPH[:,0], 
            TEST_EVAL_TPES[0][0], 
            TEST_EVAL_PHS[0][0]
         ), # 1d fit, scalar evaluation
        (
            TEST_TPH[:,0], 
            TEST_EVAL_TPES[0], 
            TEST_EVAL_PHS[0]
        ), # 1d fit, 1d evaluation
        (
            TEST_TPH.T, 
            np.atleast_2d(TEST_EVAL_TPES[:,0]).T, 
            np.atleast_2d(TEST_EVAL_PHS[:,0]).T
        ), # 2d fit, 1d evaluation
        (
            TEST_TPH.T, 
            TEST_EVAL_TPES, 
            TEST_EVAL_PHS
        ), # 2d fit, 2d evaluation
    ]:
        # FORWARD
        ph_output = tf(TEST_TPAS, input_tp_phs, input_tpes)
        assert isinstance(ph_output, np.ndarray), f"Calling the {tf.__class__.__name__} instance must return a numpy array. Not {type(ph_output)}."
        assert ph_output.shape == input_tpes.shape, f"Calling the {tf.__class__.__name__} instance must return a numpy array with the same shape as the 'tpes' input shape. Expected {input_tpes.shape}, got {ph_output.shape}."

        # INVERSE
        tpe_output = tf.inverse(TEST_TPAS, input_tp_phs, input_phs)
        assert isinstance(tpe_output, np.ndarray), f"Calling .inverse() on the {tf.__class__.__name__} instance must return a numpy array. Not {type(tpe_output)}."
        assert tpe_output.shape == input_phs.shape, f"Calling .inverse() on the {tf.__class__.__name__} instance must return a numpy array with the same shape as the 'phs' input shape. Expected {input_phs.shape}, got {tpe_output.shape}."

        # Check consistency (allow 2*eps because we do it backwards and forwards, so we
        # could pick up slightly more inaccuracy than the root finder allows)
        assert np.allclose(
           tf.inverse(TEST_TPAS, input_tp_phs, tf(TEST_TPAS, input_tp_phs, input_tpes)), 
           input_tpes,
           rtol=0,
           atol=2*tf._DEFAULT_ROOT_FIND_ARGS["eps"],
           ), f"Calling f.inverse(f(x)) on {tf.__class__.__name__} must return x."
        assert np.allclose(
            tf(TEST_TPAS, input_tp_phs, tf.inverse(TEST_TPAS, input_tp_phs, input_phs)), 
            input_phs,
            rtol=0,
            atol=2*tf._DEFAULT_ROOT_FIND_ARGS["eps"],
            ), f"Calling f(f.inverse(x)) on {tf.__class__.__name__} must return x."

    # Test if errors are correctly raised in case of shape mismatch.
    # I.e. we check if input sanitization/validation is performed.
    # Repeat for both forward and inverse.
    for f, test_input in zip([tf, tf.inverse],[TEST_EVAL_TPES, TEST_EVAL_PHS]):
        with pytest.raises(ValueError):
            # Unequal lengths of inputs (tpas, tp_phs)
            f(TEST_TPAS, TEST_TPH[1:,0], test_input[0])
        with pytest.raises(ValueError):
            # Non-1d input for tpas
            f([TEST_TPAS, TEST_TPAS], TEST_TPH[:,0], test_input[0])
        with pytest.raises(ValueError):
            # Too high dimensional input for tpas
            f([TEST_TPAS, TEST_TPAS], TEST_TPH[:,0], test_input[0])
        with pytest.raises(ValueError):
            # Too high dimensional input for tpes
            f(TEST_TPAS, TEST_TPH[:,0], [[test_input[0]]])
        with pytest.raises(ValueError):
            # tpas dimension doesn't match tp_ph dimension
            f(TEST_TPAS, TEST_TPH.T[:,1:], test_input[1:, :])
        with pytest.raises(ValueError):
            # tp_ph dimension doesn't match tpe dimension
            f(TEST_TPAS, TEST_TPH.T, test_input[1:, :])

@pytest.mark.parametrize("tpr_obj", all_tprs)
@pytest.mark.parametrize("tf_obj", all_tfs)
def test_energy_calibration(tpr_obj, tf_obj):
    rng_seed = 137

    N = 5000
    start_us = 1426321613000000
    ts = np.hstack([sp.stats.randint.rvs(low=start_us,
                                        high=start_us+3*1e6*3600, 
                                        size=N, 
                                        random_state=rng_seed), 
                    sp.stats.randint.rvs(low=start_us+4*1e6*3600,
                                        high=start_us+7*1e6*3600, 
                                        size=N,
                                        random_state=rng_seed)])
    tpas = sp.stats.randint.rvs(low=1, high=6, size=2*N, random_state=rng_seed)
    tp_phs = sp.stats.norm.rvs(loc=np.sqrt(0.3*tpas), scale=0.05, size=2*N, random_state=rng_seed)

    my_ecal = EnergyCalibration(
        tp_x=ts,
        tp_phs=tp_phs,
        tpas=tpas,
        testpulse_response=tpr_obj(),
        transfer_function=tf_obj(),
        max_x_gap=0.5, 
    )

    in_arr1 = np.linspace(2, 5, 10)
    in_arr2 = np.array([np.linspace(2, 5, 10), 
                       np.linspace(2, 5, 10), 
                       np.linspace(2, 5, 10)]).T
    out_arr1 = my_ecal(ts[10:20], in_arr1)
    out_arr2 = my_ecal(ts[10:20], in_arr2)
    
    inv_out_arr1 = my_ecal.inverse(ts[10:20], out_arr1)
    inv_out_arr2 = my_ecal.inverse(ts[10:20], out_arr2)

    for in_arr, inv_out_arr in zip([in_arr1, in_arr2], [inv_out_arr1, inv_out_arr2]):
        assert np.allclose(
                in_arr, 
                inv_out_arr,
                rtol=0,
                atol=10*tf_obj._DEFAULT_ROOT_FIND_ARGS["eps"],
                ), f"Calling f(f.inverse(x)) on {my_ecal.__class__.__name__} must return x."
        
    # Try basic plotting
    my_ecal.plot_testpulse_response(backend="plotly")
    my_ecal.plot_transfer_function(ts[10], backend="plotly")

    # Trying to plot for multiple times
    with pytest.raises(ValueError):
        my_ecal.plot_transfer_function(ts[10:20])

    # Try preview plotting
    my_ecal.preview(backend="plotly")
    
def _first_widgets_and_fit(box):
    """Return the input widgets (by name) and the plotted fit line of a TestpulseResponse/TransferFunction preview."""
    inputs = {w.description: w for w in box.children[0].children}
    fit = [t for t in box.children[1].children[0].data if t.name == "Fit"][0]
    return inputs, fit

def test_tpr_preview_uses_init_arguments():
    # Regression test: the preview starts at the parameters of the instance and keeps
    # parameters without a widget (here 'param_scale').
    from cait.versatile import TPRCubicSpline, TPRPoly
    x = np.linspace(0, 10, 100)
    y = 10 + 0.1*x + sp.stats.norm.rvs(scale=0.05, size=100, random_state=SEED)
    x_grid = np.linspace(0, 10, 1000)

    tpr = TPRCubicSpline(kernel_length=1, param_scale=1)
    inputs, fit = _first_widgets_and_fit(tpr.preview(x, y, backend="plotly"))
    assert inputs["kernel_length"].value == 1
    assert np.allclose(fit.y, TPRCubicSpline(kernel_length=1, param_scale=1).prepare(x, y)(x_grid))

    inputs["kernel_length"].value = 2
    assert np.allclose(fit.y, TPRCubicSpline(kernel_length=2, param_scale=1).prepare(x, y)(x_grid))

    inputs, _ = _first_widgets_and_fit(TPRPoly(poly_order=3).preview(x, y, backend="plotly"))
    assert inputs["poly_order"].value == 3

def test_tf_preview_uses_init_arguments():
    from cait.versatile import TFPoly
    tpas = np.array([1., 2., 3., 5.])
    tp_phs = np.sqrt(tpas)

    inputs, _ = _first_widgets_and_fit(TFPoly(poly_deg=2, fix_at_yaxis=False, y_intercept=0.3).preview(tpas, tp_phs, backend="plotly"))
    assert {k: w.value for k, w in inputs.items()} == dict(poly_deg=2, fix_at_yaxis=False, y_intercept=0.3)

def test_preview_on_class():
    # Called on the class, 'preview' behaves like a classmethod and starts at the default parameters
    # (without any warning). Called on an instance, it starts at the parameters of the instance.
    import warnings

    from cait.versatile import TFPoly, TPRPoly
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        inputs, _ = _first_widgets_and_fit(TPRPoly.preview(TEST_TS, TEST_TPH[0], backend="plotly"))
        assert inputs["poly_order"].value == TPRPoly._PREVIEW_INPUTS["poly_order"]["default"]

        inputs, _ = _first_widgets_and_fit(TFPoly.preview(TEST_TPAS, np.sqrt(TEST_TPAS), backend="plotly"))
        assert inputs["poly_deg"].value == TFPoly._PREVIEW_INPUTS["poly_deg"]["default"]

def test_tpr_is_aggregation():
    # TestpulseResponse objects delegate to aggregations ...
    from cait.versatile import (AggCubicSpline, AggPoly, Stability,
                                TPRCubicSpline, TPRPoly)
    x, y = TEST_TS, TEST_TPH[0]
    assert np.allclose(TPRPoly(poly_order=2).prepare(x, y)(TEST_EVAL_TS),
                       AggPoly(poly_order=2).prepare(x, y)(TEST_EVAL_TS))
    assert np.allclose(TPRCubicSpline(kernel_length=0.1).prepare(x, y)(TEST_EVAL_TS),
                       AggCubicSpline(kernel_length=0.1).prepare(x, y)(TEST_EVAL_TS))

    # ... and can be used wherever aggregations are accepted
    stability = Stability(x, y, "sigma", TPRPoly(), (-3, 3))
    assert stability.flag.shape == x.shape

def test_tpr_copies_are_independent():
    # EnergyCalibration prepares shallow copies of one TestpulseResponse object for
    # every TPA. The copies must not share their prepared state.
    import copy

    from cait.versatile import TPRCubicSpline, TPRPoly
    for tpr in [TPRPoly(), TPRCubicSpline()]:
        first = copy.copy(tpr).prepare(TEST_TS, TEST_TPH[0])
        second = copy.copy(tpr).prepare(TEST_TS, TEST_TPH[3])
        assert not np.allclose(first(TEST_EVAL_TS), second(TEST_EVAL_TS))
        with pytest.raises(RuntimeError):
            tpr(TEST_EVAL_TS)

def test_tpr_cubic_spline_edges_and_duplicates():
    from cait.versatile import TPRCubicSpline
    x = np.linspace(0, 10, 50)
    y = 10 + np.sin(x)

    # Constant outside of the data range (instead of extrapolating)
    tpr = TPRCubicSpline(kernel_length=1, param_scale=1).prepare(x, y)
    assert tpr(-5) == tpr(0) and tpr(15) == tpr(10)

    # Without smoothing, the spline goes through the testpulses
    assert np.allclose(TPRCubicSpline(kernel_length=0, param_scale=1).prepare(x, y)(x), y)

    # Duplicate x-values are averaged (instead of raising an error)
    x_dup, y_dup = np.append(x, x[10]), np.append(y, y[10] + 1)
    tpr_dup = TPRCubicSpline(kernel_length=0, param_scale=1).prepare(x_dup, y_dup)
    assert np.isclose(tpr_dup(x[10]), y[10] + 0.5)

def test_tpr_outliers_unsorted_input():
    # Outlier detection works on the data ordered in x, i.e. it does not depend
    # on the order of the input
    from cait.versatile import TPRPoly
    x = np.arange(12.)
    y = np.array([1, 1, 1, 1, 2, 1, 0, 100, 2, 1, 1, 1.])
    inds = np.random.default_rng(SEED).permutation(12)
    with pytest.warns(UserWarning, match="outlier"):
        tpr_sorted = TPRPoly(poly_order=0, remove_outliers=True).prepare(x, y)
    with pytest.warns(UserWarning, match="outlier"):
        tpr_unsorted = TPRPoly(poly_order=0, remove_outliers=True).prepare(x[inds], y[inds])
    assert np.isclose(tpr_unsorted(0), tpr_sorted(0))
    # The outlier is removed
    assert tpr_sorted(0) < 2

