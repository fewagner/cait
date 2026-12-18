import warnings
from abc import abstractmethod

import numpy as np
import scipy as sp

from .aggregation import AggCubicSpline, Aggregation, AggPoly
from .aggregation import \
    _sanitize_inputs_prepare as _sanitize_inputs_prepare_aggregation
from .helper import preview_method


##########################################
############ HELPER FUNCTIONS ############
##########################################
def _check_npoints_and_outliers(phs: np.ndarray):
    """Check if data contains 5-sigma outliers or less than 10 datapoints and issue warnings accordingly. Return flag of outliers, i.e. True means outlier."""
    outlier_flag = np.zeros(phs.shape, dtype=bool)
    
    if np.size(phs) < 10:
        warnings.warn(f"You attempt to construct a TestpulseResponse with only {np.size(phs)} phs-points. This might result in an unreliable calibration. Make sure that your cuts didn't remove a substential number of testpulses.", category=UserWarning)
        
    if np.size(phs) > 10:
        # Normalize inputs:
        # Median filter removes trend, differences should detect spikes
        diffs = np.diff(phs - sp.signal.medfilt(phs, 9))
        # Get median and +-1 sigma of the diffs distribution
        qs = np.quantile(diffs, sp.stats.norm.cdf(np.array([-1., 0., 1.])))
        
        # Scale the diffs distribution to a standard normal distribution
        std_gauss = diffs - qs[1]
        std_gauss[diffs>qs[1]] /= qs[2] - qs[1]
        std_gauss[diffs<qs[1]] /= qs[1] - qs[0]

        outside_flag = np.abs(std_gauss) > 5
        n_outside = np.sum(outside_flag)

        if n_outside > 0:
            warnings.warn(f"There are {n_outside} outliers in the phs-points that you use to construct the TestpulseResponse. This might heavily impact the reliability of your calibration. Make sure that your cuts remove outliers BEFORE constructing the TestpulseResponse. Alternatively, you can set 'remove_outliers=True', although this is NOT RECOMMENDED because ideally, testpulses are cleaned BEFOREHAND.", category=UserWarning)
            
        outlier_flag[1:] = outside_flag
    
    return outlier_flag

def _sanitize_inputs_prepare(x: np.ndarray, tp_phs: np.ndarray, remove_outliers: bool = False):
    """
    Validate and standardize the data passed to :func:`TestpulseResponse.prepare`: performs the checks of :class:`~cait.versatile.analysisobjects.aggregation.Aggregation` (shapes, empty or non-finite inputs; data is sorted by ``x``), warns about outliers and too few data points, and optionally removes outliers.

    :param x: Independent variable (usually (microsecond) timestamps).
    :type x: array-like, shape (N,)
    :param tp_phs: Testpulse heights.
    :type tp_phs: array-like, shape (N,)
    :param remove_outliers: If True, outliers are removed. Defaults to False.
    :type remove_outliers: bool, optional

    :return: Sorted ``x`` and correspondingly ordered ``tp_phs`` (without outliers if ``remove_outliers=True``).
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    x, tp_phs = _sanitize_inputs_prepare_aggregation(x, tp_phs)

    # Outlier detection relies on the data being ordered in x (which it is now)
    outlier_flag = _check_npoints_and_outliers(tp_phs)

    if remove_outliers:
        x, tp_phs = x[~outlier_flag], tp_phs[~outlier_flag]
        n_outliers = np.sum(outlier_flag)
        if n_outliers > 0:
            warnings.warn(f"{n_outliers} outlier(s) were automatically removed for TestpulseResponse. Remaining datapoints: {np.size(tp_phs)}", category=UserWarning)

    return x, tp_phs

##########################################
########## ABSTRACT BASE CLASS ###########
##########################################
class TestpulseResponse(Aggregation):
    """
    Abstract object describing the height of testpulses over x (usually time) for a single testpulse amplitude (TPA).

    A TestpulseResponse is an :class:`~cait.versatile.analysisobjects.aggregation.Aggregation` (of testpulse heights over x) which additionally warns about outliers and too few data points, and can remove outliers. The model itself is described by an aggregation (e.g. :class:`TPRPoly` uses :class:`vai.AggPoly <cait.versatile.AggPoly>`). Consequently, TestpulseResponse objects can also be used wherever aggregations are accepted (e.g. in :class:`vai.Stability <cait.versatile.Stability>`).

    :param remove_outliers: If True, pulse heights that deviate more than 5 sigma from the pulse heights trend will be removed. Note that we always recommend to REMOVE OUTLIERS MANUALLY before even starting the calibration! Defaults to False.
    :type remove_outliers: bool, optional

    To add a specific model (e.g. piecewise cubic splines or polynomials), the following things need to be implemented:

    - :func:`TestpulseResponse.__init__`: Initialize the object with parameters that it needs (e.g. polynomial order) and call the constructor of the super class with those arguments.
    - :func:`TestpulseResponse._get_aggregation`: Return a new (unprepared) :class:`~cait.versatile.analysisobjects.aggregation.Aggregation` which describes the model, built from the parameters of the object. :func:`TestpulseResponse.prepare` validates the data (and handles outliers) and then prepares this aggregation, and :func:`TestpulseResponse.__call__` evaluates it. If no suitable aggregation exists, implement it as an aggregation first (such that it can be used elsewhere, too).
    - If the class attribute ``_PREVIEW_INPUTS`` is defined, it will be used for interactively changing the arguments passed to ``__init__`` in the preview methods. See :class:`~cait.versatile.analysisobjects.aggregation.Aggregation` for how they must be structured. You can only allow a subset of the input arguments to be varied, but all field names in ``_PREVIEW_INPUTS`` must be input arguments to ``__init__``.

    The usage of this class is demonstrated below for the specific implementation of :class:`TPRPoly`. See the docstrings of the child classes for more information on the specific behavior.

    **Example:**

    .. code-block:: python

        import numpy as np
        import scipy as sp
        import cait.versatile as vai

        start_us = 1426321613000000
        ts = np.sort(sp.stats.randint.rvs(low=start_us, high=start_us+3*1e6*3600, size=1000))
        tp_phs = sp.stats.norm.rvs(loc=1.3, scale=0.05, size=len(ts))

        selected_times = np.linspace(start_us, start_us+10000, 100)

        # Instantiate the object (this does not yet do any fitting).
        tpr = vai.TPRPoly()

        # Calculate the fit (this is done only once. Afterwards, the
        # object can be used for as many evaluations as you like).
        tpr.prepare(ts, tp_phs)

        # Get testpulse pulse heights at selected values
        tph_at_selected_times = tpr(selected_times)

        # Every TestpulseResponse object can be plotted to interactively
        # try out different configuration parameters (even before instantiating):
        vai.TPRPoly.preview(ts, tp_phs)

    .. automethod:: __call__
    """
    # Names of the plotted traces
    _PLOT_NAME_DATA = "Testpulses"
    _PLOT_NAME_AGGREGATE = "Fit"

    def __init__(self, remove_outliers: bool = False, **kwargs):
        super().__init__(remove_outliers=remove_outliers, **kwargs)
        self._aggregation = None

    @abstractmethod
    def _get_aggregation(self):
        """
        Return a new (unprepared) aggregation which describes the model, built from the parameters of this object. A new object is needed for every call of :func:`TestpulseResponse.prepare`, because (shallow) copies of a TestpulseResponse must not share a prepared aggregation (see e.g. :class:`vai.EnergyCalibration <cait.versatile.EnergyCalibration>`).

        :return: The aggregation.
        :rtype: Aggregation
        """
        ...

    def prepare(self, x: np.ndarray, tp_phs: np.ndarray):
        """
        Precalculate the fit over x (usually time) given x-values (usually testpulse timestamps) and testpulse heights.

        It is the caller's responsibility to only pass values corresponding to a single testpulse amplitude (TPA), AND that this data has been cleaned from outliers.

        :param x: Independent variable of testpulses for the calibration (usually (microsecond) timestamps).
        :type x: np.ndarray, shape (N,)
        :param tp_phs: Pulse heights of testpulses used for the calibration.
        :type tp_phs: np.ndarray, shape (N,)

        :return: This instance.
        :rtype: TestpulseResponse
        """
        x, tp_phs = _sanitize_inputs_prepare(x, tp_phs, self._init_kwargs["remove_outliers"])
        self._aggregation = self._get_aggregation().prepare(x, tp_phs)

        return self

    def __call__(self, x: np.ndarray):
        """
        Return predicted testpulse heights for given x (usually timestamps).

        To use this method, :func:`TestpulseResponse.prepare` has to be called beforehand.

        :param x: Independent variable for where to evaluate the testpulse heights (usually (microsecond) timestamps).
        :type x: np.ndarray, shape (N,)

        :return: Predicted testpulse heights at given x-values.
        :rtype: np.ndarray, same shape as x
        """
        if self._aggregation is None:
            raise RuntimeError("Need to run prepare first.")

        return self._aggregation(x)

    @preview_method
    def preview(self,
                x: np.ndarray,
                tp_phs: np.ndarray,
                n_grid_points: int = 1000,
                downsample_factor: int = 1,
                **viewer_kwargs):
        """
        Plot the testpulses defined by ``(x, tp_phs)`` and preview the fit result. Only the plotly backend is supported.

        The widgets start at the parameters this object was created with, and parameters without a widget keep the values this object was created with. This object itself is not modified. Can also be called on the class (e.g. ``vai.TPRPoly.preview(...)``), in which case the widgets start at the default parameters.

        :param x: Independent variable of testpulses used for the calibration (usually (microsecond) timestamps).
        :type x: np.ndarray, shape (K,)
        :param tp_phs: Pulse heights of testpulses used for the calibration.
        :type tp_phs: np.ndarray, shape (K,)
        :param n_grid_points: Number of points used for plotting the fit. Defaults to 1000.
        :type n_grid_points: int, optional
        :param downsample_factor: Only plot every ``downsample_factor``-th testpulse (the fit is always calculated from all testpulses). Defaults to 1, i.e. no downsampling.
        :type downsample_factor: int, optional
        :param viewer_kwargs: Additional keyword arguments for :class:`cait.versatile.plot.viewer.Viewer`.
        :type viewer_kwargs: Any

        :return: Widget containing the input widgets and the plot.
        :rtype: ipywidgets.VBox
        """
        if "ylabel" not in viewer_kwargs.keys():
            viewer_kwargs["ylabel"] = "Testpulse Pulse Height"

        return super().preview(x, tp_phs, n_grid_points=n_grid_points, downsample_factor=downsample_factor, **viewer_kwargs)

##########################################
############# CHILD CLASSES ##############
##########################################
class TPRUnity(TestpulseResponse):
    """
    Constant testpulse response (the mean of the testpulse heights). Mainly used to validate the automatic tests for all children of :class:`TestpulseResponse`.

    :param kwargs: Additional keyword arguments for :class:`cait.versatile.analysisobjects.testpulseresponse.TestpulseResponse`.
    :type kwargs: Any
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _get_aggregation(self):
        # A least-squares fit of a constant is the mean
        return AggPoly(poly_order=0)

class TPRPoly(TestpulseResponse):
    """
    Fit testpulse heights (globally) with a polynomial (see :class:`vai.AggPoly <cait.versatile.AggPoly>`).

    :param poly_order: Order of the polynomial. Defaults to 1 (i.e. a linear polynomial).
    :type poly_order: int, optional
    :param kwargs: Additional keyword arguments for :class:`cait.versatile.analysisobjects.testpulseresponse.TestpulseResponse`.
    :type kwargs: Any

    This example just demonstrates how the interpolation function looks. For a general description on how to use it, see :class:`cait.versatile.analysisobjects.testpulseresponse.TestpulseResponse`.

    **Example:**

    .. code-block:: python

        import numpy as np
        import scipy as sp
        import cait.versatile as vai

        start_us = 1426321613000000
        ts = np.sort(sp.stats.randint.rvs(low=start_us, high=start_us+3*1e6*3600, size=1000))
        tp_phs = sp.stats.norm.rvs(loc=1.3, scale=0.05, size=len(ts))

        vai.TPRPoly.preview(ts, tp_phs)

    .. image:: media/TPRPolyPreview.png
    """
    _PREVIEW_INPUTS = AggPoly._PREVIEW_INPUTS

    def __init__(self, poly_order: int = 1, **kwargs):
        super().__init__(poly_order=poly_order, **kwargs)
        # Validates the arguments right away
        self._get_aggregation()

    def _get_aggregation(self):
        return AggPoly(poly_order=self._init_kwargs["poly_order"])

class TPRCubicSpline(TestpulseResponse):
    """
    Fit testpulse heights with piecewise cubic polynomials. Optionally, Gaussian data smoothing is available before the spline interpolation is performed (see :class:`vai.AggCubicSpline <cait.versatile.AggCubicSpline>`). Testpulses with identical x-values are averaged, and outside the range of the testpulses, the fit is held constant at the value of the first/last testpulse.

    The smoothing can be specified in units different from the x-units using the ``param_scale`` argument. I.e. if the x values are microsecond timestamps but you want to specify the smoothing width (kernel length) in terms of hours, you can set ``param_scale=1e-6/3600`` which converts microseconds to hours.

    :param kernel_length: Size of the Gaussian smoothing (1 sigma of the distribution). Units of ``kernel_length`` are determined by ``param_scale``. If 0, no smoothing is performed, i.e. the spline goes through all testpulses. Defaults to 0.5, i.e. with ``param_scale=1e-6/3600``, this corresponds to half an hour.
    :type kernel_length: float, optional
    :param param_scale: Conversion factor between the argument ``kernel_length`` and the units of the input x-values. E.g. If the x-values are given in microseconds, but you want to specify the ``kernel_length`` in hours, you can set ``param_scale=1e-6/3600``. Defaults to ``1e-6/3600``.
    :type param_scale: float, optional
    :param kwargs: Additional keyword arguments for :class:`cait.versatile.analysisobjects.testpulseresponse.TestpulseResponse`.
    :type kwargs: Any

    This example just demonstrates how the interpolation function looks. For a general description on how to use it, see :class:`cait.versatile.analysisobjects.testpulseresponse.TestpulseResponse`.

    **Example:**

    .. code-block:: python

        import numpy as np
        import scipy as sp
        import cait.versatile as vai

        start_us = 1426321613000000
        ts = np.sort(sp.stats.randint.rvs(low=start_us, high=start_us+3*1e6*3600, size=1000))
        tp_phs = sp.stats.norm.rvs(loc=1.3, scale=0.05, size=len(ts))

        vai.TPRCubicSpline.preview(ts, tp_phs)

    .. image:: media/TPRCubicSplinePreview.png

    .. versionchanged:: 1.4.0
        Outside the range of the testpulses, the fit is held constant (previously, the cubic polynomials were extrapolated). Testpulses with identical x-values are averaged (previously, a ``ValueError`` was raised). This changes the energy calibration for events before the first/after the last testpulse of a TPA.
    """
    _PREVIEW_INPUTS = AggCubicSpline._PREVIEW_INPUTS

    def __init__(self, kernel_length: float = 0.5, param_scale: float = 1e-6/3600, **kwargs):
        super().__init__(kernel_length=kernel_length, param_scale=param_scale, **kwargs)
        # Validates the arguments right away
        self._get_aggregation()

    def _get_aggregation(self):
        return AggCubicSpline(
            kernel_length=self._init_kwargs["kernel_length"],
            param_scale=self._init_kwargs["param_scale"],
        )
