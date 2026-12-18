from abc import ABC, abstractmethod
from numbers import Integral

import numba
import numpy as np
import scipy as sp
from ipywidgets import widgets

from ...serialize import SerializingMixin
from ..plot import Viewer
from .helper import (gauss_smoothing, preview_method,
                     widgets_from_preview_inputs)


##########################################
############ HELPER FUNCTIONS ############
##########################################
def _sanitize_inputs_prepare(x: np.ndarray, y: np.ndarray):
    """
    Validate and standardize the data passed to :func:`Aggregation.prepare`.

    Converts ``x`` and ``y`` to 1-d float arrays and returns them sorted by ``x``. Raises a ``ValueError`` if they are not 1-d, if their shapes differ, if they are empty, or if they contain non-finite values.

    :param x: Independent variable (usually (microsecond) timestamps).
    :type x: array-like, shape (N,)
    :param y: Values to aggregate.
    :type y: array-like, shape (N,)

    :return: Sorted ``x`` and correspondingly ordered ``y``.
    :rtype: Tuple[np.ndarray, np.ndarray], shapes (N,) and (N,)
    """
    orig_shape_x, orig_shape_y = np.shape(x), np.shape(y)
    x = np.atleast_1d(x).astype(float)
    y = np.atleast_1d(y).astype(float)

    if not np.ndim(x)==1:
        raise ValueError(f"Array 'x' has to be 1d. Got shape {orig_shape_x}.")
    if not np.ndim(y)==1:
        raise ValueError(f"Array 'y' has to be 1d. Got shape {orig_shape_y}.")
    if x.shape != y.shape:
        raise ValueError(f"Arrays 'x' and 'y' have to have same shape. Got shapes {orig_shape_x} and {orig_shape_y}.")
    if x.size == 0:
        raise ValueError("Arrays 'x' and 'y' must not be empty.")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Arrays 'x' and 'y' must only contain finite values (no NaN or inf).")

    # Stable sort, such that the order of data points with identical x is kept
    sort_inds = np.argsort(x, kind="stable")

    return x[sort_inds], y[sort_inds]

def _sanitize_inputs_call(x: np.ndarray):
    """
    Validate and standardize the x-values passed to :func:`Aggregation.__call__`.

    Converts ``x`` to a 1-d float array and raises a ``ValueError`` if it is not (at most) 1-d. Scalars are converted to arrays of shape (1,); the caller is responsible for reshaping the output to ``np.shape(x)``.

    :param x: Independent variable at which to evaluate the aggregate.
    :type x: array-like, shape (N,) or scalar

    :return: ``x`` as 1-d float array.
    :rtype: np.ndarray, shape (N,)
    """
    orig_shape_x = np.shape(x)
    x = np.atleast_1d(x).astype(float)

    if not np.ndim(x)==1:
        raise ValueError(f"Array 'x' has to be 1d. Got shape {orig_shape_x}.")

    return x

@numba.njit(parallel=True)
def _sliding_median(y: np.ndarray, starts: np.ndarray, stops: np.ndarray):
    """Median of ``y[starts[i]:stops[i]]`` for every i (windows must be non-empty)."""
    out = np.empty(starts.shape[0])
    for i in numba.prange(starts.shape[0]):
        out[i] = np.median(y[starts[i]:stops[i]])
    return out

##########################################
########## ABSTRACT BASE CLASS ###########
##########################################
class Aggregation(SerializingMixin, ABC):
    """
    Abstract object describing how y-values (e.g. control pulse heights) are aggregated over x-values (usually time), i.e. the trend of y over x (e.g. a sliding median or a polynomial drift).

    Aggregations are used as building blocks by :class:`~cait.versatile.Stability`, which compares the y-values to their aggregate to find instable x-intervals.

    To add a specific aggregation, the following things need to be implemented:

    - :func:`Aggregation.__init__`: Initialize the object with the parameters that it needs (e.g. polynomial order, window size) and call the constructor of the super class with those arguments.
    - :func:`Aggregation.prepare`: Takes 1-d arrays of x-values and corresponding y-values and pre-calculates the aggregate. This method must return the object itself again. Must perform input shape validation and raise a ``ValueError`` in case of a shape mismatch (you can use the function ``_sanitize_inputs_prepare`` to perform those checks).
    - :func:`Aggregation.__call__`: Takes a 1-d array of x-values and evaluates the aggregate (which was pre-calculated in :func:`Aggregation.prepare`) at these values. Must perform input shape validation and raise a ``ValueError`` in case of a shape mismatch (you can use the function ``_sanitize_inputs_call`` to perform those checks).
    - If the class attribute ``_PREVIEW_INPUTS`` is defined, it is used to interactively change the arguments passed to ``__init__`` in the preview methods (here and in :class:`~cait.versatile.Stability`). It follows the same structure as in :class:`~cait.versatile.analysisobjects.testpulseresponse.TestpulseResponse`. All field names in ``_PREVIEW_INPUTS`` must be input arguments to ``__init__``.

    **Example:**

    .. code-block:: python

        import numpy as np
        import scipy as sp
        import cait.versatile as vai

        start_us = 1426321613000000
        ts = np.sort(sp.stats.randint.rvs(low=start_us, high=start_us+3*1e6*3600, size=1000))
        cp_phs = sp.stats.norm.rvs(loc=1.3, scale=0.05, size=len(ts))

        # Instantiate the object (this does not yet do any calculation).
        agg = vai.AggSlidingMedian(window=0.5)

        # Calculate the aggregate (done only once; afterwards, the object
        # can be evaluated as often as you like).
        agg.prepare(ts, cp_phs)

        # Evaluate the aggregate at the data points (or anywhere else).
        trend = agg(ts)

        # Every Aggregation can be plotted to interactively try out
        # different configuration parameters. The widgets start at the
        # parameters the object was created with, and parameters without
        # a widget (e.g. 'param_scale') are kept:
        agg.preview(ts, cp_phs)

        # Called on the class, the widgets start at the default parameters:
        vai.AggSlidingMedian.preview(ts, cp_phs)

    .. automethod:: __call__
    """
    # Names of the plotted traces (also used by Stability, which re-uses the plot building blocks below)
    _PLOT_NAME_DATA = "Data"
    _PLOT_NAME_STABLE = "Stable"
    _PLOT_NAME_INSTABLE = "Instable"
    _PLOT_NAME_AGGREGATE = "Aggregate"

    _PREVIEW_INPUTS = {}
    #{
    #    "arg1": {"dtype": bool, "default": False}, # Results in Checkbox
    #    "arg2": {"dtype": float, "default": 3.0, "domain": (1.0, 5.0)}, # Results in Slider
    #    "arg3": {"dtype": int, "default": 1, "domain": (0, 4)} # Results in Dropdown
    #}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __repr__(self):
        return f"{self.__class__.__name__}({', '.join([f'{k}={v}' for k, v in self._init_kwargs.items()])})"

    @abstractmethod
    def prepare(self, x: np.ndarray, y: np.ndarray):
        """
        Pre-calculate the aggregate of ``y`` over ``x``.

        :param x: Independent variable (usually (microsecond) timestamps).
        :type x: np.ndarray, shape (N,)
        :param y: Values to aggregate (e.g. control pulse heights).
        :type y: np.ndarray, shape (N,)

        :return: This instance.
        :rtype: Aggregation
        """
        ...

    @abstractmethod
    def __call__(self, x: np.ndarray):
        """
        Evaluate the aggregate at given x-values (usually timestamps).

        To use this method, :func:`Aggregation.prepare` has to be called beforehand.

        :param x: Independent variable at which to evaluate the aggregate (usually (microsecond) timestamps).
        :type x: np.ndarray, shape (N,)

        :return: The aggregated y-values at ``x``.
        :rtype: np.ndarray, same shape as x
        """
        ...

    @classmethod
    def _get_data_plot_dict(cls,
                            x: np.ndarray,
                            y: np.ndarray,
                            flag: np.ndarray = None,
                            downsample_factor: int = 1):
        """
        Return the scatter part of a :class:`~cait.versatile.plot.viewer.Viewer` data dictionary for the data points ``(x, y)``.

        If ``flag`` is None, all points form a single scatter (``"Data"``). Otherwise, they are split into ``"Stable"`` (``flag`` is True) and ``"Instable"`` (``flag`` is False) scatters, which the viewer draws in different colours. Both scatters are always present (possibly empty) such that later updates of the plot replace them consistently. This is used by :class:`~cait.versatile.Stability` to show good and bad data points.

        :param x: Independent variable (usually (microsecond) timestamps).
        :type x: np.ndarray, shape (N,)
        :param y: Values to aggregate (e.g. control pulse heights).
        :type y: np.ndarray, shape (N,)
        :param flag: Optional flag of good data points, in the same order as ``x``. Defaults to None.
        :type flag: np.ndarray of bool, shape (N,), optional
        :param downsample_factor: Only plot every ``downsample_factor``-th point. Defaults to 1, i.e. no downsampling.
        :type downsample_factor: int, optional

        :return: Data dictionary of the form ``{"scatter": {name: [x, y], ...}}``.
        :rtype: dict
        """
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        if x.shape != y.shape:
            raise ValueError(f"Arrays 'x' and 'y' have to have same shape. Got shapes {x.shape} and {y.shape}.")
        if isinstance(downsample_factor, bool) or not isinstance(downsample_factor, Integral) or downsample_factor < 1:
            raise ValueError(f"Input argument 'downsample_factor' has to be a positive integer. Not {downsample_factor}.")

        if flag is None:
            return {"scatter": {cls._PLOT_NAME_DATA: [x[::downsample_factor], y[::downsample_factor]]}}

        flag = np.atleast_1d(flag)
        if flag.dtype != bool:
            raise TypeError(f"Array 'flag' has to be boolean. Got dtype {flag.dtype}.")
        if flag.shape != x.shape:
            raise ValueError(f"Array 'flag' has to have the same shape as 'x'. Got shapes {flag.shape} and {x.shape}.")

        x, y, flag = x[::downsample_factor], y[::downsample_factor], flag[::downsample_factor]

        return {
            "scatter": {
                cls._PLOT_NAME_STABLE: [x[flag], y[flag]],
                cls._PLOT_NAME_INSTABLE: [x[~flag], y[~flag]],
            }
        }

    def _get_aggregate_plot_dict(self, x_grid: np.ndarray):
        """
        Return the line part of a :class:`~cait.versatile.plot.viewer.Viewer` data dictionary for the aggregate evaluated at ``x_grid``. :func:`Aggregation.prepare` has to be called beforehand.

        :param x_grid: x-values at which to evaluate and plot the aggregate.
        :type x_grid: np.ndarray, shape (M,)

        :return: Data dictionary of the form ``{"line": {"Aggregate": [x_grid, aggregate]}}``.
        :rtype: dict
        """
        return {"line": {self._PLOT_NAME_AGGREGATE: [x_grid, self(x_grid)]}}

    @preview_method
    def preview(self,
                x: np.ndarray,
                y: np.ndarray,
                n_grid_points: int = 1000,
                downsample_factor: int = 1,
                **viewer_kwargs):
        """
        Plot the data defined by ``(x, y)`` and interactively preview the aggregate for different values of the parameters in ``_PREVIEW_INPUTS``. Only the plotly backend is supported.

        The widgets start at the parameters this object was created with. Parameters which have no widget (e.g. ``param_scale``) keep the values this object was created with. This object itself is not modified (and does not have to be prepared). Can also be called on the class (e.g. ``vai.AggSlidingMedian.preview(...)``), in which case the widgets start at the default parameters.

        :param x: Independent variable (usually (microsecond) timestamps).
        :type x: np.ndarray, shape (N,)
        :param y: Values to aggregate (e.g. control pulse heights).
        :type y: np.ndarray, shape (N,)
        :param n_grid_points: Number of points used for plotting the aggregate. Defaults to 1000.
        :type n_grid_points: int, optional
        :param downsample_factor: Only plot every ``downsample_factor``-th data point (the aggregate is always calculated from all data points). Defaults to 1, i.e. no downsampling.
        :type downsample_factor: int, optional
        :param viewer_kwargs: Additional keyword arguments for :class:`cait.versatile.plot.viewer.Viewer`.
        :type viewer_kwargs: Any

        :return: Widget containing the input widgets and the plot.
        :rtype: ipywidgets.VBox
        """
        if "backend" in viewer_kwargs.keys() and viewer_kwargs["backend"] != "plotly":
            raise NotImplementedError(f"Backend '{viewer_kwargs['backend']}' is currently not supported. Please use 'plotly'.")
        viewer_kwargs["backend"] = "plotly"
        if "xlabel" not in viewer_kwargs.keys():
            viewer_kwargs["xlabel"] = "x"
        if "ylabel" not in viewer_kwargs.keys():
            viewer_kwargs["ylabel"] = "y"

        # Validate the data once (this also sorts it, which does not matter for the plot)
        x, y = _sanitize_inputs_prepare(x, y)
        x_grid = np.linspace(np.min(x), np.max(x), n_grid_points)

        # Draw the data points once (they will not be redrawn when parameters change)
        viewer = Viewer(**viewer_kwargs)
        viewer.plot(self._get_data_plot_dict(x, y, downsample_factor=downsample_factor))

        # Widgets start at the values this object was initialized with
        inputs = widgets_from_preview_inputs(self._PREVIEW_INPUTS, self._init_kwargs)

        def _on_value_change(*args_not_used, **kwargs_not_used):
            # Start from all arguments of this object (such that arguments without
            # widgets, e.g. 'param_scale', are kept) and overwrite those with widgets.
            new_kwargs = dict(self._init_kwargs)
            new_kwargs.update({k: v.value for k, v in inputs.items()})
            # Only the aggregate line is redrawn
            new_obj = self.__class__(**new_kwargs).prepare(x, y)
            viewer.plot(new_obj._get_aggregate_plot_dict(x_grid))

        for i in inputs.values():
            i.observe(_on_value_change, "value")

        # Run once to calculate the aggregate for the initial arguments
        _on_value_change()

        return widgets.VBox(
            [
                widgets.HBox(list(inputs.values())),
                widgets.HBox([viewer.get_figure()])
            ]
        )

##########################################
############# CHILD CLASSES ##############
##########################################
class AggZero(Aggregation):
    """
    Constant zero aggregate, i.e. no trend at all. Residuals with respect to this aggregate are the y-values themselves.

    This is what :class:`~cait.versatile.Stability` uses when ``aggregation=None``, such that e.g. ``cut_method='fixed'`` applies absolute lower/upper bounds to the y-values (as in the legacy stability cuts). You do not have to use it directly.

    For a general description on how to use it, see :class:`cait.versatile.analysisobjects.aggregation.Aggregation`.
    """
    def __init__(self):
        super().__init__()

    def prepare(self, x: np.ndarray, y: np.ndarray):
        # Nothing to pre-calculate for a constant zero trend (but inputs are still validated).
        _sanitize_inputs_prepare(x, y)
        return self

    def __call__(self, x: np.ndarray):
        return np.reshape(
            np.zeros_like(_sanitize_inputs_call(x)),
            np.shape(x),
        )

class AggMedian(Aggregation):
    """
    Aggregate y-values (globally) by their median, i.e. a constant trend over x. This reproduces the classic stability cut, which compares all values to one global reference. The median (rather than the mean) is used because it is robust against outliers.

    For a general description on how to use it, see :class:`cait.versatile.analysisobjects.aggregation.Aggregation`.
    """
    def __init__(self):
        super().__init__()
        self._median = None

    def prepare(self, x: np.ndarray, y: np.ndarray):
        x, y = _sanitize_inputs_prepare(x, y)
        self._median = np.median(y)
        return self

    def __call__(self, x: np.ndarray):
        if self._median is None:
            raise RuntimeError("Need to run prepare first.")

        return np.reshape(
            np.full_like(_sanitize_inputs_call(x), self._median),
            np.shape(x),
        )

class AggSlidingMedian(Aggregation):
    """
    Aggregate y-values by a sliding median over x.

    For every data point, the median of all y-values whose x-values lie within ``window/2`` (inclusive) of the data point's x-value is calculated. Between data points, the aggregate is linearly interpolated. Outside the range of the data, it is held constant at the value of the first/last data point.

    The window can be specified in units different from the x-units using the ``param_scale`` argument. I.e. if the x-values are microsecond timestamps but you want to specify the window in hours, you can set ``param_scale=1e-6/3600`` which converts microseconds to hours.

    :param window: Full width of the sliding window. Units of ``window`` are determined by ``param_scale``. Defaults to 0.5, i.e. with ``param_scale=1e-6/3600``, this corresponds to half an hour.
    :type window: float, optional
    :param param_scale: Conversion factor between the argument ``window`` and the units of the input x-values. Defaults to ``1e-6/3600`` (microseconds to hours).
    :type param_scale: float, optional

    For a general description on how to use it, see :class:`cait.versatile.analysisobjects.aggregation.Aggregation`.
    """
    _PREVIEW_INPUTS = {
        "window": {"dtype": float, "default": 0.5, "domain": (0.01, 5)},
    }
    def __init__(self, window: float = 0.5, param_scale: float = 1e-6/3600):
        super().__init__(window=window, param_scale=param_scale)

        if not window > 0:
            raise ValueError(f"Input argument 'window' has to be positive. Not {window}.")
        if not param_scale > 0:
            raise ValueError(f"Input argument 'param_scale' has to be positive. Not {param_scale}.")

        self._window = window
        self._param_scale = param_scale
        self._x, self._medians = None, None

    def prepare(self, x: np.ndarray, y: np.ndarray):
        x, y = _sanitize_inputs_prepare(x, y)

        # Half of the window in units of x (e.g. hours -> microseconds)
        half_window = self._window/2/self._param_scale

        # Since x is sorted, the window around each point is a contiguous slice
        # y[starts[i]:stops[i]]. It always contains the point itself, i.e. it is non-empty.
        starts = np.searchsorted(x, x - half_window, side="left")
        stops = np.searchsorted(x, x + half_window, side="right")

        self._x = x
        self._medians = _sliding_median(y, starts, stops)

        return self

    def __call__(self, x: np.ndarray):
        if self._medians is None:
            raise RuntimeError("Need to run prepare first.")

        # Linear interpolation between data points, constant beyond the first/last one.
        # Data points with identical x have identical windows (hence identical medians),
        # so duplicates in self._x are unambiguous.
        return np.reshape(
            np.interp(_sanitize_inputs_call(x), self._x, self._medians),
            np.shape(x),
        )

class AggCubicSpline(Aggregation):
    """
    Aggregate y-values by a cubic spline through Gaussian-smoothed data. This is the :class:`~cait.versatile.analysisobjects.aggregation.Aggregation` equivalent of :class:`vai.TPRCubicSpline <cait.versatile.TPRCubicSpline>` (and uses the same smoothing).

    First, the y-values are smoothed with a Gaussian kernel (of standard deviation ``kernel_length``) over x. Then, a cubic spline is interpolated through the smoothed values. Data points with identical x-values are averaged before smoothing (a spline needs distinct nodes). Outside the range of the data, the aggregate is held constant at the value of the first/last data point (instead of extrapolating the cubic polynomials).

    Compared to :class:`vai.AggSlidingMedian <cait.versatile.AggSlidingMedian>`, the aggregate is smooth, but less robust against outliers (the Gaussian smoothing is a weighted mean).

    The kernel length can be specified in units different from the x-units using the ``param_scale`` argument. I.e. if the x-values are microsecond timestamps but you want to specify the kernel length in hours, you can set ``param_scale=1e-6/3600`` which converts microseconds to hours.

    :param kernel_length: Size of the Gaussian smoothing (1 sigma of the distribution). Units of ``kernel_length`` are determined by ``param_scale``. If 0, no smoothing is performed, i.e. the spline goes through all (averaged) data points. Notice that this is not useful in :class:`vai.Stability <cait.versatile.Stability>` (the residuals would all be zero). Defaults to 0.5, i.e. with ``param_scale=1e-6/3600``, this corresponds to half an hour.
    :type kernel_length: float, optional
    :param param_scale: Conversion factor between the argument ``kernel_length`` and the units of the input x-values. Defaults to ``1e-6/3600`` (microseconds to hours).
    :type param_scale: float, optional

    For a general description on how to use it, see :class:`cait.versatile.analysisobjects.aggregation.Aggregation`.
    """
    _PREVIEW_INPUTS = {
        "kernel_length": {"dtype": float, "default": 0.5, "domain": (0, 3)},
    }
    def __init__(self, kernel_length: float = 0.5, param_scale: float = 1e-6/3600):
        super().__init__(kernel_length=kernel_length, param_scale=param_scale)

        if not kernel_length >= 0:
            raise ValueError(f"Input argument 'kernel_length' has to be non-negative. Not {kernel_length}.")
        if not param_scale > 0:
            raise ValueError(f"Input argument 'param_scale' has to be positive. Not {param_scale}.")

        self._kernel_length = kernel_length
        self._param_scale = param_scale
        self._spline, self._constant = None, None

    def prepare(self, x: np.ndarray, y: np.ndarray):
        x, y = _sanitize_inputs_prepare(x, y)

        # Average data points with identical x-values (x is sorted, so 'unique' keeps the order)
        x, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        y = np.bincount(inverse, weights=y)/counts

        self._x_min, self._x_max = x[0], x[-1]

        # A single (distinct) data point: constant aggregate (no spline possible).
        # Stored as a number (not as a lambda), so the object stays picklable.
        if x.size == 1:
            self._spline, self._constant = None, y[0]
            return self

        # Gaussian smoothing in units of 'kernel_length' (shifted for numerical precision)
        if self._kernel_length > 0:
            y = gauss_smoothing((x - self._x_min)*self._param_scale, y, self._kernel_length)
        self._spline, self._constant = sp.interpolate.CubicSpline(x, y, extrapolate=False), None

        return self

    def __call__(self, x: np.ndarray):
        if self._spline is None and self._constant is None:
            raise RuntimeError("Need to run prepare first.")

        in_shape = np.shape(x)
        x = _sanitize_inputs_call(x)
        if self._spline is None:
            return np.reshape(np.full_like(x, self._constant), in_shape)

        # Constant beyond the first/last data point
        return np.reshape(
            self._spline(np.clip(x, self._x_min, self._x_max)),
            in_shape,
        )

class AggPoly(Aggregation):
    """
    Aggregate y-values (globally) by a polynomial drift over x, fitted with least squares. Outside the range of the data, the polynomial is extrapolated.

    :param poly_order: Order of the polynomial. Defaults to 1 (i.e. a linear drift).
    :type poly_order: int, optional

    For a general description on how to use it, see :class:`cait.versatile.analysisobjects.aggregation.Aggregation`.
    """
    _PREVIEW_INPUTS = {
        "poly_order": {"dtype": int, "default": 1, "domain": (0, 4)},
    }
    def __init__(self, poly_order: int = 1):
        super().__init__(poly_order=poly_order)

        if isinstance(poly_order, bool) or not isinstance(poly_order, Integral) or poly_order < 0:
            raise ValueError(f"Input argument 'poly_order' has to be a non-negative integer. Not {poly_order}.")

        self._poly_order = int(poly_order)
        self._poly = None

    def prepare(self, x: np.ndarray, y: np.ndarray):
        x, y = _sanitize_inputs_prepare(x, y)

        if np.unique(x).size <= self._poly_order:
            raise ValueError(f"A polynomial of order {self._poly_order} needs at least {self._poly_order+1} distinct x-values. Got {np.unique(x).size}.")

        # Rescale x to (0, 1) to improve the numerical stability of the fit
        # (microsecond timestamps are of order 1e15). Offset and range are stored
        # as plain numbers (not as a lambda), so the object stays picklable for
        # multiprocessing.
        self._x_offset = np.min(x)
        self._x_range = np.max(x) - np.min(x) if np.max(x) > np.min(x) else 1.0
        self._poly = np.polynomial.Polynomial.fit(
            (x - self._x_offset)/self._x_range,
            y,
            deg=self._poly_order,
            domain=[0, 1],
            window=[0, 1],
        )

        return self

    def __call__(self, x: np.ndarray):
        if self._poly is None:
            raise RuntimeError("Need to run prepare first.")

        return np.reshape(
            self._poly((_sanitize_inputs_call(x) - self._x_offset)/self._x_range),
            np.shape(x),
        )
