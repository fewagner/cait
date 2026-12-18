import copy
import json
from typing import Optional, Tuple

import numpy as np
from ipywidgets import widgets

from ...serialize import SerializingMixin
from ..plot import Viewer
from .aggregation import (Aggregation, AggZero, _sanitize_inputs_call,
                          _sanitize_inputs_prepare)
from .helper import widgets_from_preview_inputs

##########################################
############## CUT METHODS ###############
##########################################
# A cut method translates the user's 'bounds' into lower and upper limits for the
# residuals 'y - trend' of the data points. Every cut method has the signature
#
#     cut_method(residuals: np.ndarray, bounds: Tuple[float, float]) -> Tuple[float, float]
#
# and must raise a ValueError for bounds which do not make sense for the method.
# A data point is good if 'lower <= residual <= upper'. Without an aggregation
# (AggZero), the trend is zero and the limits apply to the y-values themselves.
# To add a new method, write such a function and register it in _CUT_METHODS.
# Stability picks it up automatically (validation, preview and plots all use
# this dictionary).

def _cut_fixed(residuals: np.ndarray, bounds: Tuple[float, float]):
    """Limits are the bounds themselves (in units of y)."""
    if not np.all(np.isfinite(bounds)):
        raise ValueError(f"For cut method 'fixed', the bounds have to be finite. Got {bounds}.")
    return float(bounds[0]), float(bounds[1])

def _cut_quantile(residuals: np.ndarray, bounds: Tuple[float, float]):
    """Limits are the ``bounds[0]``- and ``bounds[1]``-quantiles of the residuals (bounds in [0, 1])."""
    if not (0 <= bounds[0] <= 1 and 0 <= bounds[1] <= 1):
        raise ValueError(f"For cut method 'quantile', the bounds have to lie in [0, 1]. Got {bounds}.")
    lower, upper = np.quantile(residuals, bounds)
    return float(lower), float(upper)

def _cut_sigma(residuals: np.ndarray, bounds: Tuple[float, float]):
    """
    Limits are ``median + bounds*sigma`` of the residuals (bounds in units of sigma, e.g. ``(-3, 3)``).

    The standard deviation sigma is estimated robustly from the median absolute deviation (MAD) as ``sigma = 1.4826*MAD``, which is unbiased for normally distributed residuals but (unlike the ordinary standard deviation) hardly affected by the outliers that the cut is supposed to find.
    """
    if not np.all(np.isfinite(bounds)):
        raise ValueError(f"For cut method 'sigma', the bounds have to be finite. Got {bounds}.")
    median = np.median(residuals)
    sigma = 1.4826*np.median(np.abs(residuals - median))
    return float(median + bounds[0]*sigma), float(median + bounds[1]*sigma)

_CUT_METHODS = {
    "fixed": _cut_fixed,
    "quantile": _cut_quantile,
    "sigma": _cut_sigma,
}

##########################################
############ HELPER FUNCTIONS ############
##########################################
def _merge_intervals(intervals: np.ndarray):
    """Merge overlapping or touching ``[start, end]`` intervals. Returns sorted, non-overlapping intervals of shape (K, 2)."""
    if intervals.shape[0] == 0:
        return np.empty((0, 2))

    intervals = intervals[np.argsort(intervals[:, 0], kind="stable")]
    merged = [intervals[0].copy()]
    for start, end in intervals[1:]:
        # Overlapping or touching: extend the current interval
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append(np.array([start, end]))

    return np.array(merged)

def _find_instable_intervals(x: np.ndarray, flag: np.ndarray, max_gap: float = np.inf):
    """
    Determine instable intervals from sorted x-values and a flag of good data points.

    Every run of consecutive bad data points results in an instable interval which reaches from the last good data point before the run to the first good data point after the run (both inclusive). Runs at the beginning (end) of the data start (end) at the first (last) data point. Additionally, gaps between consecutive data points which are larger than ``max_gap`` are instable. Overlapping intervals are merged.

    :param x: Sorted x-values of the data points.
    :type x: np.ndarray, shape (N,)
    :param flag: Flag of good data points.
    :type flag: np.ndarray of bool, shape (N,)
    :param max_gap: Maximum allowed distance between consecutive data points (in units of x). Defaults to ``np.inf``.
    :type max_gap: float, optional

    :return: Sorted, non-overlapping instable intervals.
    :rtype: np.ndarray, shape (K, 2)
    """
    n = x.shape[0]

    # Start (inclusive) and stop (exclusive) indices of runs of bad points:
    # +1 where a run starts and -1 where it ends in the padded difference.
    bad = np.concatenate([[0], (~flag).astype(int), [0]])
    run_starts = np.nonzero(np.diff(bad) == 1)[0]
    run_stops = np.nonzero(np.diff(bad) == -1)[0]

    # Neighbouring good points (or the first/last data point at the edges)
    starts = x[np.maximum(run_starts - 1, 0)]
    ends = x[np.minimum(run_stops, n - 1)]
    intervals = [np.stack([starts, ends], axis=1)]

    # Gaps without data points
    if max_gap < np.inf:
        gap_inds = np.nonzero(np.diff(x) > max_gap)[0]
        intervals.append(np.stack([x[gap_inds], x[gap_inds + 1]], axis=1))

    return _merge_intervals(np.concatenate(intervals, axis=0))

##########################################
################# CLASS ##################
##########################################
class Stability(SerializingMixin):
    """
    Stability of a detector, determined from y-values (e.g. control pulse heights) which vary with an independent variable x (usually the (microsecond) timestamps of the control pulses).

    Data points are flagged and instable intervals are determined as follows:

    1. **Trend:** The y-values are aggregated over x with ``aggregation`` (e.g. a sliding median or a polynomial drift), and the residuals ``y - aggregate(x)`` are calculated. If ``aggregation=None``, there is no trend, i.e. the residuals are the y-values themselves (e.g. ``cut_method='fixed'`` then cuts on an absolute interval of y-values).
    2. **Good and bad data points:** ``cut_method`` translates ``bounds`` into a lower and an upper limit for the residuals (see :attr:`limits`). A data point is good if its residual lies within these limits (inclusive), and bad otherwise (see :attr:`flag`).
    3. **Instable intervals from bad data points:** The data points are ordered by x. Every run of consecutive bad data points results in one instable interval, which reaches from the **last good data point before** the run to the **first good data point after** the run (both inclusive). The reasoning is that the detector was stable at the last good data point and is stable again at the next good one, but we do not know when in between the instability started or ended, so the whole span is excluded. In particular:

       - A single bad data point excludes the entire span between its two (good) neighbors.
       - A single good data point between two runs of bad data points does not make anything stable: the two intervals touch at this data point and are merged into one.
       - A run at the beginning (end) of the data has no good data point before (after) it, so its interval starts (ends) at the first (last) data point.

    4. **Instable intervals from gaps:** If ``max_x_gap < np.inf``, the span between two consecutive data points which are further apart than ``max_x_gap`` is instable, too (regardless of whether the data points are good or bad).
    5. **Merging:** Overlapping or touching intervals are merged. The result is available as :attr:`instable_intervals`.

    **Example** (x-values 1 to 8, G = good, B = bad):

    ::

        x:          1     2     3     4     5     6     7     8
        good/bad:   G     G     B     B     G     G     B     G
        instable:         [-----------------]     [-----------]

    The run of bad points at x=3,4 results in the instable interval [2, 5] (from the last good point before it, x=2, to the first good point after it, x=5), and the bad point at x=7 results in [6, 8]. Calling the object then flags x-values in ``[1, 2)`` and ``(5, 6)`` as stable and all other x-values as instable.

    Once constructed, the object can be called with arbitrary x-values (e.g. event timestamps). It returns a flag that is ``True`` for x-values that lie within the range of the data points and outside of all instable intervals. Since the intervals include their boundaries, x-values which coincide with an interval boundary (e.g. with the last good data point before a bad run) are instable.

    NOTICE: x-values before the first or after the last data point are considered instable, as there is no information on the stability there. They are not part of ``instable_intervals``, though, such that the intervals are finite (and e.g. their total length can be calculated).

    :param x: The independent variable which the ``y`` values depend on. Usually the (microsecond) timestamps of control pulses.
    :type x: np.ndarray, shape (N,)
    :param y: The values used to judge the stability, e.g. control pulse heights.
    :type y: np.ndarray, shape (N,)
    :param cut_method: How data points are judged. One of ``'fixed'`` (``bounds`` are lower/upper limits for the deviation ``y - aggregate``, in units of ``y``) ``'quantile'`` (``bounds`` are lower/upper quantiles of the distribution of ``y - aggregate``, in [0, 1]), or ``'sigma'`` (``bounds`` are lower/upper limits in units of the standard deviation of ``y - aggregate`` around its median, e.g. ``(-3, 3)``; the standard deviation is estimated robustly from the median absolute deviation such that outliers hardly affect it).
    :type cut_method: str
    :param aggregation: The description for how to aggregate ``y`` over ``x``. If None, no aggregation is performed (the trend is zero, see :class:`~cait.versatile.analysisobjects.aggregation.AggZero`), i.e. ``bounds`` are applied to the y-values themselves.
    :type aggregation: Aggregation or None
    :param bounds: Lower and upper bound used by ``cut_method``, e.g. ``(-0.1, 0.1)`` (in units of ``y``) for ``cut_method='fixed'``, or ``(0.005, 0.995)`` for ``cut_method='quantile'``.
    :type bounds: Tuple[float, float]
    :param max_x_gap: If ``<np.inf``, gaps in ``x`` between consecutive data points which are larger than this value are marked instable, because there is no information on the stability there. Units of ``max_x_gap`` are determined by ``param_scale``. E.g. if ``x`` are (microsecond) timestamps and there is no data for > half an hour, set ``max_x_gap=0.5`` and ``param_scale=1e-6/3600``. Defaults to ``np.inf``, i.e. this functionality is disabled.
    :type max_x_gap: float, optional
    :param param_scale: Conversion factor between the argument ``max_x_gap`` and the units of the input x-values. E.g. If the x-values are given in microseconds, but you want to specify the ``max_x_gap`` in hours, you can set ``param_scale=1e-6/3600``. Defaults to ``1e-6/3600``.
    :type param_scale: float, optional

    **Example:**

    .. code-block:: python

        import numpy as np
        import scipy as sp
        import cait.versatile as vai

        # Create mock data. In your analysis, you would of course already
        # have control pulse timestamps and pulse heights.
        start_us = 1426321613000000
        cp_ts = np.sort(sp.stats.randint.rvs(low=start_us, high=start_us+3*1e6*3600, size=1000))
        cp_phs = sp.stats.norm.rvs(loc=1.3, scale=0.05, size=len(cp_ts))

        # Create the Stability object.
        # Choose an aggregation object from ['AggMedian', 'AggSlidingMedian', 'AggPoly'], or None.
        stability = vai.Stability(
            x=cp_ts,
            y=cp_phs,
            cut_method="quantile",
            aggregation=vai.AggSlidingMedian(window=1.5),
            bounds=(0.05, 0.95),
            max_x_gap=0.5, # gaps without control pulses of > 0.5 hours are instable
        )

        # Open a plot that lets you interactively check the stability cut.
        # You can change the cut method, its bounds and the parameters of the aggregation.
        stability.preview()

        # Get the instable intervals...
        intervals = stability.instable_intervals

        # ... or flag events (e.g. by their timestamps) as stable (True) or instable (False):
        event_ts = np.linspace(start_us, start_us+3*1e6*3600, 10000)
        flag_stable = stability(event_ts)

        # Without an aggregation, 'fixed' bounds are an absolute interval of y-values
        # (like 'lb' and 'ub' in the legacy stability cuts):
        stability_abs = vai.Stability(
            x=cp_ts,
            y=cp_phs,
            cut_method="fixed",
            aggregation=None,
            bounds=(1.1, 1.5),
        )

        # Several criteria can be combined by combining the flags, e.g. an absolute
        # window AND a quantile cut around the sliding median:
        flag_stable_both = stability_abs(event_ts) & stability(event_ts)

    .. image:: media/Stability_preview.png

    .. automethod:: __call__
    """
    def __init__(self,
                 x: np.ndarray,
                 y: np.ndarray,
                 cut_method: str,
                 aggregation: Optional[Aggregation],
                 bounds: Tuple[float, float],
                 max_x_gap: float = np.inf,
                 param_scale: float = 1e-6/3600,
                 ):
        # For the SerializingMixin to remember the inputs
        super().__init__(x=x,
                         y=y,
                         cut_method=cut_method,
                         aggregation=aggregation,
                         bounds=bounds,
                         max_x_gap=max_x_gap,
                         param_scale=param_scale,
                         )

        if aggregation is not None and not isinstance(aggregation, Aggregation):
            raise TypeError(f"Input argument 'aggregation' must be None or an instance of 'Aggregation', not {type(aggregation)}.")
        if not max_x_gap > 0:
            raise ValueError(f"Input argument 'max_x_gap' has to be positive. Not {max_x_gap}.")
        if not param_scale > 0:
            raise ValueError(f"Input argument 'param_scale' has to be positive. Not {param_scale}.")

        # Validate data and sort it by x. Remember the order such that 'flag' can be
        # returned in the order of the inputs.
        self._sort_inds = np.argsort(np.atleast_1d(np.asarray(x, dtype=float)), kind="stable")
        self._x, self._y = _sanitize_inputs_prepare(x, y)

        # No aggregation means a zero trend, i.e. the cut acts on the y-values themselves.
        # Internally, we always work with an Aggregation object (the serialized inputs keep None).
        if aggregation is None:
            aggregation = AggZero()

        # Save gap settings (used by _update_cut to add gaps to the instable intervals)
        self._max_x_gap = max_x_gap
        self._scale = param_scale

        # Aggregate, cut and determine instable intervals with the initial objects.
        # (Can be changed later - in preview - through the _update_* methods.)
        self._cut_method = None
        self._update_aggregation(aggregation)
        self._update_cut(cut_method, bounds)

        # Save the initial objects for plotting and __repr__
        self._init_aggregation_obj = aggregation
        self._init_cut_method = cut_method
        self._init_bounds = bounds

    def __repr__(self):
        return f"{self.__class__.__name__}(aggregation={self._init_aggregation_obj}, cut_method='{self._init_cut_method}', bounds={self._init_bounds}, max_x_gap={self._max_x_gap})"

    def __call__(self, x: np.ndarray):
        """
        Flag x-values (usually (microsecond) timestamps) which fall into stable regions.

        :param x: Independent variable (usually (microsecond) timestamps) to check.
        :type x: np.ndarray, shape (M,)

        :return: Flag which is ``True`` for x-values in stable regions and ``False`` for x-values in instable intervals (including their boundaries) or outside the range of the data used for construction.
        :rtype: np.ndarray of bool, shape (M,)
        """
        in_shape = np.shape(x)
        x = _sanitize_inputs_call(x)

        # Outside the data range, there is no information on the stability
        stable = (x >= self._x[0]) & (x <= self._x[-1])

        if self._intervals.shape[0] > 0:
            starts, ends = self._intervals[:, 0], self._intervals[:, 1]
            # Index of the last interval which starts at or before x (-1 if none).
            # Since intervals are sorted and non-overlapping, x is instable iff it
            # is not beyond the end of this interval.
            inds = np.searchsorted(starts, x, side="right") - 1
            in_interval = (inds >= 0) & (x <= ends[np.maximum(inds, 0)])
            stable &= ~in_interval

        return np.reshape(stable, in_shape)

    @property
    def instable_intervals(self):
        """
        The instable x-intervals (sorted, non-overlapping and inclusive) as ``[start, end]`` pairs. Each interval reaches from the last good data point before a run of bad data points to the first good data point after it (or covers a gap larger than ``max_x_gap``), see the class description. The intervals are limited to the range of the data.

        :return: Instable intervals.
        :rtype: np.ndarray, shape (K, 2)
        """
        return self._intervals.copy()

    @property
    def flag(self):
        """
        Flag of the data points ``(x, y)`` used for construction, ``True`` for good points. The order is the same as for the input arrays.

        :return: Flag of good data points.
        :rtype: np.ndarray of bool, shape (N,)
        """
        flag = np.empty_like(self._flag)
        flag[self._sort_inds] = self._flag
        return flag

    @property
    def limits(self):
        """
        The lower and upper limits for the residuals ``y - aggregate`` (in units of y) which the cut method derived from ``bounds``. Data points with residuals within these limits (inclusive) are good.

        :return: Lower and upper limit.
        :rtype: Tuple[float, float]
        """
        return self._limits

    def to_file(self, fname: str):
        """
        Write Stability object to ``.json``-file.

        :param fname: Filename to use (without file-extension)
        :type fname: str
        """
        with open(f"{fname}.json", "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def from_file(cls, fname: str):
        """
        Construct Stability from ``.json``-file.

        :param fname: Filename to look for (without file-extension)
        :type fname: str

        :return: Instance of Stability.
        :rtype: Stability
        """
        with open(f"{fname}.json", "r") as f:
            d = json.load(f)

        return cls.from_dict(d)

    def _update_aggregation(self, aggregation_obj: Aggregation):
        """Update the currently used Aggregation object and re-evaluate the cut. Called by ``.preview`` to dynamically modify aggregation parameters."""
        # Copy, such that the object passed by the user is not modified by 'prepare'
        self._aggregation = copy.copy(aggregation_obj).prepare(self._x, self._y)
        self._residuals = self._y - self._aggregation(self._x)

        # Re-run the current cut (if one is set already)
        if self._cut_method is not None:
            self._update_cut(self._cut_method, self._bounds)

        return self

    def _update_cut(self, cut_method: str, bounds: Tuple[float, float]):
        """Update the currently used cut method and bounds, and re-determine the good data points and instable intervals. Called by ``.preview``."""
        if cut_method not in _CUT_METHODS.keys():
            raise ValueError(f"Unknown cut method '{cut_method}'. Choose one of {list(_CUT_METHODS.keys())}.")
        if np.shape(bounds) != (2,):
            raise ValueError(f"Input argument 'bounds' has to contain exactly two values (lower and upper bound). Got {bounds}.")
        if not bounds[0] < bounds[1]:
            raise ValueError(f"The lower bound has to be smaller than the upper bound. Got {bounds}.")

        limits = _CUT_METHODS[cut_method](self._residuals, bounds)

        # Only set attributes once everything succeeded
        self._cut_method, self._bounds, self._limits = cut_method, tuple(bounds), limits
        self._flag = (self._residuals >= limits[0]) & (self._residuals <= limits[1])
        self._intervals = _find_instable_intervals(self._x, self._flag, self._max_x_gap/self._scale)

        return self

    def _get_plot_dict(self, n_grid_points: int, downsample_factor: int):
        """
        Return the plot dictionary for :class:`~cait.versatile.plot.viewer.Viewer`: scatters of good and bad data points, a line for the aggregate, lines for the cut limits, and the instable intervals (drawn as horizontal bars below the data).
        """
        x_grid = np.linspace(self._x[0], self._x[-1], n_grid_points)
        trend_grid = self._aggregation(x_grid)

        # Instable intervals as horizontal bars (separated by NaNs) slightly below the data
        y_range = np.max(self._y) - np.min(self._y)
        bar_level = np.min(self._y) - 0.05*(y_range if y_range > 0 else 1)
        bars_x = np.full(3*self._intervals.shape[0], np.nan)
        bars_y = np.full(3*self._intervals.shape[0], np.nan)
        bars_x[0::3], bars_x[1::3] = self._intervals[:, 0], self._intervals[:, 1]
        bars_y[0::3], bars_y[1::3] = bar_level, bar_level

        # Scatters first, such that the colours of the data are the first in the colour cycle
        plot_dict = self._aggregation._get_data_plot_dict(
            self._x, self._y, flag=self._flag, downsample_factor=downsample_factor
        )
        plot_dict["line"] = {
            **self._aggregation._get_aggregate_plot_dict(x_grid)["line"],
            "Lower limit": [x_grid, trend_grid + self._limits[0]],
            "Upper limit": [x_grid, trend_grid + self._limits[1]],
            "Instable intervals": [bars_x, bars_y],
        }

        return plot_dict

    def plot(self,
             n_grid_points: int = 1000,
             downsample_factor: int = 1,
             **viewer_kwargs,
             ):
        """
        Plot the data points (good and bad), their aggregate, the cut limits, and the instable intervals (horizontal bars below the data).

        :param n_grid_points: Number of points used for plotting the aggregate and limits. Defaults to 1000.
        :type n_grid_points: int, optional
        :param downsample_factor: Downsample the ``(x, y)`` points by this factor. Defaults to 1, i.e. no downsampling.
        :type downsample_factor: int, optional
        :param viewer_kwargs: Additional keyword arguments for :class:`cait.versatile.plot.viewer.Viewer`.
        :type viewer_kwargs: Any

        :return: The viewer.
        :rtype: Viewer
        """
        if "xlabel" not in viewer_kwargs.keys():
            viewer_kwargs["xlabel"] = "x"
        if "ylabel" not in viewer_kwargs.keys():
            viewer_kwargs["ylabel"] = "y"

        # Set up axes first and show the figure last ('Viewer(data=..., xlabel=...)' would
        # modify the axes after showing, which fails for 'mpl' outside of notebooks).
        viewer = Viewer(**viewer_kwargs)
        viewer.plot(self._get_plot_dict(n_grid_points, downsample_factor))
        viewer.show()

        return viewer

    def preview(self,
                n_grid_points: int = 1000,
                downsample_factor: int = 1,
                **viewer_kwargs,
                ):
        """
        Interactively explore the stability cut: change the cut method, its bounds and the parameters of the aggregation (from its ``_PREVIEW_INPUTS``), and watch the plot of :func:`Stability.plot` update. The widgets start at the parameters this object was created with. Only the plotly backend is supported.

        This object itself is not modified. Once you are happy with the parameters, create a new :class:`Stability` object with them.

        :param n_grid_points: Number of points used for plotting the aggregate and limits. Defaults to 1000.
        :type n_grid_points: int, optional
        :param downsample_factor: Downsample the ``(x, y)`` points by this factor. Defaults to 1, i.e. no downsampling.
        :type downsample_factor: int, optional
        :param viewer_kwargs: Additional keyword arguments for :class:`cait.versatile.plot.viewer.Viewer`.
        :type viewer_kwargs: Any

        :return: Widget containing the input widgets and the plot.
        :rtype: ipywidgets.VBox
        """
        if "backend" in viewer_kwargs.keys() and viewer_kwargs["backend"] != "plotly":
            raise NotImplementedError(f"Backend '{viewer_kwargs['backend']}' is currently not supported. Please use 'plotly'. To plot using other backends, use 'plot'.")
        viewer_kwargs["backend"] = "plotly"
        if "xlabel" not in viewer_kwargs.keys():
            viewer_kwargs["xlabel"] = "x"
        if "ylabel" not in viewer_kwargs.keys():
            viewer_kwargs["ylabel"] = "y"

        # Work on a (shallow) copy such that this object is not modified.
        # The _update_* methods only re-assign attributes, so this is safe.
        current = copy.copy(self)

        viewer = Viewer(**viewer_kwargs)
        viewer.plot(current._get_plot_dict(n_grid_points, downsample_factor))

        # Aggregation widgets start at the values the aggregation was initialized with
        agg_obj = self._init_aggregation_obj
        agg_inputs = widgets_from_preview_inputs(agg_obj._PREVIEW_INPUTS, agg_obj._init_kwargs)

        # Cut widgets. Bounds are entered as numbers because their sensible range
        # depends on the cut method (and, for 'fixed', on the data).
        method_input = widgets.Dropdown(description="cut_method", options=list(_CUT_METHODS.keys()), value=self._cut_method)
        lower_input = widgets.FloatText(description="lower", value=self._bounds[0])
        upper_input = widgets.FloatText(description="upper", value=self._bounds[1])
        status = widgets.Label()

        def _update_status():
            n_bad = np.sum(~current._flag)
            status.value = f"{n_bad} of {current._flag.size} data points bad, {current._intervals.shape[0]} instable interval(s)."

        def _on_agg_value_change(*args, **kwargs):
            new_kwargs = dict(agg_obj._init_kwargs)
            new_kwargs.update({k: v.value for k, v in agg_inputs.items()})
            try:
                current._update_aggregation(agg_obj.__class__(**new_kwargs))
            except ValueError as e:
                status.value = f"Invalid input: {e}"
                return
            viewer.plot(current._get_plot_dict(n_grid_points, downsample_factor))
            _update_status()

        def _on_cut_value_change(*args, **kwargs):
            try:
                current._update_cut(method_input.value, (lower_input.value, upper_input.value))
            except ValueError as e:
                status.value = f"Invalid input: {e}"
                return
            viewer.plot(current._get_plot_dict(n_grid_points, downsample_factor))
            _update_status()

        for i in agg_inputs.values():
            i.observe(_on_agg_value_change, "value")
        for i in [method_input, lower_input, upper_input]:
            i.observe(_on_cut_value_change, "value")

        _update_status()

        return widgets.VBox(
            [
                widgets.HBox(list(agg_inputs.values())),
                widgets.HBox([method_input, lower_input, upper_input]),
                status,
                widgets.HBox([viewer.get_figure()])
            ]
        )
