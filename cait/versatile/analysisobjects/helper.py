import functools
import math
import types

import numba
import numpy as np
from ipywidgets import widgets

def is_array_like(data):
    """Returns True if 'data' can be successfully converted to np.ndarray."""
    try:
        arr = np.array(data)
        return True
    except ValueError:
        return False

def widgets_from_preview_inputs(preview_inputs: dict, init_kwargs: dict = None):
    """
    Create ``ipywidgets`` input widgets from a ``_PREVIEW_INPUTS`` dictionary (as defined by analysis objects such as :class:`~cait.versatile.analysisobjects.testpulseresponse.TestpulseResponse`, :class:`~cait.versatile.analysisobjects.transferfunction.TransferFunction` or :class:`~cait.versatile.analysisobjects.aggregation.Aggregation`).

    Fields with ``"dtype": bool`` result in a checkbox, ``"dtype": float`` in a slider over ``"domain"`` (with 1000 steps), and ``"dtype": int`` in a dropdown over all integers in ``"domain"`` (inclusive). If an initial value lies outside of ``"domain"``, the domain is extended to include it (otherwise, the widget would silently clip the value or raise an error).

    :param preview_inputs: Dictionary mapping argument names to their widget specification, e.g. ``{"poly_order": {"dtype": int, "default": 1, "domain": (0, 4)}}``.
    :type preview_inputs: dict
    :param init_kwargs: Keyword arguments an object was initialized with. If an argument is present here, its value is used as the widget's initial value instead of the ``"default"``. Defaults to None, i.e. all widgets start at their defaults.
    :type init_kwargs: dict, optional

    :return: Dictionary mapping argument names to the created widgets (same keys as ``preview_inputs``).
    :rtype: dict
    """
    if init_kwargs is None:
        init_kwargs = dict()

    inputs = dict()
    for name, spec in preview_inputs.items():
        value = init_kwargs[name] if name in init_kwargs.keys() else spec["default"]

        if spec["dtype"] is bool:
            inputs[name] = widgets.Checkbox(description=name, value=value)
        elif spec["dtype"] is float:
            low, high = min(spec["domain"][0], value), max(spec["domain"][1], value)
            inputs[name] = widgets.FloatSlider(
                description=name,
                value=value,
                min=low,
                max=high,
                step=(high-low)/1000,
            )
        elif spec["dtype"] is int:
            low, high = min(spec["domain"][0], value), max(spec["domain"][1], value)
            inputs[name] = widgets.Dropdown(
                description=name,
                value=value,
                options=tuple(range(low, high+1)),
            )
        else:
            raise TypeError(f"Unsupported dtype '{spec['dtype']}' for preview input '{name}'. Supported are bool, float and int.")

    return inputs

class preview_method:
    """
    Decorator for ``preview`` methods of analysis objects which can be called both on an instance and on the class.

    - Called on an instance (e.g. ``vai.TPRPoly(poly_order=3).preview(...)``), the decorated method behaves like a normal method, i.e. the preview starts at the parameters of that instance (and keeps parameters without a widget).
    - Called on the class (e.g. ``vai.TPRPoly.preview(...)``), it behaves like a classmethod: the preview starts at the default parameters, i.e. the method is called on ``cls()``. This requires that all arguments of ``__init__`` have defaults.

    The decorated method is written like a normal method (with ``self`` as first argument).

    **Example:**

    .. code-block:: python

        class MyAnalysisObject:
            @preview_method
            def preview(self, x, y):
                ...
    """
    def __init__(self, method):
        self._method = method
        functools.update_wrapper(self, method)

    def __get__(self, obj, objtype=None):
        # Called on an instance: bind to it like a normal method
        if obj is not None:
            return types.MethodType(self._method, obj)

        # Called on the class: bind to an instance with default parameters
        @functools.wraps(self._method)
        def class_call(*args, **kwargs):
            return self._method(objtype(), *args, **kwargs)

        return class_call

@numba.njit
def gauss_weight(x: float, sig: float):
    """
    Value of a normal distribution with mean 0 and standard deviation ``sig`` at ``x``.

    :param x: Position at which to evaluate the distribution.
    :type x: float
    :param sig: Standard deviation of the distribution.
    :type sig: float

    :return: Probability density at ``x``.
    :rtype: float
    """
    return 1/(math.sqrt(2*math.pi)*sig)*math.exp(-1/2*(x/sig)**2)

@numba.njit(parallel=True)
def gauss_smoothing(x: np.ndarray, y: np.ndarray, width: float):
    """
    Smooth ``y`` over ``x`` with a Gaussian kernel. Each smoothed value is the Gaussian-weighted mean (standard deviation ``width``, in units of ``x``) of all y-values whose x-values are closer than ``3*width`` to the respective data point. Used by :class:`vai.TPRCubicSpline <cait.versatile.TPRCubicSpline>` and :class:`vai.AggCubicSpline <cait.versatile.AggCubicSpline>`.

    :param x: Sorted (ascending) x-values.
    :type x: np.ndarray, shape (N,)
    :param y: Values to smooth.
    :type y: np.ndarray, shape (N,)
    :param width: Standard deviation of the Gaussian kernel (in units of ``x``).
    :type width: float

    :return: Smoothed y-values.
    :rtype: np.ndarray, shape (N,)
    """
    # The current implementation is memory-bound, meaning that calculations
    # could be faster if memory handling is done more cleverly.
    # One idea would be to process the data in chunks of size < 10000 because
    # then it would fit into the high-speed memory.
    # Additionally, the array access is quite 'back-and-forth', i.e. we probably
    # get many cache misses.
    l = x.shape[0]
    arr_out = np.zeros((l,))
    
    for i in numba.prange(l):
        current_weight = gauss_weight(0, width)
        val = current_weight*y[i]
        weights_total = current_weight
        j = 0
        dt = 0
        
        # Go to the left of the node as long as we are within 3 sigmas (in time).
        # Add node value weighted by Gaussian.
        while dt < 3*width:
            # Prevent double counting.
            if i-j != i:
                current_weight = gauss_weight(dt, width)
                val += current_weight*y[i-j]
                weights_total += current_weight
            
            j += 1
            if j > i:
                break
            dt = x[i] - x[i-j]
        
        j = 0
        dt = 0
        # Go to the right of the node as long as we are within 3 sigmas (in time).
        # Add node value weighted by Gaussian.
        while dt < 3*width:
            # Prevent double counting.
            if i+j != i:
                current_weight = gauss_weight(dt, width)
                val += current_weight*y[i+j]
                weights_total += current_weight
            
            j += 1
            # Stop at the end of the array (the last index l-1 is still included)
            if i+j > l-1:
                break
                
            dt = x[i+j] - x[i]
        
        arr_out[i] = val/weights_total
        
    return arr_out
