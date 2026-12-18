.. _analysisobjects:

****************
Analysis Objects
****************
The classes listed on this page are solutions for reoccurring tasks in an analysis considered more or less 'standalone' from the rest of ``cait``. E.g. a standard event (SEV) can exist as an array in isolation (it doesn't need a :class:`cait.DataHandler` to be created and it doesn't have to be saved in one). Likewise, to perform an energy calibration, only arrays of testpulse information are needed (which, of course, can be obtained from a :class:`cait.DataHandler`). All the classes below have 'easy-plotting' built in, i.e. it is very easy to assess the quality of the results, or how the methods work in the first place. Eventually, you will probably save the results into a file or back to a :class:`cait.DataHandler`, but the point here is that these objects provide you with a playground for trying out things without commitment until you're happy with the result.

SEV, NPS, NCM, OF, GOF
~~~~~~~~~~~~~~~~~~~~~~
All these objects are 'glorified' ``numpy``-arrays. As such, they can be reshaped, combined to form new arrays, and they carry all typical attributes like ``.shape``, ``.ndim``, ...

.. currentmodule:: cait.versatile

.. autoclass:: SEV
   :members:
   :show-inheritance:
.. autoclass:: NPS
   :members:
   :show-inheritance:
.. autoclass:: NCM
   :members:
   :show-inheritance:
.. autoclass:: OF
   :members:
   :show-inheritance:
.. autoclass:: GOF
   :members:
   :show-inheritance:

Energy Calibration
~~~~~~~~~~~~~~~~~~

.. currentmodule:: cait.versatile

.. autoclass:: EnergyCalibration
   :members:
   :show-inheritance:

Testpulse Responses
-------------------

.. currentmodule:: cait.versatile.analysisobjects.testpulseresponse

.. autoclass:: TestpulseResponse
   :members:
   :show-inheritance:

.. currentmodule:: cait.versatile

.. autoclass:: TPRCubicSpline
   :show-inheritance:
.. autoclass:: TPRPoly
   :show-inheritance:

Transfer Functions
------------------

.. currentmodule:: cait.versatile.analysisobjects.transferfunction

.. autoclass:: TransferFunction
   :members:
   :show-inheritance:

.. currentmodule:: cait.versatile

.. autoclass:: TFPchip
   :show-inheritance:
.. autoclass:: TFPlinear
   :show-inheritance:
.. autoclass:: TFPoly
   :show-inheritance:

Stability
~~~~~~~~~
A :class:`~cait.versatile.Stability` object determines instable intervals (usually in time) from some quantity which should be constant if the detector is stable, e.g. control pulse heights. Calling the object with other x-values (e.g. event timestamps) flags them as stable or instable. In short:

- The quantity is aggregated over x (e.g. by a sliding median) using an :class:`~cait.versatile.analysisobjects.aggregation.Aggregation`. Data points whose deviation from this aggregate lies outside the limits of the chosen cut method are **bad**, all others are **good**.
- Every run of consecutive bad data points makes the span from the **last good data point before** the run to the **first good data point after** the run instable (both included), because we do not know when in between the instability started or ended. A single bad data point thus excludes the span between its two neighbors, and a single good data point between two bad runs does not make anything stable.
- Optionally, gaps between data points which are larger than ``max_x_gap`` are instable, too.
- x-values before the first or after the last data point are always instable.

See :class:`~cait.versatile.Stability` below for the details and an example.

.. currentmodule:: cait.versatile

.. autoclass:: Stability
   :members:
   :show-inheritance:

Aggregations
------------

.. currentmodule:: cait.versatile.analysisobjects.aggregation

.. autoclass:: Aggregation
   :members:
   :show-inheritance:

.. currentmodule:: cait.versatile

.. autoclass:: AggMedian
   :show-inheritance:
.. autoclass:: AggSlidingMedian
   :show-inheritance:
.. autoclass:: AggCubicSpline
   :show-inheritance:
.. autoclass:: AggPoly
   :show-inheritance:
.. autoclass:: AggZero
   :show-inheritance:
