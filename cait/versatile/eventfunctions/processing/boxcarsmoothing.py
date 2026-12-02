import numpy as np
import scipy as sp

from ..functionbase import FncBaseClass
from ....accelerators import get_gpu_np_sp, ensure_np


class BoxCarSmoothing(FncBaseClass):
    """
    Apply box-car-smoothing (moving average) to a voltage trace.
    Also works for multiple channels simultaneously.

    :param length: Length (in samples) of the moving average. Defaults to 50.
    :type length: int
 
    :return: Smoothed event.
    :rtype: np.ndarray

    **Example:**

    .. code-block:: python
    
        import cait.versatile as vai

        # Construct mock data (which provides event iterator)
        md = vai.MockData()
        it = md.get_event_iterator()[0].with_processing(vai.RemoveBaseline())

        # View effect of moving average on events
        vai.Preview(it, vai.BoxCarSmoothing())

    .. image:: media/BoxCarSmoothing_preview.png
    """
    def __init__(self, length: int = 50):
        self._length = length

        global np, sp
        np, sp = get_gpu_np_sp()

    def __call__(self, event):
        event = np.array(event)

        # Reshape for "full" batch support
        orig_shape = None
        if event.ndim > 2:
            orig_shape = event.shape
            event = event.reshape(-1, event.shape[-1])


        n = event.ndim
        shape = (event.shape[0], self._length) if n > 1 else (self._length, )
        pad = ((0, 0), (self._length, self._length)) if n > 1 else self._length

        event = np.pad(event, pad, 'edge')
        event = 1/self._length * sp.signal.fftconvolve(event, 
                                    np.ones(shape), 
                                    mode="same", 
                                    axes=-1)
        self._smooth_event =  event[..., self._length:-self._length]

        if orig_shape is not None:
            self._smooth_event = self._smooth_event.reshape(*orig_shape[:-1], -1)

        return ensure_np(self._smooth_event)
    
    @property
    def batch_support(self):
        return 'trivial'
    
    def preview(self, event):
        self(event)
        if np.ndim(event) > 1:
            d = dict()
            for i in range(np.ndim(event)):
                d[f'channel {i}'] = [None, event[i]]
                d[f'smoothed channel {i}'] = [None, self._smooth_event[i]]
        else:
            d = {'event': [None, event],
                 'smoothed event': [None, self._smooth_event]}
        return dict(line = d)
