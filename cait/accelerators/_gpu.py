"""
"""
import os
import warnings

import numpy as np

import cait as ai

# Try loading CuPy, allows for checking later
try:
    import cupy as cp
    __use_gpu = True  # Whether to use GPU is available; overridable by user
except:
    cp = None
    __use_gpu = False  # CuPy not available


__device = 0

def set_device(dnum: int):
    global __device
    __device = dnum


def get_device():
    global __device
    return __device


def set_use_gpu(use: bool):
    global __use_gpu
    __use_gpu = bool(use)


def get_use_gpu():
    return __use_gpu


def get_gpu_np_sp():
    if check_gpu():
        import cupy as cp, cupyx as cpx
        return cp, cpx.scipy
    else:
        import numpy as np, scipy as sp
        return np, sp


def ensure_np(arr: np.ndarray):  # Or cp.ndarray, but it might not be loaded
    # The following should have no overhead if it is already a numpy array
    if cp is not None:
        return cp.asnumpy(arr)
    else:
        # This is basically a noop for numpy arrays
        return np.asarray(arr)


def check_gpu():
    if not get_use_gpu():
        # Reset available workers
        ai._available_workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        return False

    # Check that CuPy is available
    if cp is None:
        return False

    # Check that CuPy can communicate with the GPU/driver
    if not (good := cp.is_available()):
        return False

    # Check device memory (3 GiB should be more than sufficient)
    dev = cp.cuda.Device(get_device())
    free, total = dev.mem_info
    good &= free / 1024**3 > 3

    if good:
        # Set global parameters
        ai._available_workers = 1
    else:
        warnings.warn("GPU usage requested but checks not passed; falling back to CPU.\n"
                      "You will need to call `set_use_gpu(True)` again to try using the GPU.")
        set_use_gpu(False)
        ai._available_workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()

    return good
