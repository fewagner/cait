from functools import partial

import numpy as np
import pytest
import scipy as sp

from cait.versatile import FluxQuantumLossCorrection, MockData, BoxCarSmoothing, apply

RECORD_LENGTH = 2**14
N_EVENTS = 100

mock = MockData(record_length=RECORD_LENGTH, n_events=N_EVENTS)
sev = mock.sev

fncs = [
    FluxQuantumLossCorrection(),  # Base
    FluxQuantumLossCorrection(fql_voltage=1),  # Specifying FQL voltage
    FluxQuantumLossCorrection(thresh=0.2),  # Specifying threshold
    FluxQuantumLossCorrection(thresh=999), # Specifying threshold (with no correction)
    FluxQuantumLossCorrection(location="peak_position"), # Peak pos. 1
    FluxQuantumLossCorrection(location="onset"),  # Peak pos. 2
    FluxQuantumLossCorrection(location="min_deriv_index"),  # Peak pos. 3
    FluxQuantumLossCorrection(location="max_deriv_index"),  # Peak pos. 4
    FluxQuantumLossCorrection(method="slope"),  # Method 2
    FluxQuantumLossCorrection(method="true_ph", true_pulseheight=1)  # Method 3,
    ]

# Code below inspired by docstring for FluxQuantumLossCorrection
# (presumably written by Philipp Schreiner).
# ---
# Define a function that (roughly) mimics events with FQL.
# (This is of course only needed to make this example
# self-contained. You would have actual data for such events.)
SHIFT = 3
def mock_fql(event):
    fake_event = np.atleast_2d(event.copy())
    for ic in range(fake_event.shape[0]):
        ph = np.max(fake_event[ic])
        flag = fake_event[ic] > ph - SHIFT
        fake_event[ic, flag] = ph - SHIFT
        k = np.argmax(flag[::-1])
        fake_event[ic, -k:] += ph*sev[ic, -k:]/np.max(sev[ic, -k:]) - BoxCarSmoothing()(fake_event)[ic, -k:] - SHIFT

    return fake_event

# Below is adapted to fake a SQUID reset
def mock_reset(event):
    fake_event = np.atleast_2d(event.copy())
    for ic in range(fake_event.shape[0]):
        fake_event[ic] -= fake_event[ic, 0] + 10
        ph = np.max(fake_event[ic])
        flag = fake_event[ic] > ph - SHIFT
        fake_event[ic, flag] = ph - SHIFT
        k = np.argmax(flag[::-1])
        fake_event[ic, -k:] += 20 - ph
    return fake_event

it1 = mock.get_event_iterator(batch_size=1)
it2 = mock.get_event_iterator(batch_size=13)

# TESTS
# -----
# Using unbatched and batched iterators with 1/2 channels:
# 1. No FQLs
# 2. FQLs using mock_fql
# 3. Resets using mock_reset
#
# The events are not checked against the initial iterator
# since the various tests are not tailored to actually
# fix the faked FQL. The tests are just to check for
# crashes.  Also, the correction is not guaranteed to
# reconstruct the original event exactly anyway.

@pytest.mark.parametrize("fnc", fncs)
def test_no_fql(fnc):
    # Double channel
    out1 = np.array(apply(fnc, it1))
    out2 = np.array(apply(fnc, it2))

    assert out1.shape == out2.shape

    # Single channel
    out1 = np.array(apply(fnc, it1[0]))
    out2 = np.array(apply(fnc, it2[0]))

    assert out1.shape == out2.shape

@pytest.mark.parametrize("fnc", fncs)
def test_fql(fnc):
    _it1 = it1.with_processing(mock_fql)
    _it2 = it2.with_processing(mock_fql)

    # Double channel
    out1 = np.array(apply(fnc, _it1))
    out2 = np.array(apply(fnc, _it2))

    assert out1.shape == out2.shape

    # Single channel
    out1 = np.array(apply(fnc, _it1[0]))
    out2 = np.array(apply(fnc, _it2[0]))

    assert out1.shape == out2.shape


@pytest.mark.parametrize("fnc", fncs)
def test_reset(fnc):
    _it1 = it1.with_processing(mock_reset)
    _it2 = it2.with_processing(mock_reset)

    # Double channel
    out1 = np.array(apply(fnc, _it1))
    out2 = np.array(apply(fnc, _it2))

    assert out1.shape == out2.shape

    # Single channel
    out1 = np.array(apply(fnc, _it1[0]))
    out2 = np.array(apply(fnc, _it2[0]))

    assert out1.shape == out2.shape
