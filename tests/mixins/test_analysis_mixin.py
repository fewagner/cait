import numpy as np
import pytest

import cait as ai
import cait.versatile as vai

from ..fixtures import tempdir_fnc

# Control pulses every 3 minutes for 10 hours. Channel 0 is constant except for
# a run of five bad pulses (indices 100-104). Channel 1 is constant throughout.
CP_HOURS = np.linspace(0, 10, 201)
CP_PH = np.ones((2, CP_HOURS.size))
CP_PH[0, 100:105] = 5
# The bad run results in the instable interval [x[99], x[105]] = [4.95, 5.25]
EXPECTED_INTERVALS = np.array([[4.95, 5.25]])

# Events: before the data range, stable, on the interval boundary, inside the
# interval, stable, at the last control pulse, after the data range.
EV_HOURS = np.array([-1, 1, 4.95, 5.1, 6, 10, 11])
EXPECTED_EV_FLAG = np.array([False, True, False, False, True, True, False])

TP_HOURS = np.array([0.5, 5.0, 9.5])
EXPECTED_TP_FLAG = np.array([True, False, True])

# A cut which gives a deterministic result for the data above
FIXED_CUT = dict(cut_method="fixed", bounds=(-0.5, 0.5), aggregation=vai.AggMedian())

@pytest.fixture
def dh(tempdir_fnc):
    dh = ai.DataHandler(record_length=1024, sample_frequency=25000, nmbr_channels=2)
    dh.set_filepath(tempdir_fnc.name, "stability", appendix=False)
    dh.init_empty()

    dh.set("controlpulses", hours=CP_HOURS, pulse_height=CP_PH, dtype="float64")
    dh.set("events", hours=EV_HOURS, dtype="float64")
    dh.set("testpulses", hours=TP_HOURS, dtype="float64")

    return dh

def test_flags_and_intervals(dh):
    stability = dh.calc_stability("events", 0, **FIXED_CUT)

    assert isinstance(stability, vai.Stability)
    np.testing.assert_allclose(stability.instable_intervals, EXPECTED_INTERVALS)

    flag = dh.get("events", "stability")
    assert flag.shape == (2, EV_HOURS.size)
    assert flag.dtype == bool
    np.testing.assert_array_equal(flag[0], EXPECTED_EV_FLAG)

def test_default_arguments(dh):
    stability = dh.calc_stability("events", 0)

    # Same result as using vai.Stability directly
    expected = vai.Stability(
        x=CP_HOURS,
        y=CP_PH[0],
        cut_method="sigma",
        aggregation=vai.AggSlidingMedian(window=0.5, param_scale=1),
        bounds=(-3, 3),
        param_scale=1,
    )
    np.testing.assert_allclose(stability.instable_intervals, expected.instable_intervals)
    np.testing.assert_array_equal(dh.get("events", "stability")[0], expected(EV_HOURS))
    # The bad run is detected
    assert not np.any(stability.flag[100:105])

def test_multiple_groups(dh):
    dh.calc_stability(["events", "testpulses", "controlpulses"], 0, **FIXED_CUT)

    np.testing.assert_array_equal(dh.get("events", "stability")[0], EXPECTED_EV_FLAG)
    np.testing.assert_array_equal(dh.get("testpulses", "stability")[0], EXPECTED_TP_FLAG)

    cp_flag = dh.get("controlpulses", "stability")[0]
    assert cp_flag.shape == CP_HOURS.shape
    assert not np.any(cp_flag[99:106])
    assert np.all(cp_flag[:99]) and np.all(cp_flag[106:])

def test_channels_are_independent(dh):
    dh.calc_stability("events", 0, **FIXED_CUT)
    dh.calc_stability("events", 1, **FIXED_CUT)

    flag = dh.get("events", "stability")
    # Channel 0 is not overwritten by writing channel 1
    np.testing.assert_array_equal(flag[0], EXPECTED_EV_FLAG)
    # Channel 1 has no bad control pulses: only the data range matters
    np.testing.assert_array_equal(flag[1], (EV_HOURS >= 0) & (EV_HOURS <= 10))

def test_rows_differ_from_nmbr_channels(tempdir_fnc):
    # 2D datasets are reduced to the row of 'channel', even if their number of rows
    # differs from the number of channels of the DataHandler.
    dh3 = ai.DataHandler(record_length=1024, sample_frequency=25000, nmbr_channels=3)
    dh3.set_filepath(tempdir_fnc.name, "stability3", appendix=False)
    dh3.init_empty()
    dh3.set("controlpulses", hours=CP_HOURS, pulse_height=CP_PH, dtype="float64")
    dh3.set("events", hours=EV_HOURS, dtype="float64")

    stability = dh3.calc_stability("events", 0, **FIXED_CUT)

    np.testing.assert_allclose(stability.instable_intervals, EXPECTED_INTERVALS)
    flag = dh3.get("events", "stability")
    assert flag.shape == (3, EV_HOURS.size)
    np.testing.assert_array_equal(flag[0], EXPECTED_EV_FLAG)

    # Channel 2 exists in the DataHandler but not in 'controlpulses/pulse_height'
    with pytest.raises(IndexError):
        dh3.calc_stability("events", 2, **FIXED_CUT)

def test_x_dataset_name_is_reused(dh):
    # Minutes instead of hours (param_scale: minutes per unit of max_x_gap)
    dh.set("controlpulses", minutes=CP_HOURS*60, dtype="float64")
    dh.set("events", minutes=EV_HOURS*60, dtype="float64")

    stability = dh.calc_stability("events", 0, x="controlpulses/minutes", **FIXED_CUT)

    np.testing.assert_allclose(stability.instable_intervals, EXPECTED_INTERVALS*60)
    np.testing.assert_array_equal(dh.get("events", "stability")[0], EXPECTED_EV_FLAG)

def test_array_inputs(dh):
    stability = dh.calc_stability("events", 0, x=CP_HOURS, y=CP_PH[0], **FIXED_CUT)

    np.testing.assert_allclose(stability.instable_intervals, EXPECTED_INTERVALS)
    np.testing.assert_array_equal(dh.get("events", "stability")[0], EXPECTED_EV_FLAG)

def test_max_x_gap(dh):
    # Remove control pulses between 7 and 8 hours
    keep = (CP_HOURS < 7) | (CP_HOURS > 8)
    stability = dh.calc_stability(
        "events", 0, x=CP_HOURS[keep], y=CP_PH[0, keep], max_x_gap=0.5, **FIXED_CUT
    )
    np.testing.assert_allclose(stability.instable_intervals, [[4.95, 5.25], [6.95, 8.05]])

def test_tag(dh):
    dh.calc_stability(["events", "testpulses"], 0, **FIXED_CUT)
    # Absolute window which excludes all control pulses of channel 0 (all are > 0.5)
    dh.calc_stability(
        ["events", "testpulses"], 0, cut_method="fixed", bounds=(0, 0.5), aggregation=None, tag="abs"
    )

    for g in ["events", "testpulses"]:
        assert "stability" in dh.keys(g)
        assert "stability-abs" in dh.keys(g)
        # Tagged dataset does not overwrite the untagged one
        assert np.any(dh.get(g, "stability")[0])
        assert not np.any(dh.get(g, "stability-abs")[0])

def test_preview_writes_nothing(dh):
    widget = dh.calc_stability("events", 0, preview=True, **FIXED_CUT)
    dh.calc_stability("events", 0, preview=True, tag="abs", **FIXED_CUT)

    assert widget is not None
    assert not any(k.startswith("stability") for k in dh.keys("events"))

def test_param_scale_warning(dh):
    with pytest.warns(UserWarning, match="param_scale"):
        dh.calc_stability("events", 0, aggregation=vai.AggSlidingMedian(window=0.5))

@pytest.mark.parametrize(
    "kwargs,error",
    [
        (dict(x="controlpulses"), ValueError),
        (dict(x="controlpulses/hours/x"), ValueError),
        (dict(x="nonexistent/hours"), KeyError),
        (dict(y="controlpulses/nonexistent"), KeyError),
        (dict(x=CP_HOURS[:-1]), ValueError),
        (dict(x=np.ones((3, CP_HOURS.size))), ValueError),
        (dict(cut_method="nonexistent"), ValueError),
        (dict(bounds=(3, -3)), ValueError),
    ]
)
def test_invalid_inputs(dh, kwargs, error):
    with pytest.raises(error):
        dh.calc_stability("events", 0, **kwargs)

def test_invalid_group_and_channel(dh):
    # x-dataset missing in a target group
    dh.set("noise", other=np.ones(3))
    with pytest.raises(KeyError):
        dh.calc_stability(["events", "noise"], 0)
    assert "stability" not in dh.keys("events")

    with pytest.raises(KeyError):
        dh.calc_stability("nonexistent", 0)
    with pytest.raises(TypeError):
        dh.calc_stability([], 0)
    with pytest.raises(ValueError):
        dh.calc_stability("events", 2)

def test_calc_controlpulse_stability_deprecated(dh):
    with pytest.warns(DeprecationWarning):
        dh.calc_controlpulse_stability(0)
