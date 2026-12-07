import numpy as np
import pytest
import scipy as sp

import cait as ai
import cait.versatile as vai

from ..fixtures import tempdir_fnc

# Mock data
record_length = 2**14

md = vai.MockData(record_length=record_length)
it = md.get_event_iterator()
sev, of = md.sev, md.of

s = vai.MockStream(
    duration_h=0.1,
    rate_Hz=1,
    seed=137,
    pulse_shape=[
        [0.5, 0.5, 0.3, 0.1, 10.0], 
        [0.3, 0.5, 0.3, 0.01, 4.0], 
        [0.3, 0.5, 0.3, 0.01, 4.0],
    ],
    tp_shape=[
        [0.5, 0.5, 0.3, 0.01, 20.0], 
        [0.5, 0.5, 0.3, 0.01, 10.0], 
        [0.5, 0.5, 0.3, 0.01, 10.0],
    ],
    baseline_sig=[0.005, 0.001, 0.002],
)

def create_dh(filepath, name, record_length, sample_frequency, n_ch):
    dh = ai.DataHandler(
        record_length=record_length,
        sample_frequency=sample_frequency,
        nmbr_channels=n_ch,
    )
    dh.set_filepath(filepath, name, appendix=False)
    dh.init_empty()

    return dh

# Test dh.apply_ofilter
@pytest.mark.parametrize(
        "tag,batch_size,peak_rms_width,max_search,copy_events", 
        [
            ("", 10, 5, (0.2, 0.4), True),
            ("test1", 10, 5, (0.2, 0.4), False),
            ("test2", 13, 50, (100, 200), True),
            ("test3", 23, 0, (100, 0.5), False),
            ("test4", 23, 0, 0.5, True),
            ("test5", 10, 1, 1000, False),
        ]
    )
def test_apply_ofilter_single_ch(
    tempdir_fnc, 
    tag, 
    batch_size,
    peak_rms_width,
    max_search,
    copy_events,
    ):
    dh1 = create_dh(
        tempdir_fnc.name, 
        name="dh1",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )

    dh1.trigger_zscore(
        s, 
        trigger_channels=["Ch0"],
        testpulse_channels=["TP0"],
        copy_events=copy_events,
    )
    n_ev = len(dh1.get_event_iterator("events"))
    n_tp = len(dh1.get_event_iterator("testpulses"))

    dh1.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        tag=tag,
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
    )
    dh1.apply_ofilter(
        "testpulses", 
        of=of[0], 
        sev=sev[0],
        tag=tag,
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        with_processing=vai.RemoveBaseline(),
    )
    ds = f"of_ph-{tag}" if tag else "of_ph"
    
    assert dh1[f"events/{ds}"].shape == (1, n_ev)
    assert dh1[f"testpulses/{ds}"].shape == (1, n_tp)

    dh1.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        tag=tag+"_on_stream",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        on_stream=True,
    )
    ds = f"of_ph-{tag+'_on_stream'}" if tag else "of_ph-_on_stream"
    assert dh1[f"events/{ds}"].shape == (1, n_ev)

    dh2 = create_dh(
        tempdir_fnc.name, 
        name="dh2",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )
    dh3 = create_dh(
        tempdir_fnc.name, 
        name="dh3",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )
    for dh in [dh2, dh3]:
        dh.trigger_zscore(
            s, 
            trigger_channels=["Ch0"],
            testpulse_channels=["TP0"],
        )

    ai.data.combine_h5(
        "combined", 
        ["dh2", "dh3"], 
        src_dir=tempdir_fnc.name,
        out_dir=tempdir_fnc.name,
        groups_combine=["events", "testpulses"],
    )
    dh_combined = ai.DataHandler(
        record_length=dh1.record_length,
        sample_frequency=dh1.sample_frequency,
        nmbr_channels=1
    )
    dh_combined.set_filepath(tempdir_fnc.name, "combined", appendix=False)

    n_ev = len(dh_combined.get_event_iterator("events"))
    n_tp = len(dh_combined.get_event_iterator("testpulses"))
    
    dh_combined.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        tag=tag+"_combined",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        on_stream=True,
    )
    dh_combined.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        tag=tag+"_combined_with_processing",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        on_stream=True,
        with_processing=[vai.RemoveBaseline()],
    )

# Test dh.apply_ofilter
@pytest.mark.parametrize(
        "tag,batch_size,peak_rms_width,max_search,relative_to,copy_events", 
        [
            ("", 10, 5, (0.2, 0.4), None, False),
            ("test1", 10, 5, [(0.2, 0.4), -10], [None, 0], False),
            ("test2", 13, 50, [-100, (0.2, 0.4)], [1, None], False),
            ("test3", 13, 50, [-100, (0.2, 0.4)], [1, None], True),
        ]
    )
def test_apply_ofilter_double_ch(
    tempdir_fnc, 
    tag, 
    batch_size,
    peak_rms_width,
    max_search,
    relative_to,
    copy_events,
    ):
    # One datahandler that is used to store triggered data.
    dh1 = create_dh(
        tempdir_fnc.name, 
        name="dh1",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=2,
    )

    dh1.trigger_zscore(
        s, 
        trigger_channels=["Ch0"],
        passive_channels=["Ch1"],
        testpulse_channels=["TP0", "TP1"],
        copy_events=copy_events,
    )
    n_ev = len(dh1.get_event_iterator("events"))
    n_tp = len(dh1.get_event_iterator("testpulses"))

    # Apply filter to both channels (events).
    dh1.apply_ofilter(
        "events", 
        of=[of[0], of[1]], 
        sev=[sev[0], sev[1]],
        tag=tag,
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        relative_to=relative_to,
    )
    # Apply filter to both channels (testpulses).
    dh1.apply_ofilter(
        "testpulses", 
        of=[of[0], of[1]], 
        sev=[sev[0], sev[1]],
        tag=tag,
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        relative_to=relative_to,
        with_processing=[vai.RemoveBaseline()]
    )
    ds = f"of_ph-{tag}" if tag else "of_ph"
    
    assert dh1[f"events/{ds}"].shape == (2, n_ev)
    assert dh1[f"testpulses/{ds}"].shape == (2, n_tp)

    # Apply filter to both channels (extended to stream).
    dh1.apply_ofilter(
        "events", 
        of=[of[0], of[1]], 
        sev=[sev[0], sev[1]],
        tag=tag+"_on_stream",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        on_stream=True,
        relative_to=relative_to,
    )
    ds = f"of_ph-{tag+'_on_stream'}" if tag else "of_ph-_on_stream"
    assert dh1[f"events/{ds}"].shape == (2, n_ev)

    # Apply filter to channel 0 only.
    dh1.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        tag=tag+"_single0",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        only_channels=0,
    )
    ds = f"of_ph-{tag+'_single0'}" if tag else "of_ph-_single0"
    assert dh1[f"events/{ds}"].shape == (2, n_ev)
    assert np.allclose(dh1[f"events/{ds}"][1], -404)

    # Apply filter to channel 1 only.
    dh1.apply_ofilter(
        "events", 
        of=of[1], 
        sev=sev[1],
        tag=tag+"_single1",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        only_channels=1,
    )
    ds = f"of_ph-{tag+'_single1'}" if tag else "of_ph-_single1"
    assert dh1[f"events/{ds}"].shape == (2, n_ev)
    assert np.allclose(dh1[f"events/{ds}"][0], -404)

    # Create two new datahandlers to check if combination also works
    dh2 = create_dh(
        tempdir_fnc.name, 
        name="dh2",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=2,
    )
    dh3 = create_dh(
        tempdir_fnc.name, 
        name="dh3",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=2,
    )
    for dh in [dh2, dh3]:
        dh.trigger_zscore(
            s, 
            trigger_channels=["Ch0"],
            passive_channels=["Ch1"],
            testpulse_channels=["TP0", "TP1"],
        )

    ai.data.combine_h5(
        "combined", 
        ["dh2", "dh3"], 
        src_dir=tempdir_fnc.name,
        out_dir=tempdir_fnc.name,
        groups_combine=["events", "testpulses"],
    )
    dh_combined = ai.DataHandler(
        record_length=dh1.record_length,
        sample_frequency=dh1.sample_frequency,
        nmbr_channels=2,
    )
    dh_combined.set_filepath(tempdir_fnc.name, "combined", appendix=False)

    n_ev = len(dh_combined.get_event_iterator("events"))
    n_tp = len(dh_combined.get_event_iterator("testpulses"))
    
    dh_combined.apply_ofilter(
        "events", 
        of=[of[0], of[1]], 
        sev=[sev[0], sev[1]],
        tag=tag+"_combined",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        on_stream=True,
        relative_to=relative_to,
    )
    dh_combined.apply_ofilter(
        "events", 
        of=[of[0], of[1]], 
        sev=[sev[0], sev[1]],
        tag=tag+"_combined_with_processing",
        batch_size=batch_size,
        peak_rms_width=peak_rms_width,
        max_search=max_search,
        on_stream=True,
        relative_to=relative_to,
        with_processing=vai.RemoveBaseline(),
    )

# Test dh.apply_ofilter
def test_apply_ofilter_triple_ch(tempdir_fnc):
    dh = create_dh(
        tempdir_fnc.name, 
        name="dh1",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=3,
    )

    dh.trigger_zscore(
        s, 
        trigger_channels=["Ch0"],
        passive_channels=["Ch1", "Ch2"],
    )
    n_ev = len(dh.get_event_iterator("events"))

    # All three channels independently.
    dh.apply_ofilter(
        "events", 
        of=[of[0], of[1], of[1]], 
        sev=[sev[0], sev[1], sev[1]],
        tag="independent",
        max_search=(0.2, 0.4),
        relative_to=None,
    )
    out = dh["events/of_ph-independent"]
    assert out.shape == (3, n_ev)

    # First two 2d, last relative.
    dh.apply_ofilter(
        "events", 
        of=[of[0], of[1], of[1]], 
        sev=[sev[0], sev[1], sev[1]],
        tag="2d_1d",
        max_search=[(0.2, 0.4), 100],
        relative_to=[None, 0],
        filter_groups=[(0, 1), 2]
    )
    out = dh["events/of_ph-2d_1d"]
    assert out.shape == (3, n_ev)
    assert np.array_equal(out[0], out[1])
    assert not np.array_equal(out[1], out[2])

    # Only last two 2d.
    dh.apply_ofilter(
        "events", 
        of=[of[0], of[1]], 
        sev=[sev[0], sev[1]],
        tag="2d",
        filter_groups=[(0, 1)],
        only_channels=[1, 2],
    )
    out = dh["events/of_ph-2d"]
    assert out.shape == (3, n_ev)
    assert np.array_equal(out[1], out[2])
    assert np.allclose(out[0], -404)

    # First and last (inverted order), second relative.
    dh.apply_ofilter(
        "events", 
        of=[of[0], of[1], of[1]], 
        sev=[sev[0], sev[1], sev[1]],
        tag="2d_chaos",
        filter_groups=[1, (2, 0)],
        relative_to=[1, None],
        max_search=[-13, (0.2, 0.4)],
    )
    out = dh["events/of_ph-2d_chaos"]
    assert out.shape == (3, n_ev)
    assert np.array_equal(out[0], out[2])
    assert not np.array_equal(out[0], out[1])

    # Only single channel.
    dh.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        tag="single",
        only_channels=2,
    )
    out = dh["events/of_ph-single"]
    assert out.shape == (3, n_ev)
    assert np.array_equal(out[0], out[1])
    assert np.allclose(out[0], -404)
    assert not np.allclose(out[2], -404)

# Test dh.apply_ofilter
def test_apply_ofilter_extend_fails(tempdir_fnc):
    dh1 = create_dh(
        tempdir_fnc.name, 
        name="dh1",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )

    dh1.include_event_iterator(
        "events",
        s.get_event_iterator(
            "Ch0",
            record_length=record_length,
            inds=[10*record_length, len(s) - record_length - record_length//2],
        )
    )

    # Check if the error is raised by the iterator ...
    with pytest.raises(IndexError):
        dh1.get_event_iterator("events", prefer_external=True).with_extended_window()

    # ... but is handled correctly by the datahandler function.
    dh1.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        on_stream=True,
    )
    assert dh1["events/of_ph"].shape == (1, 2)
    assert dh1["events/of_rms", 0][-1] == -404.

    # IDENTICAL CHECKS FOR COMBINED DATAHANDLER
    dh2 = create_dh(
        tempdir_fnc.name, 
        name="dh2",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )
    dh3 = create_dh(
        tempdir_fnc.name, 
        name="dh3",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )
    for dh in [dh2, dh3]:
        dh.include_event_iterator(
            "events",
            s.get_event_iterator(
                "Ch0",
                record_length=record_length,
                inds=[10*record_length, len(s) - record_length - record_length//2],
            )
        )

    ai.data.combine_h5(
        "combined", 
        ["dh2", "dh3"], 
        src_dir=tempdir_fnc.name,
        out_dir=tempdir_fnc.name,
        groups_combine=["events"],
    )
    dh_combined = ai.DataHandler(
        record_length=dh1.record_length,
        sample_frequency=dh1.sample_frequency,
        nmbr_channels=1
    )
    dh_combined.set_filepath(tempdir_fnc.name, "combined", appendix=False)

    # Check if the error is raised by the iterator ...
    with pytest.raises(IndexError):
        dh_combined.get_event_iterator("events", prefer_external=True).with_extended_window()

    # ... but is handled correctly by the datahandler function.
    dh_combined.apply_ofilter(
        "events", 
        of=of[0], 
        sev=sev[0],
        on_stream=True,
    )
    assert dh_combined["events/of_ph"].shape == (1, 4)
    assert dh_combined["events/of_rms", 0][1] == -404.
    assert dh_combined["events/of_rms", 0][3] == -404.

def test_apply_ofilter_pulse_sim(tempdir_fnc):
    dh = create_dh(
        tempdir_fnc.name, 
        name="dh",
        record_length=record_length, 
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )
    
    N_sim = 1000
    md = vai.MockData(record_length=record_length)
    of, sev = md.of[0], md.sev

    dh.efficiency_sim_trigger_of(
        sim_ts=np.sort(
            sp.stats.randint.rvs(
                s.time[0] + 10*s.dt_us*record_length, 
                s.time[-1] - 10*s.dt_us*record_length, 
                size=N_sim
            )
        ),
        sim_phs=[
            sp.stats.uniform.rvs(size=N_sim),
            sp.stats.uniform.rvs(size=N_sim),
        ], 
        stream=s,
        trigger_channels=["Ch0"],
        passive_channels=["Ch1"],
        testpulse_channels=["TP0", "TP1"],
        thresholds=[0.01],
        of=of,
        sev=sev,
        record_placement=3,
    )

    # Once normally
    dh.apply_ofilter(
        "events-eff-sim",
        of=of,
        sev=sev[0],
        only_channels=0,
    )
    # Once on stream
    dh.apply_ofilter(
        "events-eff-sim",
        of=of,
        sev=sev[0],
        only_channels=0,
        on_stream=True,
        tag="on_stream",
    )

# Test dh.calc_shape_indicator
@pytest.mark.parametrize("tag,batch_size", [("", 10), ("test1", 13)])
def test_calc_shape_indicator_single_ch(tempdir_fnc, tag, batch_size):
    dh = create_dh(
        tempdir_fnc.name,
        name="dh1",
        record_length=record_length,
        sample_frequency=s.sample_frequency,
        n_ch=1,
    )
    dh.trigger_zscore(
        s,
        trigger_channels=["Ch0"],
        testpulse_channels=["TP0"],
    )
    n_ev = len(dh.get_event_iterator("events"))

    dh.calc_shape_indicator(
        "events",
        of=of[0],
        sev=sev[0],
        nps=md.nps[0],
        tag=tag,
        batch_size=batch_size,
        with_processing=vai.RemoveBaseline(),
    )
    ds = f"shape_indicator-{tag}" if tag else "shape_indicator"
    out = dh[f"events/{ds}"]
    assert out.shape == (1, n_ev)

    # Same result as the event function applied directly
    f = vai.ShapeIndicator(of=of[0], sev=sev[0], nps=md.nps[0])
    expected = np.array(
        vai.apply(
            f,
            dh.get_event_iterator("events")[0].with_processing(vai.RemoveBaseline()),
        )
    )
    assert np.allclose(out[0], expected, equal_nan=True)

    # Objects with a timebase that differs from the one of the DataHandler are rejected
    with pytest.raises(ValueError):
        dh.calc_shape_indicator(
            "events",
            of=of[0],
            sev=sev[0],
            nps=vai.NPS(np.array(md.nps[0]), dt_us=2*dh.dt_us),
        )

    # So are plain arrays
    with pytest.raises(TypeError):
        dh.calc_shape_indicator("events", of=np.array(of[0]), sev=sev[0], nps=md.nps[0])

# Test dh.calc_shape_indicator
def test_calc_shape_indicator_double_ch(tempdir_fnc):
    dh = create_dh(
        tempdir_fnc.name,
        name="dh1",
        record_length=record_length,
        sample_frequency=s.sample_frequency,
        n_ch=2,
    )
    dh.trigger_zscore(
        s,
        trigger_channels=["Ch0"],
        passive_channels=["Ch1"],
        testpulse_channels=["TP0", "TP1"],
    )
    n_ev = len(dh.get_event_iterator("events"))

    # Both channels
    dh.calc_shape_indicator(
        "events",
        of=[of[0], of[1]],
        sev=[sev[0], sev[1]],
        nps=[md.nps[0], md.nps[1]],
        with_processing=vai.RemoveBaseline(),
    )
    assert dh["events/shape_indicator"].shape == (2, n_ev)
    assert not np.allclose(dh["events/shape_indicator"], -404)

    # Multi-channel objects give the same result as lists of single-channel objects
    dh.calc_shape_indicator(
        "events",
        of=of,
        sev=sev,
        nps=md.nps,
        tag="multi",
        with_processing=vai.RemoveBaseline(),
    )
    assert np.allclose(
        dh["events/shape_indicator-multi"], dh["events/shape_indicator"], equal_nan=True
    )

    # Channel 0 only
    dh.calc_shape_indicator(
        "events",
        of=of[0],
        sev=sev[0],
        nps=md.nps[0],
        tag="single0",
        only_channels=0,
        with_processing=vai.RemoveBaseline(),
    )
    out = dh["events/shape_indicator-single0"]
    assert out.shape == (2, n_ev)
    assert np.allclose(out[1], -404)
    assert np.allclose(out[0], dh["events/shape_indicator"][0], equal_nan=True)

    # Channel 1 only
    dh.calc_shape_indicator(
        "events",
        of=of[1],
        sev=sev[1],
        nps=md.nps[1],
        tag="single1",
        only_channels=1,
        with_processing=vai.RemoveBaseline(),
    )
    out = dh["events/shape_indicator-single1"]
    assert out.shape == (2, n_ev)
    assert np.allclose(out[0], -404)
    assert np.allclose(out[1], dh["events/shape_indicator"][1], equal_nan=True)
