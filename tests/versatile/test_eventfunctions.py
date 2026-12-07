from functools import partial

import numpy as np
import pytest
import scipy as sp

from cait.versatile import (BoxCarSmoothing, CalcMP, Downsample, FitBaseline,
                            MainParameters, MockData, NPS, NPeaks, OF, OFPulseHeight,
                            OptimumFiltering, Preview, RemoveBaseline, SEV,
                            SaturationTime, ShapeIndicator, TemplateFit, TemplateFit_FQLC,
                            TemplateFitCorrelated, TriggerSurvival,
                            TukeyWindow, apply, trigger_of, trigger_zscore)
from cait.versatile.iterators import PulseSimIterator

RECORD_LENGTH = 2**14
N_EVENTS = 100

mock = MockData(record_length=RECORD_LENGTH, n_events=N_EVENTS)
it1 = mock.get_event_iterator(batch_size=1)
it2 = mock.get_event_iterator(batch_size=13)
it3 = mock.get_event_iterator(batch_size=N_EVENTS-1)

bcs = BoxCarSmoothing()
ds = Downsample(2)
rmbl = RemoveBaseline()
tf = TukeyWindow()
calcmp = CalcMP()

calcmp_scalar = CalcMP(dt_us=mock.dt_us)
fbl = FitBaseline()
mp = MainParameters()
mp_scalar = MainParameters(dt_us=mock.dt_us)
mp_int = MainParameters(peak_loc=it1.record_length//4)
mp_float = MainParameters(peak_loc=1/4)

@pytest.mark.parametrize(
        "fnc", 
        [
            TriggerSurvival, 
            TemplateFitCorrelated,
            TemplateFit_FQLC,
            TemplateFit,
            SaturationTime,
            ShapeIndicator,
            OFPulseHeight,
            NPeaks,
            MainParameters,
            FitBaseline,
        ],
)
def test_scalar_function(fnc):
    fnc.names()
    fnc.dtypes()

@pytest.mark.parametrize("fnc", [bcs, ds, rmbl, tf, calcmp, mp, mp_int, mp_float])
def test_batches_processing(fnc):
    # Double channel
    out1 = np.array(apply(fnc, it1))
    out2 = np.array(apply(fnc, it2))
    out3 = np.array(apply(fnc, it3))

    assert out1.shape == out2.shape
    assert out2.shape == out3.shape

    # Single channel
    out1 = np.array(apply(fnc, it1[0]))
    out2 = np.array(apply(fnc, it2[0]))
    out3 = np.array(apply(fnc, it3[0]))

    assert out1.shape == out2.shape
    assert out2.shape == out3.shape

def test_batches_of():
    of1 = OptimumFiltering(mock.of[0])
    of2 = OptimumFiltering(mock.of)

    # Double channel
    out1 = apply(of2, it1)
    out2 = apply(of2, it2)
    out3 = apply(of2, it3)

    assert out1.shape == out2.shape
    assert out2.shape == out3.shape

    # Single channel
    out1 = apply(of1, it1[0])
    out2 = apply(of1, it2[0])
    out3 = apply(of1, it3[0])

    assert out1.shape == out2.shape
    assert out2.shape == out3.shape

@pytest.mark.parametrize("fnc", [calcmp_scalar, fbl, mp_scalar])
def test_batches_scalar(fnc):
    # Double channel
    out1 = apply(fnc, it1)
    out2 = apply(fnc, it2)
    out3 = apply(fnc, it3)

    assert len(out1) == len(out2)
    assert len(out2) == len(out3)

    # Single channel
    out1 = apply(fnc, it1[0])
    out2 = apply(fnc, it2[0])
    out3 = apply(fnc, it3[0])

    assert len(out1) == len(out2)
    assert len(out2) == len(out3)

def test_trigger_survival():
    mock = MockData(record_length=RECORD_LENGTH)
    sev, of = mock.sev[0], mock.of[0]
    it = MockData(record_length=6*RECORD_LENGTH).get_event_iterator()[0]

    padded_sev = np.zeros(6*RECORD_LENGTH)
    padded_sev[3*RECORD_LENGTH:4*RECORD_LENGTH] = np.array(sev)

    sim_phs = sp.stats.uniform.rvs(size=len(it))
    it2 = PulseSimIterator(it, sev=padded_sev, pulse_heights=sim_phs)

    f1 = TriggerSurvival(
        trigger_fnc=partial(trigger_of, of=of, threshold=0.1),
        target_ind=np.argmax(padded_sev),
        tolerance_samples=10
    )
    f2 = TriggerSurvival(
        trigger_fnc=partial(trigger_zscore, record_length=RECORD_LENGTH, threshold=5),
        target_ind=np.argmax(padded_sev),
        tolerance_samples=10
    )

    Preview(it2, f1, backend="plotly")
    Preview(it2, f2, backend="plotly")

    out1 = np.array(apply(f1, it2))
    out2 = np.array(apply(f1, it2.with_batchsize(13)))
    out3 = np.array(apply(f2, it2))
    out4 = np.array(apply(f2, it2.with_batchsize(13)))

    assert all(x.shape==y.shape for x,y in zip(out1, out2))
    assert all(x.shape==y.shape for x,y in zip(out3, out4))

def test_shape_indicator():
    # The timebase is taken from the objects
    f = ShapeIndicator(of=mock.of[0], sev=mock.sev[0], nps=mock.nps[0])
    # Same arrays, but declared with a doubled timebase: the sampling frequency
    # halves, so the NPS conversion (N = PSD * fs / (2 M)) halves the noise power
    # per bin and therefore the noise variance sigma_L^2. The SI is inversely
    # proportional to sigma_L^2, so it must double. This checks that the SI uses
    # the timebase of the objects.
    dt2 = 2*mock.dt_us
    f_dt2 = ShapeIndicator(
        of=OF(np.array(mock.of[0]), dt_us=dt2),
        sev=SEV(np.array(mock.sev[0]), dt_us=dt2),
        nps=NPS(np.array(mock.nps[0]), dt_us=dt2),
    )

    it = it1[0].with_processing(rmbl)
    out1 = np.array(apply(f, it))
    out2 = np.array(apply(f, it2[0].with_processing(rmbl)))
    out3 = np.array(apply(f, it3[0].with_processing(rmbl)))

    assert out1.shape == (N_EVENTS,)
    assert np.all(np.isfinite(out1))
    assert np.all(out1 > 0)

    # Result does not depend on the batch size
    assert np.allclose(out1, out2)
    assert np.allclose(out1, out3)

    assert np.allclose(apply(f_dt2, it), 2*out1)

    Preview(it, f, backend="plotly")

def test_shape_indicator_preview_state():
    sev = np.array(mock.sev[0])
    f = ShapeIndicator(of=mock.of[0], sev=mock.sev[0], nps=mock.nps[0])

    valid = 0.5*sev
    invalid = np.concatenate([np.zeros(RECORD_LENGTH - 10), np.ones(10)])

    # The preview of an invalid event does not show the fit of the previous event ...
    assert np.isfinite(f.preview(valid)["line"]["best-fit template"][1]).any()
    assert np.isnan(f.preview(invalid)["line"]["best-fit template"][1]).all()

    # ... and the SI of a call does not depend on the previous event
    assert np.isnan(f(invalid))
    assert np.isfinite(f(valid))
    assert np.isnan(f(invalid))

def test_shape_indicator_sev():
    # The SEV itself (at any amplitude) is fitted perfectly by the filtered template,
    # so its SI is deterministic: zero.
    f = ShapeIndicator(of=mock.of[0], sev=mock.sev[0], nps=mock.nps[0])
    sev = np.array(mock.sev[0])

    for scale in (0.5, 1, 3):
        assert np.isclose(f(scale*sev), 0, atol=1e-12)

def test_shape_indicator_shape_sensitivity():
    f = ShapeIndicator(of=mock.of[0], sev=mock.sev[0], nps=mock.nps[0])
    sev = np.array(mock.sev[0])

    # An event that has exactly the shape of the standard event is fitted
    # perfectly, a spike on top of it is not.
    event = 0.5*sev
    spiky = event.copy()
    spiky[RECORD_LENGTH//4 + 400] += 3*sev.max()

    assert f(event) < f(spiky)

    # Fit window outside of the record window
    assert np.isnan(f(np.concatenate([np.zeros(RECORD_LENGTH - 10), np.ones(10)])))

def test_shape_indicator_errors():
    sev, of, nps = mock.sev[0], mock.of[0], mock.nps[0]

    # Plain arrays instead of OF, SEV and NPS objects
    with pytest.raises(TypeError):
        ShapeIndicator(of=np.array(of), sev=sev, nps=nps)
    with pytest.raises(TypeError):
        ShapeIndicator(of=of, sev=np.array(sev), nps=nps)
    with pytest.raises(TypeError):
        ShapeIndicator(of=of, sev=sev, nps=np.array(nps))

    # Timebases that do not match
    with pytest.raises(ValueError):
        ShapeIndicator(of=of, sev=sev, nps=NPS(np.array(nps), dt_us=2*mock.dt_us))

    # Shapes that do not match
    with pytest.raises(ValueError):
        ShapeIndicator(of=of, sev=sev[:-2], nps=nps)
    with pytest.raises(ValueError):
        ShapeIndicator(of=OF(np.array(of)[:-1], dt_us=mock.dt_us), sev=sev, nps=nps)

    # Several channels at once are not supported
    with pytest.raises(ValueError):
        ShapeIndicator(of=mock.of, sev=mock.sev, nps=mock.nps)
    f = ShapeIndicator(of=of, sev=sev, nps=nps)
    with pytest.raises(ValueError):
        f(np.zeros((2, RECORD_LENGTH)))
