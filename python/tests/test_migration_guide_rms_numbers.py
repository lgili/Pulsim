"""The numbers behind the `docs/migration-guide.md` KPI change (``res.rms`` in place of
``np.sqrt(np.mean(v**2))``), recorded in add-probes-and-recorders 4.4.

24 V through 10 ohm into 1 uF || 1 mH to ground, 1 ms. Without ``dt`` the run is
``trbdf2``: its samples cluster where the solution moves, so the sample RMS reads
5.479 V where the time-weighted one reads 5.3665 V; ``pwl`` at ``dt`` = 1e-7 reads
5.3666 V (sample 5.3663 V, its uniform grid).
"""
import warnings

import numpy as np
import pytest

import pulsim as p


def _run(**kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_resistor("R", "vin", "vout", 10.0)
    b.add_capacitor("C", "vout", "gnd", 1e-6)
    b.add_inductor("L1", "vout", "gnd", 1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end=1e-3, **kw)
    v = np.asarray(res.v("vout"))
    return res.engine_used, float(res.rms("v(vout)")), float(np.sqrt(np.mean(v**2)))


# Measured 2026-12-11: rms / sample rms; spread over fuzz seeds 0..20 <= 3.7e-13 relative
@pytest.mark.parametrize("kw,engine,rms,sample", [
    ({}, "trbdf2", 5.366471, 5.479411),
    ({"dt": 1e-7}, "pwl", 5.366565, 5.366301),
])
def test_the_migration_guide_rms_numbers(kw, engine, rms, sample):
    eng, r, s = _run(**kw)
    assert eng == engine
    assert r == pytest.approx(rms, rel=1e-5)
    assert s == pytest.approx(sample, rel=1e-5)


def test_the_time_weighted_rms_agrees_across_engines_and_the_sample_one_does_not():
    _, r_var, s_var = _run()
    _, r_fix, _ = _run(dt=1e-7)
    assert abs(r_var / r_fix - 1) < 1e-4          # 1.8e-5 measured
    assert s_var / r_fix - 1 > 0.01               # +2.1 % measured
