"""A pwl result stored with store_every > 1: every helper given the RESULT refuses it
(as res.avg does); a 1 us buck at m=10 read v(sw) -0.020 V for 11.977 V."""
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim.harmonic import analyze_harmonics
from pulsim.hysteresis import core_loss_jiles_atherton


def _run(n):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "0", 24.0)
    b.add_switch("S1", "in", "sw", g_on=100.0, g_off=1e-9)
    b.add_diode("D1", "0", "sw", g_on=100.0, g_off=1e-9, V_th=0.0)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "0", 100e-6)
    b.add_resistor("R1", "out", "0", 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, 2e-4, 1e-6, engine="pwl", store_every=n,
                          switch_fn=p.make_pwm_switch_fn(100e3, 0.5, 0, 2))


@pytest.fixture(scope="module")
def dec():
    return _run(10)


@pytest.mark.parametrize("call", [
    lambda r: p.steady_state_stats(r, np.asarray(r.v("sw")), t_from=1e-4),
    lambda r: p.steady_state_stats(r, "sw", t_from=1e-4),
    lambda r: p.with_event_limits(r),
    lambda r: analyze_harmonics(r, period=1e-5),
    lambda r: core_loss_jiles_atherton(r, inductor_branch_id=0, builder=None, params=None,
                                       N_turns=1, l_m=1.0, A_core=1.0),
], ids=["stats_array", "stats_name", "event_limits", "harmonics", "jiles_atherton"])
def test_decimated_pwl_result_is_refused(dec, call):
    with pytest.raises(p.UnsupportedError, match="store_every"):
        call(dec)


def test_full_rate_result_is_accepted():
    r = _run(1)
    assert p.steady_state_stats(r, np.asarray(r.v("sw")), t_from=1e-4).mean > 11.0  # not the -0.020 of aliased rows
    p.with_event_limits(r)
    analyze_harmonics(r, period=1e-5)
