"""engine='dsed' with an output grid (dt, output_rtol=0; dt_out keeps 100/dt_max) must not collapse
real transients as parasitic ones: on a circuit with exact steps the projection
threshold is the output rule's (modes faster than 1e-6 of the time between time
events), not 100/dt_max. With 100/dt_max a 1-ns rectifier turn-off transient and
even a 30-ns RC charge were projected instantly, and their energy booked whole to
the commutating switch."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

import pulsim as p

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def _losses(b, fn, t_end, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, switch_fn=fn, engine="dsed", **kw)
        s = {e["name"]: e["P_avg"] + (e.get("P_impulse_avg") or 0.0)
             for e in p.device_loss_summary(b, r, switch_fn=fn) if "P_avg" in e}
    return r, s


@pytest.mark.parametrize("dt", [1e-7, 1e-6])
def test_forward_rectifier_loss_does_not_depend_on_dt(dt):
    sys.path[:0] = [str(BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(BENCH / "circuits/switching/isolated/forward_converter.yaml")
    b, fn, _ = case.build()
    _, ref = _losses(b, fn, 4e-4)
    b, fn, _ = case.build()
    _, got = _losses(b, fn, 4e-4, dt=dt)
    # measured 6e-5 (dt = 1e-7) and 1.4e-4 (1e-6, the switch); the defect read the
    # rectifier 87 % low (0.113 W for 0.841 W) and the switch 6 % high
    for name in ("D_rect", "SW"):
        assert got[name] == pytest.approx(ref[name], rel=1e-3), name


def test_rc_charge_is_not_a_parasitic_collapse_with_output_rtol_0():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "a", 1e3, 1e-9)
    b.add_resistor("R", "a", "c", 1.0)
    b.add_capacitor("C", "c", "gnd", 30e-9)   # tau = 30 ns, below dt_max / 100 = 100 ns
    b.add_resistor("Rd", "c", "gnd", 10.0)
    b.add_diode("D", "gnd", "c", 1e3, 1e-9)   # never conducts: the event-driven route
    fn = p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    r, s = _losses(b, fn, 1e-4, output_rtol=0.0)
    # the defect projected the charge at every edge (dW of mJ per record) and read the
    # switch's loss -0.111 W (no grid: +5.7e-4 W)
    assert sum(abs(x.dW) for x in r.reinit_records) < 1e-12
    assert s["S"] > 0.0


@pytest.mark.parametrize("dt", [1e-8, 1e-7])
def test_psfb_conductance_twin_runs_with_dt(tmp_path, dt):
    """The phase-shifted bridge at g_on = 1e6 S: with dt the root locator's exact-zero
    rule (zero is a root) left D_HS_A OFF at +0.83 V and the law check refused the run
    (1.00997 ms). Oracle: the run without a grid, 24.071417 V (dt runs read 24.0714237,
    rel 3e-7; dt_out 24.0714237)."""
    import numpy as np
    sys.path[:0] = [str(Path(__file__).resolve().parent)]
    from test_release_findings_c import _psfb
    lc, fn = _psfb(tmp_path, "      form: conductance\n      g_on: 1000000.0\n      g_off: 1.0e-9\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(lc.builder, 2e-3, engine="exact", switch_fn=fn, rtol=1e-9, atol=1e-12, dt=dt)
    t = np.asarray(r.times)
    assert p.time_average(t, np.asarray(r.v("vout")), t_from=1.8e-3) == pytest.approx(24.071417, rel=1e-5)
