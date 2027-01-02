"""pwl with store_every > 1: what the engine accumulates is every step's; stored-row
integrals are refused (review 2026-12-11z, core item 1).

A 24 V buck at dt = 1 us, 100 kHz, D = 0.5: at store_every = 10 the stored interval is
the PWM period, so the stored rows all sit at the same phase. res.avg('v(sw)') read
-0.020 V for 11.977 V and device_loss_summary S1 5.1e-7 W for 0.090 W; both integrate
the stored rows and now refuse a decimated pwl run by name. The kernel's own records
(commutation events, re-initialisations) and the in-loop Recorder see every step.
"""
import warnings

import numpy as np
import pytest

import pulsim as p


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "0", 24.0)
    b.add_switch("S1", "in", "sw", g_on=100.0, g_off=1e-9)
    b.add_diode("D1", "0", "sw", g_on=100.0, g_off=1e-9, V_th=0.0)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "0", 100e-6)
    b.add_resistor("R1", "out", "0", 5.0)
    return b


def _run(n, b=None, **kw):
    b = b or _buck()   # one builder for runs compared bit for bit (fuzzplug perturbs each build)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, 1e-6, engine="pwl", switch_fn=p.make_pwm_switch_fn(100e3, 0.5, 0, 2),
                       store_every=n, **kw)
    return b, r


@pytest.mark.parametrize("n", [2, 10, 97])
def test_stored_row_integrals_refuse_a_decimated_pwl_run(n):
    b, r = _run(n)
    assert r.store_every == n
    for read in (lambda: r.avg("v(sw)"), lambda: r.rms("i(L1)"), lambda: r.integral("i(L1)"),
                 lambda: r.minmax("v(sw)"), lambda: p.device_loss_summary(b, r)):
        with pytest.raises(p.UnsupportedError, match="store_every") as e:
            read()
        assert e.value.feature == "store_every"


@pytest.mark.parametrize("n", [2, 10, 97])
def test_engine_records_and_in_loop_windows_do_not_depend_on_store_every(n):
    rec = lambda: [p.Recorder("w", ["v(sw)", "i(L1)"], keep="none", windows=[(1e-3, 2e-3)])]  # noqa: E731
    b1, r1 = _run(1, recorders=rec())
    bn, rn = _run(n, b1, recorders=rec())
    assert r1.store_every == 1
    # the stored rows are every n-th row of the full run
    np.testing.assert_array_equal(np.asarray(rn.times), np.asarray(r1.times)[::n][: len(rn.times)])
    ev = lambda r: [(c.t_estimated, c.branch_id, c.new_state) for c in r.commutation_events]  # noqa: E731
    assert ev(rn) == ev(r1)
    assert [(q.kind, q.t) for q in rn.reinit_records] == [(q.kind, q.t) for q in r1.reinit_records]
    for probe, ref in (("v(sw)", 11.977), ("i(L1)", 2.30)):
        w1 = r1.recorded["w"].windows[probe]["avg"][0]
        wn = rn.recorded["w"].windows[probe]["avg"][0]
        assert wn == pytest.approx(w1, rel=1e-12, abs=1e-12), probe
        assert w1 == pytest.approx(ref, rel=2e-3), probe
    assert r1.avg("v(sw)", 1e-3) == pytest.approx(r1.recorded["w"].windows["v(sw)"]["avg"][0], rel=1e-9)
