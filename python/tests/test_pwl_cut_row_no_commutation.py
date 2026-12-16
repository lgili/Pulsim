"""pwl's right limit after a cut that turns on no diode is the row after the collapse.

V 12 V - R 10 ohm - L 100 uH - n - MOSFET (no body diode) to ground; the MOSFET opens at
5 us with i(L) = 0.4722 A. The current can only flow into the OFF conductance, so it
collapses with tau = L*g_off ~ 2e-13 s; the record books that collapse (dW = L*i^2/2). The
row must describe the same instant: i(L) at the leak 12*g_off/(1 + R*g_off) ~ 2.4e-8 A and
v(n) = 12 - R*i ~ 12 V (dsed's row). Before the fix pwl kept the row from before the
collapse, v(n) = i/g_off = 2.36e8 V, because the after-collapse row was published only when
it turned a diode on.
"""
import warnings

import numpy as np
import pytest

import pulsim as p


def _rl_into_mosfet():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_resistor("R", "in", "m", 10.0)
    b.add_inductor("L", "m", "n", 100e-6)
    b.add_mosfet("Q", "n", "gnd")
    k, nsw = b.switch_index_of("Q"), b.graph.num_switches

    def fn(t):
        s = p.SwitchStateMask(nsw)
        s.set(k, t < 5e-6)
        return s
    return b, fn


def test_pwl_cut_row_without_a_commutation_is_after_the_collapse():
    b, fn = _rl_into_mosfet()
    col = {n: i for i, n in enumerate(b.state_var_names())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-5, switch_fn=fn, engine="pwl", dt=1e-7,
                       recorders=[p.Recorder("ev", [], event_rows=True)])
    ev, q = r.events, b.switch_index_of("Q")
    (k,) = np.flatnonzero(ev.left_masks[:, q] & ~ev.right_masks[:, q])
    assert ev.right_states[k, col["V(n)"]] == pytest.approx(12.0, rel=1e-3)   # 2.361e8 before
    assert abs(ev.right_states[k, col["I(L)"]]) < 1e-6                        # 0.4722 before
    (rec,) = [x for x in r.reinit_records if x.kind == "cut_set"]
    i0 = 1.2 * (1.0 - np.exp(-0.5))
    assert rec.dW == pytest.approx(0.5 * 100e-6 * i0**2, rel=1e-3)
