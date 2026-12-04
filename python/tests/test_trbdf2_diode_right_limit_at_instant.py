"""trbdf2 stores a diode event's right limit AT the located instant.

Before, the stored right limit was the event cascade's last trapezoidal probe, a step h_p
(1e-12 .. 3e-11 s) past the event, so every state had already moved over h_p. Now the
inductor currents and capacitor voltages of the left row are held and the rest of the state
is solved under the new mask at t (k + 1 back-substitutions with the probe's own factor, a
k x k elimination; k = the L/C count).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

from .test_result_i_all_kinds import _bridge_rl

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"


def _limits(res, width):
    idx = np.asarray(res.right_limit_index, dtype=np.int64)
    rs = np.asarray(res.right_limit_states, dtype=float).reshape(len(idx), width)
    return idx, rs


def test_half_wave_rl_turn_off_right_limit_is_the_state_at_the_instant():
    """diode_half_wave_rl_load (10 V / 50 Hz, D1 g_off 1e-6 S, 10 ohm + 1 mH): at each D1
    turn-off the state at t keeps I(L1) and reads V(out) = Vin(t) - I(L1)/g_off, the start of
    the 1 ns g_off transient (the exact truth starts it at -0.31385 V). The probe h_p past t
    had moved I(L1) by 7.8e-9 A and V(out) by 7.8e-3 V (measured 2026-12-03); now 0 A and
    2.3e-12 V. Against the exact engine (``dsed``, whose own right limit is the projected,
    settled -3.1e-6 V): its I(L1) at its located instant, read through the same closed form,
    is 3.6e-6 V away (the 1.2e-9 s between the two located instants times dVin/dt = 3.1e3
    V/s). Bounds: I(L1) 1e-12 A (a miss is 7.8e-9 A), V(out) 2e-5 V against the closed form
    and the exact engine (a miss is 7.8e-3 V, 400 times the bound; the bound is five times
    the instant offset's share)."""
    pytest.importorskip("yaml")
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
    import v1_reader

    case = v1_reader.load(ROOT / "circuits/diodes/diode_half_wave_rl_load.yaml")
    names = case.build()[0].state_var_names()
    c = {n: k for k, n in enumerate(names)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr, ex = case.run("trbdf2"), case.run("dsed")
    g_off = 1e-6

    def vin(t):
        return 10.0 * np.sin(2 * np.pi * 50.0 * t)

    t, X = np.asarray(tr.times), np.asarray(tr.states)
    idx, rs = _limits(tr, X.shape[1])
    ex_idx = np.asarray(ex.right_limit_index, dtype=np.int64)   # its event rows
    te = np.asarray(ex.times)[ex_idx]
    xe = np.asarray(ex.states)[ex_idx]
    off = [(k, r) for k, r in zip(idx.tolist(), rs) if r[c["V(out)"]] < -0.1]   # turn-offs
    assert len(off) >= 3
    for k, r in off:
        il = X[k, c["I(L1)"]]
        assert abs(r[c["I(L1)"]] - il) <= 1e-12, (t[k], r[c["I(L1)"]], il)
        v_at = vin(t[k]) - il / g_off
        assert abs(r[c["V(out)"]] - v_at) <= 2e-5, (t[k], r[c["V(out)"]], v_at)
        # the exact engine's left limit at its own located instant
        j = int(np.argmin(np.abs(te - t[k])))
        assert abs(te[j] - t[k]) <= 1e-8, (t[k], te[j])
        v_ex = vin(te[j]) - float(xe[j, c["I(L1)"]]) / g_off
        assert abs(r[c["V(out)"]] - v_ex) <= 2e-5, (t[k], r[c["V(out)"]], v_ex)


def test_bridge_right_limits_hold_the_inductor_current():
    """The 20 mH full-wave bridge of test_result_i_all_kinds (a PWM switch across its 5 ohm):
    at every diode-event right limit I(L) is the left row's (it cannot jump), and node o's
    KCL holds there. Measured 2026-12-04 on 7 right limits: the probe h_p past the event had
    moved I(L) by up to 1.4e-9 A and node o's KCL read 1.9e-6 A (the unrefined probe's pivot
    loss); now 0 A and 6.7e-16 A of 2.8 A. Bounds: 1e-12 A for I(L) (a miss is 1400 times
    it), KCL 1e-9 of the peak (the module's band; a miss is 700 times it)."""
    b = _bridge_rl()
    sf = p.make_pwm_switch_fn(frequency=2e3, duty=0.5, switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, engine="trbdf2", switch_fn=sf)
    c = {n: k for k, n in enumerate(b.state_var_names())}
    X = np.asarray(r.states)
    idx, rs = _limits(r, X.shape[1])
    sb = np.asarray(r.right_limit_switch_states).reshape(len(idx), -1)
    assert len(idx) >= 4 and len(r.commutation_events) >= 4   # the diode events
    il = X[idx, c["I(L)"]]
    pk = float(np.max(np.abs(X[:, c["I(L)"]])))
    assert pk > 1.0
    assert np.max(np.abs(rs[:, c["I(L)"]] - il)) <= 1e-12
    g = np.where(sb[:, b.switch_index_of("S")] > 0, 1e3, 1e-9)
    kcl = rs[:, c["I(L)"]] - (rs[:, c["V(o)"]] - rs[:, c["V(n)"]]) * (0.2 + g)
    assert np.max(np.abs(kcl)) <= 1e-9 * pk


def test_island_common_mode_on_the_right_limits():
    """A floating capacitor island (test_mode_lcp's: 1 mF at 80 V between p and n, held by
    220 kOhm and 4.7 MOhm) beside a linear DCM buck whose D1 turns off on its own: the right
    limit the record re-solves at t goes through the island's common-mode correction like
    every stored row. The island's summed KCL v(m)/Rm + v(n)/Rn is 0 on every solved row:
    measured 3.4e-21 A on the right limits (1.7e-20 A at rtol 1e-8). Bound 1e-9 A (0.2 mV on
    Rm)."""
    b = p.CircuitBuilder()
    b.add_capacitor("Ci", "p", "n", 1e-3, 80.0)
    b.add_voltage_source("Vi", "m", "p", 10.0)
    b.add_inductor("Li", "n", "q", 1e-4)
    b.add_resistor("Rq", "q", "p", 2e3)
    b.add_resistor("Rm", "m", "gnd", 2.2e5)
    b.add_resistor("Rn", "n", "gnd", 4.7e6)
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, 0.0)
    b.add_inductor("L", "sw", "vout", 1e-5)
    b.add_capacitor("C", "vout", "gnd", 4.7e-6)
    b.add_resistor("R", "vout", "gnd", 50.0)
    fn = p.make_pwm_switch_fn(1e5, 0.3, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    km, kn = b.node_id_of("m"), b.node_id_of("n")
    for kw in ({}, dict(rtol=1e-8, atol=1e-11)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=40e-6, engine="trbdf2", switch_fn=fn, **kw)
        assert len(r.commutation_events) >= 3          # D1's DCM turn-offs
        S = np.asarray(r.states)
        _, R = _limits(r, S.shape[1])
        assert len(R) >= 3
        kcl = np.abs(R[:, km] / 2.2e5 + R[:, kn] / 4.7e6)
        assert kcl.max() <= 1e-9, kcl.max()
