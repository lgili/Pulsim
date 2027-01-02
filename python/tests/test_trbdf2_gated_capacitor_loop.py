"""TR-BDF2: an ideal switch closed by its gate onto unequal capacitors.

C1 = 1 uF at 10 V closed onto C2 = 3 uF at 2 V through an ideal switch: the loop's constraint
moves q = C1·C2/(C1 + C2)·ΔV = 6e-6 C at once, to 4 V on both, removing ½·q·ΔV = 2.4e-5 J
(closed form; the exact engine's capacitor_loop record). Before 2026-12-10 trbdf2 recorded the
charge but its restart step from the pre-jump state carried the jump as a row: i(S) =
-5.79e5 A on the first row for a switch closed at t = 0, -8.4e3 A for one closed at 1 us,
and res.integral('i(S)') read that row's trapezoid (-8.7e-5 C at t = 0 with 1 kOhm across
C2, wrong sign).
Now the jump is recorded at the edge (or the start), the edge row's right limit is the
charge-shared state, no row carries the impulse, and the record's charge goes to res.integral.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

from tests._esdirk43_param import generate, trbdf2_integrator  # noqa: E402,F401

# the variable-step event tests also run on integrator='esdirk43'
# (add-high-order-stiff-integrator 4.3; see tests/_esdirk43_param.py)
pytestmark = pytest.mark.usefixtures("trbdf2_integrator")


def pytest_generate_tests(metafunc):
    generate(metafunc)

sys.path.insert(0, str(Path(__file__).parent))

C1, C2, V1, V2 = 1e-6, 3e-6, 10.0, 2.0
Q = C1 * C2 / (C1 + C2) * (V1 - V2)          # 6e-6 C through S, x -> y
DW = 0.5 * Q * (V1 - V2)                     # 2.4e-5 J
V_END = (C1 * V1 + C2 * V2) / (C1 + C2)      # 4 V
T_END = 5e-6


def _run(t_on, r=None, engine="trbdf2"):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", C1, V1)
    b.add_capacitor("C2", "y", "gnd", C2, V2)
    if r is not None:
        b.add_resistor("R", "y", "gnd", r)
    b.add_ideal_switch("S", "x", "y", 0.0, 1e-9)
    k, n = b.switch_index_of("S"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= t_on)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=T_END, switch_fn=fn, engine=engine)


@pytest.mark.parametrize("t_on", [0.0, 1e-6])
def test_the_gated_loop_entry_is_a_record_not_a_row(t_on):
    print("pulsim from", p.__file__)
    r = _run(t_on)
    i = np.asarray(r.i("S"))
    t = np.asarray(r.times)
    # physical bound: no resistor in the loop, so the only current outside the impulse is the
    # OFF switch's leak, 1e-9 S x 8 V; 1e-3 A leaves round-off room (the row read -5.79e5 A)
    assert np.abs(i).max() <= 1e-3
    recs = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert len(recs) == 1
    (q,) = recs
    # the edge is located from switch_fn's samples (no edge list): within 1e-15 s
    assert abs(q.t - t_on) <= 1e-15 and list(q.states) == ["C1", "C2"]
    # the closed form (the leak moves 8e-15 C before 1 us: 1.3e-9 of q)
    assert abs(q.lambda_) == pytest.approx(Q, rel=1e-6)
    assert q.dW == pytest.approx(DW, rel=1e-6)
    assert list(q.devices) == ["S"] and q.charges[0] == pytest.approx(Q, rel=1e-6)
    # the sample convention: the row after the edge row ends the step from the jump
    assert t[q.sample - 1] == q.t
    # the edge row's right limit is the charge-shared state
    rli = list(np.asarray(r.right_limit_index))
    k = rli.index(q.sample - 1)
    rls = np.asarray(r.right_limit_states).reshape(len(rli), -1)
    vx = np.asarray(r.v("x"))
    assert np.abs(vx[q.sample:] - V_END).max() <= 1e-6
    assert abs(rls[k, 0] - V_END) <= 1e-6
    # the charge reaches the statistics (the leak before t_on: <= 8e-15 C)
    assert r.integral("i(S)") == pytest.approx(Q, rel=1e-6)


def test_the_gated_loop_entry_matches_the_exact_engine_with_a_load():
    """10 kOhm on C2: the exact engine's record and the rows after the edge."""
    r, rx = _run(1e-6, r=1e4), _run(1e-6, r=1e4, engine="dsed")
    i = np.asarray(r.i("S"))
    # 4 V / 10 kOhm through S after the jump, the leak before it
    assert np.abs(i).max() <= 4e-4 * 1.001
    (q,) = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    (qx,) = [q for q in rx.reinit_records if q.kind == "capacitor_loop"]
    assert abs(q.lambda_) == pytest.approx(abs(qx.lambda_), rel=1e-6)
    assert q.dW == pytest.approx(qx.dW, rel=1e-6)
    v, vxr = np.asarray(r.v("x")), np.asarray(rx.v("x"))
    assert abs(v[-1] - vxr[-1]) <= 1e-5
    # the regular current is the exact engine's and both records carry the impulse's
    # charge (C2 has leaked 6.7e-5 V into the load by 1 us: 5e-11 C above the 6e-6 C of
    # the closed form; before [Unreleased] the exact engine's records had no charges)
    assert qx.charges[0] == pytest.approx(abs(qx.lambda_), rel=1e-6)
    assert r.integral("i(S)") == pytest.approx(rx.integral("i(S)"), rel=1e-6)


def _diode_with_an_edge(t_edge):
    """test_trbdf2_ideal_diode_onto_capacitor's circuit (an ideal diode, V_th = 1 mV, onto
    10 nF) with an unrelated gated switch (1 V into 10 Ohm) toggling at t_edge."""
    from test_exact_simple_diode_start import _circuit  # noqa: PLC0415
    b = _circuit(1e-3)
    b.add_voltage_source("V2", "s", "gnd", 1.0)
    b.add_switch("S2", "s", "r", 1e3, 1e-9)
    b.add_resistor("R2", "r", "gnd", 10.0)
    k, n = b.switch_index_of("S2"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t_edge is not None and t >= t_edge)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, 40e-6, engine="trbdf2", switch_fn=fn)


@pytest.mark.parametrize("off", [-2e-14, -1e-14, -5e-15, 0.0, 1e-14])
def test_a_diode_entry_beside_an_unrelated_gate_edge_is_a_record_too(off):
    """A diode's own capacitor-loop entry within ~1e-14 s of any gate edge took the gated path
    and stored the restart's row: i(D) read -1.207e5 A at offsets -2e-14..-5e-15 s (the
    reviewer's probe, -1.61e5 A on another layout). Now it is the same record as without
    the edge, and every row is physical (|i(D)| <= the 2.001 A source, the OFF leak 1e-12 A)."""
    r0 = _diode_with_an_edge(None)
    rec0 = [q for q in r0.reinit_records if q.kind == "capacitor_loop"]
    r = _diode_with_an_edge(rec0[2].t + off)
    i = np.asarray(r.i("D"))
    assert i.min() >= -1e-6 and i.max() <= 2.1
    recs = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert len(recs) == len(rec0)
    # each record moves the charge C·V_th (the OFF diode reaches V_th = 1 mV, then holds 0 V;
    # closed form). The record reads C·v at its located instant, so its error is the crossing's
    # location: the OFF diode's held band 1e-8·(1 + V_th + |v|) V, plus the source current
    # i = 1 + A sin(wt) times the 1e-12 s the times are held to above (3.18e-3 A at the
    # periodic crossings: 3.2e-4 of C·V_th). Measured: 3e-6 .. 2.1e-5 without the edge, up to
    # 1.18e-4 (esdirk43, the records after the edge, 3.5e-13 s late) with it; the old
    # with-vs-without rel 1e-6 was never met (it passed through approx's abs=1e-12)
    # Why the band is not tighter (re-measured 2026-12-19): no closed form bounds the located
    # time better than the 1e-12 s asserted above. Against the closed-form crossings
    # (_crossings, the g_off leak left out) the trbdf2 records sit 9.9e-12 s early: the diode's
    # turn-off band holds it ON past the current zero and keeps ~3e-14 C off C, so the closed
    # form's crossing times are not this run's. The band stays 3.3e-4 of C·V_th at the
    # periodic crossings. The first record (from rest, no turn-off before it) has a closed-form
    # time: ∫0^t (1 + A sin(Ws)) ds = C·V_th, t1 = 1e-11 s less A·W·t1²/2 = 3e-17 s. Its time
    # term is i·|t - t1| (doubled: two resolutions) instead of i·1e-12 s = 0.1 of the record.
    # Measured: |t - t1| 1.7e-16 s, record 2.1e-5 off (trbdf2); 0 s, 3.1e-6 (esdirk43).
    from test_exact_simple_diode_start import A, C, W  # noqa: PLC0415
    held = C * 1e-8 * (1 + 2e-3)
    t1 = C * 1e-3 - A * W * (C * 1e-3) ** 2 / 2
    for n, (q, q0) in enumerate(zip(recs, rec0)):
        assert abs(q.t - q0.t) <= 1e-12
        dt = abs(q.t - t1) if n == 0 else 1e-12
        band = held + abs(1 + A * np.sin(W * q.t)) * (2 * dt if n == 0 else dt)
        assert abs(q.lambda_) == pytest.approx(C * 1e-3, rel=0, abs=band)
        # control: every record's band stays a fraction of the record (0.1 before for n = 0)
        assert band < 4e-4 * C * 1e-3


def test_a_source_in_the_loop_counts_as_an_impulse_path():
    """A 10 V source charging C = 1 uF at 0 V through the ideal switch at 1 us: the loop is the
    source, S and C, so the record's charge through S is C·V = 1e-5 C (closed form), taken at
    S's capacitor end, not at its source end (where the source also carries the impulse: a
    charge read there is 0)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_capacitor("C", "c", "gnd", 1e-6, 0.0)
    b.add_ideal_switch("S", "a", "c", 0.0, 1e-9)
    k, n = b.switch_index_of("S"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= 1e-6)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=T_END, switch_fn=fn, engine="trbdf2")
    recs = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert len(recs) == 1
    # KCL at a (only V and S meet): V delivers the same C·V, -1e-5 C from a to gnd (impulse
    # 3.1: the source books its charge; it was left off the record before)
    assert dict(zip(recs[0].devices, recs[0].charges)) == {
        "S": pytest.approx(1e-5, rel=1e-6), "V": pytest.approx(-1e-5, rel=1e-6)}
    assert np.abs(np.asarray(r.i("S"))).max() <= 1e-3
    assert r.integral("i(S)") == pytest.approx(1e-5, rel=1e-6)
