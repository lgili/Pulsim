"""trbdf2 / esdirk43: a load dropped just before a diode's current zero, and a resume there.

Half-wave rectifier (g_off 1e-6 S into 1 MOhm) with a 10 Ohm load switched off shortly before the
1.5 ms current zero, optionally beside an unconnected PWM switch. The diode's turn-off band is
1e-3 of its peak forward signal in the present topology (events::held_tolerance). The peak was
noted only at the end of each step iteration, so when the first commit after the drop already lay
past the zero the heavy band was kept: the diode stayed on for the whole next half-cycle (off at
2.5 ms; the 1.5-2 ms average -0.6366 V against the closed form's -0.3183 V) for drops 100 ns and
1 us before the zero; beside a 100.3 / 20.3 kHz switch it was late until the next edge. The band
is now also noted at every gate edge from the new mode's right limit. A run resumed from a snapshot
1 us before a zero turned off 5e-7 s late (2.46e-6 s beside a 20.3 kHz switch): the snapshot now
carries the band state. Oracle: the closed form (turn-off at the zero, the OFF divider's average).
"""

import pickle
import warnings

import numpy as np
import pytest

import pulsim as p

G_ON, G_OFF, G_SW_OFF = 1e3, 1e-6, 1e-12
G_LOAD = 1e-6 + 1.0 / (1.0 / G_SW_OFF + 10.0)   # 1 MOhm || (open switch + 10 Ohm)
ZERO = 1.5e-3
# a turn-off measured 1.4e-10 s late at worst (both integrators, every cell); a missed one is
# a half-cycle (5e-4 s) or a PWM period (5e-6 .. 5e-5 s) late
T_TOL = 1e-8


def _circuit(t_drop, f_pwm):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 1.0, 1e3)
    b.add_diode("D1", "a", "o", G_ON, G_OFF)
    b.add_resistor("R", "o", "gnd", 1e6)
    b.add_switch("S", "o", "h", 1e3, G_SW_OFF)
    b.add_resistor("Rh", "h", "gnd", 10.0)
    b.add_voltage_source("Vx", "x", "gnd", 1.0)   # the unconnected PWM loop
    b.add_switch("P", "x", "y", 1e3, 1e-12)
    b.add_resistor("Ry", "y", "gnd", 1e3)
    n, ks, kp = b.graph.num_switches, b.switch_index_of("S"), b.switch_index_of("P")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(ks, bool(t < t_drop))
        m.set(kp, bool(f_pwm and (t * f_pwm) % 1.0 < 0.5))
        return m

    return b, fn


def _run(t_drop, f_pwm, integrator, t_end, **kw):
    b, fn = _circuit(t_drop, f_pwm)
    if integrator == "esdirk43":
        kw["integrator"] = "esdirk43"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, engine="trbdf2", switch_fn=fn, **kw)


def _offs(res, t_from):
    return [e.t_estimated for e in res.commutation_events
            if not e.new_state and e.t_estimated > t_from]


@pytest.mark.parametrize("lead", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
@pytest.mark.parametrize("f_pwm", [0.0, 100.3e3, 20.3e3])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_drop_before_zero_turns_off_at_the_zero(lead, f_pwm, integrator):
    res = _run(ZERO - lead, f_pwm, integrator, 2.2e-3)
    offs = _offs(res, ZERO - lead - 1e-9)
    assert offs and abs(offs[0] - ZERO) <= T_TOL
    # the OFF half-cycle's divider: -(2/pi) g_off / (g_off + g_load); measured within 1.6e-5
    # (trbdf2's truncation; esdirk43 1e-9); the stuck diode read -0.6366 V, rel error 1.0
    cf = -(2.0 / np.pi) * G_OFF / (G_OFF + G_LOAD)
    assert res.avg("v(o)", ZERO, 2e-3) == pytest.approx(cf, rel=1e-4)


# 1 us and 100 ns before the zero (no drop: light from the start), at the drop instant (the mode
# change, 1.25 ms) and mid-conduction after it (1.3 ms); each through a pickle round trip
@pytest.mark.parametrize("t_drop,t_snap", [(0.0, 1.499e-3), (0.0, 1.4999e-3),
                                           (1.25e-3, 1.25e-3), (1.25e-3, 1.3e-3),
                                           (1.25e-3, 1.499e-3)])
@pytest.mark.parametrize("f_pwm", [0.0, 20.3e3])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_resume_keeps_the_band(t_drop, t_snap, f_pwm, integrator):
    full = _run(t_drop, f_pwm, integrator, 3e-3)
    first = _run(t_drop, f_pwm, integrator, t_snap)
    snap = pickle.loads(pickle.dumps(first.final_snapshot))
    sec = _run(t_drop, f_pwm, integrator, 3e-3, resume_from=snap)
    of, os_ = _offs(full, t_snap)[:2], _offs(sec, t_snap)[:2]
    assert of == pytest.approx([ZERO, 2.5e-3], abs=T_TOL)
    assert os_ == pytest.approx(of, abs=T_TOL)
    cf = -(1.0 / np.pi) * G_OFF / (G_OFF + G_LOAD)   # 1.5-2.5 ms: OFF half, then ON half
    cf += (1.0 / np.pi) * G_ON / (G_ON + G_LOAD)
    assert sec.avg("v(o)", ZERO, 2.5e-3) == pytest.approx(cf, rel=1e-4)
    assert full.avg("v(o)", ZERO, 2.5e-3) == pytest.approx(cf, rel=1e-4)


def test_snapshot_without_band_still_loads():
    """A pickle written before the band field (22 fields) loads and resumes: the band is then
    rebuilt from the first commits."""
    first = _run(1.25e-3, 0.0, "trbdf2", 1.3e-3)
    state = first.final_snapshot.__getstate__()
    assert len(state) == 23   # the band is field 22
    cls = type(first.final_snapshot)
    old = cls.__new__(cls)
    old.__setstate__(tuple(state[:22]))
    sec = _run(1.25e-3, 0.0, "trbdf2", 3e-3, resume_from=old)
    assert _offs(sec, 1.3e-3)[:2] == pytest.approx([ZERO, 2.5e-3], abs=T_TOL)


@pytest.mark.parametrize("c1", [1e-12, 1e-11])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_drop_with_an_output_capacitor_uses_the_settled_light_signal(c1, integrator):
    """A small capacitor on the output carries the heavy current for femtoseconds after the drop,
    so the edge's probe still reads the heavy signal; the first commit after it sets the band.
    Reading the probe alone kept the band 640x too wide (turn-off +6.5 us at 1 pF, +101 us at
    10 pF; the 05de8afa package +2.1 / +41.7 us). The diode current i = v/R + C1 dv/dt vanishes
    atan(w R C1)/w before the source zero (closed form; dsed 4e-9 s from it)."""
    b, fn = _circuit(ZERO - 1e-4, 0.0)
    b.add_capacitor("C1", "o", "gnd", c1)
    kw = {"integrator": "esdirk43"} if integrator == "esdirk43" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end=2.2e-3, engine="trbdf2", switch_fn=fn, **kw)
    w = 2 * np.pi * 1e3
    t_off = ZERO - np.arctan(w * 1e6 * c1) / w
    offs = [t for t in _offs(res, ZERO - 1e-4) if t < 2e-3]
    # measured within 1.3e-8 s (a trbdf2 cell turns off, on and off again 13 ns apart); a band
    # from the probe alone is microseconds late
    assert offs and abs(offs[-1] - t_off) <= 5e-8


def _loop_circuit(t_sw, loop, c2=1e-12):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 1.0, 1e3)
    b.add_diode("D1", "a", "o", G_ON, G_OFF)
    b.add_resistor("R", "o", "gnd", 1e6)
    b.add_capacitor("C1", "o", "gnd", 1e-12)
    b.add_switch("S", "o", "h", 1e3, G_SW_OFF)
    b.add_resistor("Rh", "h", "gnd", 10.0)
    b.add_capacitor("C2", "q", "gnd", c2)
    b.add_ideal_switch("Q", "o", "q")
    n, ks, kq = b.graph.num_switches, b.switch_index_of("S"), b.switch_index_of("Q")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(ks, bool(t < t_sw))
        m.set(kq, bool(loop and t >= t_sw))
        return m

    return b, fn


@pytest.mark.parametrize("lead", [1e-4, 1e-6, 1e-7, 1e-8])
@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_drop_at_an_edge_that_closes_a_capacitor_loop(lead, loop, integrator):
    """The drop's gate edge also closes an ideal switch onto a second 1 pF capacitor: the edge
    takes the loop-entry path, which returned before the band was noted, so the heavy band was
    kept and the diode turned off 245 us late (avg v(o) 1.5-2 ms -0.475 V against dsed's
    -0.318 V). The band is now taken from the loop's right limit. Oracle: dsed."""
    out = {}
    for eng in ("dsed", "trbdf2"):
        b, fn = _loop_circuit(ZERO - lead, loop)
        kw = {"integrator": "esdirk43"} if eng == "trbdf2" and integrator == "esdirk43" else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[eng] = p.simulate(b, t_end=2.2e-3, engine=eng, switch_fn=fn, **kw)
    ex = out["dsed"]
    t_ex = [float(t) for t, k in zip(np.asarray(ex.event_times), list(ex.event_types))
            if int(k) == 2 and t > ZERO - lead - 1e-9]
    offs = _offs(out["trbdf2"], ZERO - lead - 1e-9)
    # a late turn-off is ~2.45e-4 s off; measured within 1e-9 s
    assert offs and t_ex and abs(offs[0] - t_ex[0]) <= T_TOL
    # measured within 1.6e-5 relative; the stuck diode read 0.49 relative off
    assert out["trbdf2"].avg("v(o)", ZERO, 2e-3) == pytest.approx(ex.avg("v(o)", ZERO, 2e-3),
                                                                  rel=1e-4)


@pytest.mark.parametrize(("c2", "lead", "rtol"), [(1e-11, 5e-6, None), (1e-11, 1e-6, None),
                                                  (1e-12, 1e-6, 1e-6), (1e-11, 1e-4, 1e-6)])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_drop_into_a_larger_capacitor_loop_turns_off(c2, lead, rtol, integrator):
    """As above with a larger second capacitor or a tight rtol: the band stayed heavy (the diode is
    already reversed at the first commit after the edge, or a commit inside the ~11 ps recharge
    read 7.3 A for a 0.5 uA load) and the turn-off was 38-246 us late, the average up to 0.47
    relative off. The band's restart now takes |s| and goes on while each commit halves the signal.
    Oracle: dsed."""
    out = {}
    for eng in ("dsed", "trbdf2"):
        b, fn = _loop_circuit(ZERO - lead, True, c2)
        kw = {}
        if eng == "trbdf2":
            kw = ({"integrator": "esdirk43"} if integrator == "esdirk43" else {}) | (
                {"rtol": rtol} if rtol else {})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[eng] = p.simulate(b, t_end=2.2e-3, engine=eng, switch_fn=fn, **kw)
    ex = out["dsed"]
    t_ex = [float(t) for t, k in zip(np.asarray(ex.event_times), list(ex.event_types))
            if int(k) == 2 and t > ZERO - lead - 1e-9]
    offs = _offs(out["trbdf2"], ZERO - lead - 1e-9)
    # a stuck diode is 3.8e-5..2.46e-4 s late; measured within 2.2e-6 s: a diode already reversed
    # after the edge's recharge is seen at the first commit, up to one step after dsed's instant
    assert offs and t_ex and abs(offs[0] - t_ex[0]) <= 5e-6
    # measured within 4.3e-4 relative (the same first step); a stuck diode read 0.02-0.47
    assert out["trbdf2"].avg("v(o)", ZERO, 2e-3) == pytest.approx(ex.avg("v(o)", ZERO, 2e-3),
                                                                  rel=2e-3)
