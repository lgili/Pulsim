"""The restart rule's quadrature starts, stored beside the right limits.

Under ``discontinuity_restart=True`` a restart (sub)step is integrated from
a weighted mix of its two SDIRK stage solutions (``StepLines::x_start``,
``right[j]``), not from a state value. The engine used to hand that start
only to in-loop recorders, so every reader of the stored arrays integrated
those steps from the right limit instead: the diode charge of
``device_loss_summary`` missed ``C·Δv + ∫v/R`` by 1.46e-4 on the transformer
rectifier (dt = 2 µs) and 3.13e-4 on the 325 V bridge (dt = 1 µs), while an
in-loop ``Recorder`` closed it to 1e-11. The result now stores the starts
(``result.quadrature_starts``) and the time integrals of the loss summary
and of the stored-array recorder pass (``res.avg`` / ``res.integral``) start
there; peaks, edges and ``with_event_limits`` keep the state values.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

import pulsim as p

# the next release's defaults, passed explicitly
REL = dict(engine="pwl", discontinuity_restart=True, enable_substep_state_correction=True,
           control_tick="state", device_path="interface")


def _rectifier(kind: str):
    """100 V / 50 Hz half wave, 0.1 Ω, D (V_th = 0.7), 1000 µF || 20 Ω on
    ``k``; ``xfmr``: through an ideal n = 0.2 transformer."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "s", "gnd", v_dc=0.0, v_amplitude=100.0,
                              frequency=50.0, phase=0.0)
    if kind == "xfmr":
        b.add_resistor("Rp", "s", "pri", 0.1)
        b.add_ideal_transformer("T1", "pri", "gnd", "a", "gnd", 0.2)
    else:
        b.add_resistor("Rp", "s", "a", 0.1)
    b.add_diode("D", "a", "k", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C", "k", "gnd", 1000e-6)
    b.add_resistor("RL", "k", "gnd", 20.0)
    return b, 0.1, "k", 1000e-6, ("D",)


def _bridge(kind: str):
    """325 V / 50 Hz, 1 mΩ, bridge (V_th = 0.7), 470 µF || 1 kΩ."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "b", v_dc=0.0, v_amplitude=325.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="b", dc_pos="k",
                                    dc_neg="gnd", V_th=0.7)
    b.add_capacitor("C", "k", "gnd", 470e-6)
    b.add_resistor("RL", "k", "gnd", 1000.0)
    return b, 0.06, "k", 470e-6, ("BR__D1", "BR__D2")


CIRCUITS = {"rectifier": _rectifier, "xfmr": _rectifier, "bridge": _bridge}


@functools.lru_cache(maxsize=None)
def _run(kind: str, dt: float, rule: bool = True):
    b, t_end, node, c, diodes = CIRCUITS[kind](kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, dt=dt, **(REL if rule else {"engine": "pwl"}),
                       recorders=[p.Recorder("q", [f"i({d})" for d in diodes],
                                             keep="none", windows=[(0.0, t_end)])])
        s = p.device_loss_summary(b, r)
    return r, s, node, c, diodes


# Measured before (stored readers from the right limits) -> after, relative:
# rectifier 2 us -2.2e-8 -> -2.7e-12; xfmr 2 us +1.46e-4 -> -2.9e-12, 1 us
# +2.2e-5 -> -4.0e-12; bridge 1 us +3.13e-4 -> -2.9e-12, 0.5 us +5.6e-5 ->
# -5.9e-12. The bound: the identity ∫i_C dt = C·Δv holds to round-off on the
# method's own quadrature (the in-loop record reads <= 9e-12 on these cells);
# 1e-9 leaves 100x, and the base misses it by 20x (rectifier) to 3e5x.
CASES = [("rectifier", 2e-6), ("xfmr", 2e-6), ("xfmr", 1e-6),
         ("bridge", 1e-6), ("bridge", 5e-7)]


@pytest.mark.parametrize("kind,dt", CASES)
def test_loss_summary_diode_charge_closes_on_the_stored_arrays(kind, dt):
    r, s, node, c, diodes = _run(kind, dt)
    assert r.n_restart_steps > 0 and len(r.inner_events["times"]) > 0
    t = np.asarray(r.times)
    v = np.asarray(r.v(node))
    # the load's charge from the stored arrays alone: C·Δv + ∫i(RL) dt
    # (res.integral: the stored-array recorder pass, same quadrature)
    q_load = c * (v[-1] - v[0]) + r.integral("i(RL)")
    q_d = sum(next(e for e in s if e["name"] == d)["i_avg"] for d in diodes) * (t[-1] - t[0])
    assert q_load > 1e-2
    assert abs(q_d - q_load) <= 1e-9 * q_load, (q_d, q_load, (q_d - q_load) / q_load)


@pytest.mark.parametrize("kind,dt", [("xfmr", 2e-6), ("bridge", 1e-6)])
def test_stored_array_integrals_are_the_in_loop_quadrature(kind, dt):
    """res.integral / res.avg (the stored-array pass) and the in-loop
    Recorder integrate the same lines: equal to round-off (base: 1.46e-4 /
    3.13e-4 of the charge apart)."""
    r, _, _, _, diodes = _run(kind, dt)
    for d in diodes:
        q_loop = r.recorded["q"].windows[f"i({d})"]["integral"][0]
        assert r.integral(f"i({d})") == pytest.approx(q_loop, rel=1e-9, abs=0.0), d


def test_rows_are_starts_not_states_and_peaks_stay_states():
    """The stored starts are integration starts beside the right limits: the
    state arrays and with_event_limits are untouched, and the summary's
    peak is still a value of the event-limits trace."""
    r, s, _, _, diodes = _run("bridge", 1e-6)
    q = r.quadrature_starts
    n = len(q["after"])
    assert n > 0 and q["states"].shape == (n, np.asarray(r.states).shape[1])
    assert q["switch_states"].shape[0] == n and q["held"].shape == (n,)
    assert np.all(np.diff(q["after"]) >= 0)
    t = np.asarray(r.times)
    # each lined step: one start at its own sample's time, then one row per
    # line point (inner events at their times)
    first = np.r_[True, q["after"][1:] != q["after"][:-1]]
    assert np.array_equal(q["times"][first], t[q["after"][first]])
    ev = r.inner_events
    for a, te in zip(ev["after"], ev["times"]):
        assert np.count_nonzero((q["after"] == a) & (q["times"] == te)) == 1
    w = p.with_event_limits(r)
    for d in diodes:
        e = next(x for x in s if x["name"] == d)
        assert e["i_peak"] <= float(np.max(np.abs(np.asarray(w.i(d))))) * (1 + 1e-9), d


def test_without_the_rule_nothing_is_stored():
    r, s, node, c, _ = _run("xfmr", 2e-6, rule=False)
    assert r.quadrature_starts is None
    t = np.asarray(r.times)
    v = np.asarray(r.v(node))
    q_d = next(e for e in s if e["name"] == "D")["i_avg"] * (t[-1] - t[0])
    q_load = c * (v[-1] - v[0]) + np.trapezoid(v / 20.0, t)
    assert abs(q_d - q_load) <= 1e-9 * q_load


def _snubbed_boost(V_th: float):
    """24 V, 220 µH, Q1 (50 S) at 50 kHz / D = 0.5, D1 with 1 nF across
    it, 100 µF || 30 Ω (test_switch_state_record's reproducer 1)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_inductor("L1", "vin", "sw", 220e-6)
    b.add_switch("Q1", "sw", "gnd", g_on=50.0, g_off=1e-9)
    b.add_diode("D1", "sw", "out", 1e3, 1e-9, V_th=V_th)
    b.add_capacitor("Cs", "sw", "out", 1e-9)
    b.add_capacitor("C1", "out", "gnd", 100e-6)
    b.add_resistor("RL", "out", "gnd", 30.0)
    T = 2e-5
    q1 = b.switch_index_of("Q1")

    def pwm(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(q1, (t % T) < 0.5 * T)
        return m
    return b, pwm, T


# At each turn-off the inductor charges Cs from -v_out to D1's threshold in
# Cs·v_out/i_L (up to 12 ns during the start-up, inside the restart's first
# stage of γ·dt = 15 ns): stage 1 already ends with D1 on and the probe
# carried that ramp as an unrecorded move, so Cs·v_out of charge left ∫i(Cs)
# and stayed on ∫i(D1) (47 edges: +1.95e-4 at dt = T/400, +1.70e-4 at T/800;
# v_out(3 ms) 5.9 mV / 5.2 mV below a T/20000 run, 0.47 / 0.12 mV after the
# crossing is located). Bound: a quarter of ONE steady-state edge's charge,
# Cs·v_out/4 (1.1e-6 of the charge); measured after: 4.3e-9 and 6.7e-10 at
# V_th = 0, 2.2e-7 and 3.8e-8 at V_th = 0.7 (the located turn-ons' own
# residue, as in the base).
@pytest.mark.parametrize("V_th", (0.0, 0.7))
@pytest.mark.parametrize("div", (400, 800))
def test_snubbed_boost_turn_on_inside_the_first_stage_is_located(V_th, div):
    b, pwm, T = _snubbed_boost(V_th)
    t_end = 3e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, dt=T / div, switch_fn=pwm, **REL,
                       recorders=[p.Recorder("q", ["i(D1)", "i(RL)"], keep="none",
                                             windows=[(0.0, t_end)])])
    w = r.recorded["q"].windows
    vo = np.asarray(r.v("out"))
    vs = np.asarray(r.v("sw")) - vo
    q_load = 100e-6 * (vo[-1] - vo[0]) + w["i(RL)"]["integral"][0] - 1e-9 * (vs[-1] - vs[0])
    # at V_th > 0 Cs collapses from V_th through D1 as it turns on: an impulse
    # the run records (reinit_records) beside the window's regular part
    ss = np.asarray(r.switch_states)
    d = b.switch_index_of("D1")
    lam = sum(x.lambda_ for x in r.reinit_records if not ss[x.sample - 1][d] and ss[x.sample][d])
    q_d = w["i(D1)"]["integral"][0] - lam
    assert q_load > 1e-2
    assert abs(q_d - q_load) <= 0.25 * 1e-9 * vo[-1], (q_d, q_load, (q_d - q_load) / q_load)
