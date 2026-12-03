"""Readers of a pulsed current on the fixed engine (``engine='pwl'``).

Without the restart rule the fixed engine stores no right limit at a gate
edge: the step that flips the mask starts from the pre-edge sample, and its
trapezoidal rule takes that step half under each mask, so every current in
it jumps at the step's MIDPOINT (a buck's inductor current lags the exact one
by h/2 * di/dt). ``device_loss_summary`` read a resistor in series with the
switch as a line from the pre-edge sample, a one-step ramp, low by about
h / (3 t_on) (first order in dt), while the switch in the same branch was
exact. It now reads the resistor's flip steps as the switch's: the trapezoid
of the end powers, which is that midpoint jump.

With the restart rule the right limits are stored, and
``pulsim.with_event_limits`` puts them in the trace: ``time_rms`` of that
trace is exact at every dt."""
import warnings

import numpy as np
import pytest

import pulsim as p

T_PWM = 5e-5


def _pwm(t):
    m = p.SwitchStateMask(1)
    m.set(0, (t % T_PWM) < 0.5 * T_PWM)
    return m


@pytest.mark.parametrize("n", [50, 100])
def test_series_resistor_reads_the_switch_pulse(n):
    """48 V, R = 1 Ohm in series with a switch (R_on = 10 mOhm), 50 % PWM at
    20 kHz, ``n`` steps per period, edges on the grid. The current is flat in
    each phase, so the exact P_avg is 0.5 * R * (48 / 1.01)^2 = 1129.30 W (the
    off state's 4.8e-8 A adds 1e-15 W). Expected order: exact at every dt (the
    on edge's flip step reads h*P/2 for h*P, the off edge's h*P/2 for 0: per
    flat pulse they cancel). Window from the 10th period (the run's first
    step starts from an unsolved row). Before: 1114.24 / 1121.77 W
    (-1.33e-2 / -6.7e-3, first order) while M1 read exact."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_resistor("R_line", "vin", "ds", 1.0)
    b.add_switch("M1", "ds", "gnd", g_on=100.0, g_off=1e-9)
    r = p.simulate(b, t_end=20 * T_PWM, dt=T_PWM / n, switch_fn=_pwm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = {e["name"]: e for e in p.device_loss_summary(b, r, t_from=10 * T_PWM)}
    i_pk = 48.0 / 1.01
    assert rows["R_line"]["P_avg"] == pytest.approx(0.5 * i_pk**2, rel=1e-6)
    assert rows["R_line"]["i_rms"] == pytest.approx(i_pk * np.sqrt(0.5), rel=1e-6)
    # the same current as the switch's, read by the same rule
    assert rows["R_line"]["i_rms"] == pytest.approx(rows["M1"]["i_rms"], rel=1e-6)


T_BUCK = 1e-5


def _buck_pwm(t):
    m = p.SwitchStateMask(2)
    m.set(0, (t % T_BUCK) < 0.25 * T_BUCK)
    return m


def _buck_rs(engine, dt):
    """48 V -> 12 V buck, D = 0.25, 100 kHz, 100 uH, 47 uF, 4 Ohm, with a
    0.1 Ohm resistor Rs in series with the switch: Rs's P_avg over 1-2 ms."""
    return _buck_rows(engine, dt)["Rs"]["P_avg"]


def _buck_rows(engine, dt):
    """The loss summary rows of :func:`_buck_rs`'s buck over 1-2 ms."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_resistor("Rs", "vin", "d", 0.1)
    b.add_switch("Q1", "d", "sw", g_on=1e3, g_off=1e-9)
    b.add_diode("D1", "gnd", "sw", g_on=1e3, g_off=1e-9)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", 4.0)
    r = p.simulate(b, t_end=2e-3, dt=dt, switch_fn=_buck_pwm, engine=engine)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {e["name"]: e for e in p.device_loss_summary(b, r, t_from=1e-3)}


def test_buck_series_resistor_converges_at_second_order():
    """Rs on the fixed engine at dt = 1e-7 and 5e-8 against the exact engine
    (``engine='dsed'``, exact trajectory, its right limits read at every
    edge). Expected: second order -- the fixed engine is second order away
    from the edges and its flip step's midpoint jump is read exactly -- so
    the error falls at least about 4x per halving; asserted: below 1e-4 and
    falling more than 2.5x (first order would be 2x). Seen: -2.4e-5 /
    -1.4e-6. Before: -1.35e-2 / -6.8e-3 (the one-step ramp, first order).

    TR-BDF2: see the next test."""
    exact = _buck_rs("dsed", 1e-8)
    e1 = abs(_buck_rs("pwl", 1e-7) / exact - 1.0)
    e2 = abs(_buck_rs("pwl", 5e-8) / exact - 1.0)
    assert e1 < 1e-4 and e2 < e1 / 2.5, (e1, e2)
    assert abs(_buck_rs("trbdf2", 5e-8) / exact - 1.0) < 5e-4


def test_trbdf2_reads_the_step_after_an_edge_under_its_own_mask():
    """TR-BDF2 lands a gate edge and integrates the next step wholly under
    the post-edge mask, from a start row solved under the pre-edge one.
    The trapezoid of that step's end powers counted half a step of the
    other state: first order (base, over 1-2 ms at dt = 5e-8: switch i_rms
    +1.44e-3, diode -4.8e-4, Rs P_avg -3.2e-4, switch P_avg +2.9e-3; at
    2.5e-8 TR-BDF2 lands more edges with a tiny post-event step and reads
    +6.3e-5, diode -2.1e-5, Rs -2.8e-5). It now reads the step from its end
    values: an O(h^2) error per full edge step (seen: switch i_rms
    +2.3e-5 / +3.9e-7, every reading within 4.7e-5 / 7.8e-7). How many
    edges get a full step depends on the grid, so no order is asserted.
    Bounds: 2e-4 at 5e-8 (every base error is above 3.2e-4 there) and
    2e-5 at 2.5e-8 (base: up to 1.3e-4), 4x / 25x above the seen."""
    exact = _buck_rows("dsed", 1e-8)
    e = {dt: _buck_rows("trbdf2", dt) for dt in (5e-8, 2.5e-8)}
    for name, key in (("Q1", "i_rms"), ("D1", "i_rms"), ("Rs", "P_avg"),
                      ("Q1", "P_avg")):
        e1, e2 = (abs(e[dt][name][key] / exact[name][key] - 1.0)
                  for dt in (5e-8, 2.5e-8))
        assert e1 < 2e-4 and e2 < 2e-5, (name, key, e1, e2)


@pytest.mark.parametrize("dt", [1e-7, 5e-8])
def test_time_rms_of_the_event_limits_trace_is_exact_with_the_restart_rule(dt):
    """``time_rms`` joins samples with lines. With the restart rule the
    right limit at each gate edge is stored, and ``with_event_limits`` puts
    it one ulp after the edge: the switch's RMS current then meets the exact
    engine's at both dt. Expected: second order (seen +2.8e-8 / +6.9e-9);
    bound 1e-6, 36x the larger. The plain samples read it low (-9.3e-4 /
    -4.5e-4), and the trapezoid of i**2 -- the right workaround without the
    rule (+1.9e-6 there) -- reads it high (+5.9e-3 / +3.0e-3): both first
    order. This pins the documented recipe; no code changed for it."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_switch("Q1", "vin", "sw", g_on=1e3, g_off=1e-9)
    b.add_diode("D1", "gnd", "sw", g_on=1e3, g_off=1e-9)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", 4.0)
    ref = p.simulate(b, t_end=2e-3, dt=1e-8, switch_fn=_buck_pwm, engine="dsed")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exact = {e["name"]: e for e in p.device_loss_summary(b, ref, t_from=1e-3)}["Q1"]["i_rms"]
    r = p.simulate(b, t_end=2e-3, dt=dt, switch_fn=_buck_pwm, discontinuity_restart=True,
                   enable_substep_state_correction=True)
    v = p.with_event_limits(r)
    assert p.time_rms(v.times, v.i("Q1"), t_from=1e-3) == pytest.approx(exact, rel=1e-6)


def _buck_x_rows(case, engine, dt, **kw):
    """:func:`_buck_rows`'s buck with a Newton device X in series with the
    switch (``case`` 'shockley' / 'mosfet', a level-1 MOSFET held on by a
    floating 15 V gate) or with the freewheeling diode in branch form
    ('ideal_diode'); rows over 1-2 ms."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    if case == "shockley":
        b.add_shockley_diode("X", "vin", "x")
    elif case == "mosfet":
        b.add_mosfet_level1("X", "vin", "x", "g", 50.0, 2.0, 0.0, 15.0, False)
        b.add_voltage_source("Vg", "g", "x", 15.0)
    else:
        b.add_resistor("X", "vin", "x", 1e-6)
    b.add_resistor("Rs", "x", "d", 0.1)
    b.add_switch("Q1", "d", "sw", g_on=1e3, g_off=1e-9)
    if case == "ideal_diode":
        b.add_diode("D1", "gnd", "sw", form="branch")
    else:
        b.add_diode("D1", "gnd", "sw", g_on=1e3, g_off=1e-9)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", 4.0)
    r = p.simulate(b, t_end=2e-3, dt=dt, switch_fn=_buck_pwm, engine=engine, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {e["name"]: e for e in p.device_loss_summary(b, r, t_from=1e-3)}


@pytest.mark.parametrize("case,name,keys", [
    ("shockley", "X", ("i_rms", "P_avg")),
    ("mosfet", "X", ("i_rms", "P_avg")),
    ("ideal_diode", "D1", ("i_rms",)),
])
def test_trbdf2_newton_devices_and_ideal_elements_read_the_edge_step_under_its_own_mask(
        case, name, keys):
    """The step after a gate edge, as above, for the readers that integrate
    the solved state (Newton devices, branch-form ideal elements). Against
    the fixed engine with the restart rule at dt = 1e-8 (right limits stored;
    5e-9 moves it by < 4e-9), TR-BDF2 at dt = 5e-8. Base (the trapezoid from
    the pre-edge row): Shockley X i_rms -1.35e-4, P_avg -3.88e-4; level-1
    MOSFET X -1.49e-4 / -2.99e-4; branch-form diode i_rms -9.73e-4. Seen now:
    +2.3e-5 / +2.9e-5, +2.3e-5 / +4.7e-5, -3.7e-6, the switch's own
    +2.3e-5 / +4.7e-5 (its rule's O(h^2) per edge). Bound 1e-4: 2x the
    largest seen, below every base error."""
    ref = _buck_x_rows(case, "pwl", 1e-8, discontinuity_restart=True)
    tr = _buck_x_rows(case, "trbdf2", 5e-8)
    for key in keys:
        e = tr[name][key] / ref[name][key] - 1.0
        assert abs(e) < 1e-4, (key, e)
    # a series device carries the switch's current: the same reading
    if name == "X":
        assert tr["X"]["i_rms"] == pytest.approx(tr["Q1"]["i_rms"], rel=1e-6)
