"""Grid-exact PWM edges and DSED gate-edge landing.

Two defects, one cause: the built-in PWM generators did not know where
their own edges were.

* Fixed grid (``engine='pwl'``). ``make_pwm_switch_fn`` compared
  ``fmod(t / T, 1) < duty`` in floating point, so an edge exactly on a
  grid point flipped a step early or late at random: 49/50/51 on-steps
  per period at 100 kHz, D = 0.5, dt = 1e-7. The duty jitter kept the
  guide's buck ringing (67 mV pp of ripple instead of 17 mV).
* Variable step (``engine='dsed'``). With no ``next_edge_after`` the
  scheduler sampled the switch_fn every dt_max/10 (1 us by default) and
  moved every edge onto that grid. A synchronous buck at 100 kHz,
  D = 0.25, 100 ns dead time read 14.28 V against 11.49 V; its body
  diodes never conducted and the low-side switch dissipated 1.27 W
  against 7.2 mW.

The helpers now return a :class:`pulsim.SwitchSchedule` (grid-exact
edges + analytic ``next_edge_after``), and DSED bisects the edges of a
plain callable inside each poll window.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import pulsim as p

from tests._esdirk43_param import generate, trbdf2_integrator  # noqa: E402,F401

# the variable-step event tests also run on integrator='esdirk43'
# (add-high-order-stiff-integrator 4.3; see tests/_esdirk43_param.py)
pytestmark = pytest.mark.usefixtures("trbdf2_integrator")


def pytest_generate_tests(metafunc):
    generate(metafunc)


# ---------------------------------------------------------------------------
# P1 — fixed grid
# ---------------------------------------------------------------------------

GRID_CASES = [
    (100e3, 0.50, 1e-7),
    (100e3, 0.25, 1e-7),
    (100e3, 0.50, 2e-7),
    (50e3, 0.30, 1e-7),
    (200e3, 0.37, 5e-8),
    (20e3, 0.60, 2.5e-7),
]


def _on_counts(fn, bit, f, dt, periods=200, t0=0.0):
    n = round(1 / (f * dt))
    return {sum(bool(fn(t0 + k * dt).get(bit)) for k in range(j * n, (j + 1) * n))
            for j in range(periods)}


@pytest.mark.parametrize("f,duty,dt", GRID_CASES)
def test_helper_on_steps_are_exact(f, duty, dt):
    want = round(duty / (f * dt))
    sw = p.make_pwm_switch_fn(f, duty, 0, 1)
    assert _on_counts(sw, 0, f, dt) == {want}
    assert _on_counts(sw, 0, f, dt, periods=30, t0=1000 / f) == {want}
    native = p.NativePwm2Switch(1 / f, duty, 2)
    assert _on_counts(native, 0, f, dt) == {want}


@pytest.mark.parametrize("f,duty,dt", GRID_CASES[:4])
def test_recorded_duty_equals_d_on_the_fixed_engine(f, duty, dt):
    """The duty read from ``switch_states`` is D exactly in every
    period when D*T/dt is a whole number."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_switch("S", "a", "b", 1e3, 1e-9)
    b.add_resistor("R", "b", "gnd", 10.0)
    bit = b.switch_index_of("S")
    sw = p.make_pwm_switch_fn(f, duty, bit, b.graph.num_switches)
    res = p.simulate(b, t_end=60 / f, dt=dt, switch_fn=sw, engine="pwl")
    rec = np.asarray(res.switch_states)[:, bit].astype(int)
    n = round(1 / (f * dt))
    # Row k is the mask of the step that ended at t_k.
    per = {int(rec[j * n + 1:(j + 1) * n + 1].sum())
           for j in range((len(rec) - 1) // n)}
    assert per == {round(duty * n)}


def test_dead_time_pair_on_steps_are_exact():
    f, dt = 100e3, 1e-7
    for duty, td, hs, ls in ((0.5, 2e-7, 48, 48), (0.25, 3e-7, 22, 72)):
        sw = p.make_dead_time_pwm_pair_fn(f, duty, 0, 1, 2, td)
        assert _on_counts(sw, 0, f, dt) == {hs}
        assert _on_counts(sw, 1, f, dt) == {ls}


def test_control_pwm_generator_is_grid_exact():
    from pulsim.control import PwmGenerator
    g = PwmGenerator(frequency=100e3)
    n_on = {sum(g.update(duty=0.25, t=k * 1e-7) for k in range(j * 100, j * 100 + 100))
            for j in range(200)}
    assert n_on == {25.0}


@pytest.mark.parametrize("f,duty,dt", GRID_CASES)
def test_control_pwm_on_is_grid_exact(f, duty, dt):
    from pulsim.control import pwm_on
    n = round(1 / (f * dt))
    per = {sum(pwm_on(k * dt, 1 / f, duty) for k in range(j * n, (j + 1) * n))
           for j in range(200)}
    assert per == {round(duty * n)}


def test_bind_pi_to_switch_is_grid_exact():
    """The closed-loop switch_fn used `(t % T) / T`: 50 or 51 on-steps
    of 50 at 100 kHz, dt = 1e-7."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_switch("S", "a", "b", 1e3, 1e-9)
    b.add_resistor("R", "b", "gnd", 10.0)
    pi = p.PIController(Kp=0.0, Ki=0.0, output_min=0.0, output_max=1.0)
    cl = p.control.bind_pi_to_switch(b, pi=pi, measured=lambda x: 0.0,
                                     setpoint=0.0, switch="S", freq=100e3)
    assert _on_counts(cl.switch_fn, b.switch_index_of("S"), 100e3, 1e-7,
                      periods=600) == {50}


@pytest.mark.parametrize("period,width,dt", [(2e-5, 6e-6, 2e-7), (1e-5, 2.5e-6, 1e-7)])
def test_pulse_source_width_is_exact_on_the_fixed_engine(period, width, dt):
    """The periodic PULSE source wrapped its time with fmod: 29 or 30
    grid points at v_pulsed per period (want 30) at 20 us / 6 us /
    0.2 us."""
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "a", "gnd", 0.0, 1.0, 0.0, width, period=period)
    b.add_resistor("R", "a", "gnd", 1.0)
    res = p.simulate(b, t_end=300 * period, dt=dt, engine="pwl")
    v = np.asarray(res.v("a"))
    n = round(period / dt)
    per = {int((v[j * n + 1:(j + 1) * n + 1] > 0.5).sum())
           for j in range((len(v) - 1) // n)}
    assert per == {round(width / dt)}


def test_helpers_return_a_switch_schedule_with_edges():
    sw = p.make_dead_time_pwm_pair_fn(100e3, 0.25, 0, 1, 2, 1e-7)
    assert isinstance(sw, p.SwitchSchedule)
    assert sw.has_edges
    edges, t = [], 0.0
    for _ in range(4):
        t = sw.next_edge_after(t)
        edges.append(t)
    assert edges == pytest.approx([2.4e-6, 2.5e-6, 9.9e-6, 10e-6], rel=1e-12)
    combo = p.make_combined_switch_fn(2, [sw, p.make_pwm_switch_fn(30e3, 0.2, 1, 2)])
    assert combo.has_edges
    mixed = p.make_combined_switch_fn(2, [sw, lambda t: p.SwitchStateMask(2)])
    assert not mixed.has_edges
    assert math.isinf(mixed.next_edge_after(0.0))


# ---------------------------------------------------------------------------
# P2 — DSED synchronous buck with dead time
# ---------------------------------------------------------------------------

F, D, TD = 100e3, 0.25, 100e-9
T_END, T_FROM = 2e-3, 1.5e-3


def _sync_buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet("QH", "vin", "sw", R_on=10e-3)
    b.add_mosfet("QL", "sw", "gnd", R_on=10e-3)
    b.add_inductor("L", "sw", "vout", 22e-6)
    b.add_capacitor("C", "vout", "gnd", 100e-6)
    b.add_resistor("RL", "vout", "gnd", 1.2)
    return b


def _pwm(b):
    return p.make_dead_time_pwm_pair_fn(
        F, D, b.switch_index_of("QH"), b.switch_index_of("QL"),
        b.graph.num_switches, TD)


def _summary(b, res):
    t = np.asarray(res.times)
    v = p.time_average(t, np.asarray(res.v("vout")), t_from=T_FROM)
    s = np.asarray(res.switch_states)
    w = t[1:] >= T_FROM
    dtk = np.diff(t)[w]
    frac = {n: float(np.sum(s[1:, b.switch_index_of(n)][w] * dtk) / np.sum(dtk))
            for n in ("QH", "QH_body", "QL", "QL_body")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loss = {e["name"]: e["P_avg"] for e in p.device_loss_summary(b, res)
                if e["name"] in frac}
    return v, frac, loss


@pytest.fixture(scope="module")
def pwl_reference():
    b = _sync_buck()
    res = p.simulate(b, t_end=T_END, dt=5e-9, switch_fn=_pwm(b), engine="pwl")
    return _summary(b, res)


def _check_against_reference(got, ref):
    v, frac, loss = got
    v_ref, frac_ref, loss_ref = ref
    assert v == pytest.approx(v_ref, rel=2e-3)
    # Dead time: the LS body diode carries the current while both
    # switches are off (76 % on the reference, where it then shares
    # the LS on-time); before the fix it never turned on (0.0000).
    for name in ("QH", "QL", "QL_body"):
        assert frac[name] == pytest.approx(frac_ref[name], abs=3e-3), name
    assert frac["QH_body"] < 1e-3
    # Before: QL 1.27 W, QL_body 0 W against 7.2 mW / 74 mW.
    for name in ("QH", "QL", "QL_body"):
        assert loss[name] == pytest.approx(loss_ref[name], rel=0.03), name


def test_dsed_sync_buck_matches_pwl_with_a_schedule(pwl_reference):
    b = _sync_buck()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)   # no polling warning
        res = p.simulate(b, t_end=T_END, switch_fn=_pwm(b), engine="dsed")
    _check_against_reference(_summary(b, res), pwl_reference)


def test_dsed_bisects_the_edges_of_a_plain_callable(pwl_reference):
    """A plain callable (no next_edge_after) is sampled in 1 us windows
    (4 samples each until learned) and each change is bisected to the
    edge: the 100 ns dead time survives."""
    b = _sync_buck()
    sched = _pwm(b)
    plain = lambda t: sched(t)  # noqa: E731
    with pytest.warns(UserWarning, match="narrower than 2.5e-07 s"):
        res = p.simulate(b, t_end=T_END, switch_fn=plain, engine="dsed")
    _check_against_reference(_summary(b, res), pwl_reference)


def test_trbdf2_sync_buck_matches_pwl_with_a_schedule(pwl_reference):
    b = _sync_buck()
    res = p.simulate(b, t_end=T_END, dt=1e-6, switch_fn=_pwm(b),
                     engine="trbdf2")
    _check_against_reference(_summary(b, res), pwl_reference)


def test_dsed_without_switch_fn_does_not_warn_about_polling():
    """The default all-closed mask is constant; the polling warning
    spoke of "this plain Python switch_fn" the user never passed."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "b", 1.0)
    b.add_capacitor("C", "b", "gnd", 1e-6)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        p.simulate(b, t_end=1e-5, engine="dsed")
    assert not [w for w in rec if "next_edge_after" in str(w.message)]


class _RoundoffEdgeGate:
    """A user schedule whose reported edge and state disagree by round-off: the edge is
    (k + D) P, the state ((t / P) % 1) < D, so at some edges the state still reads the
    old side at the reported instant (review 2026-12-11r K)."""

    def __init__(self, b, D, P):
        self.i1, self.i2, self.D, self.P = b.switch_index_of("S1"), b.switch_index_of("S2"), D, P

    def __call__(self, t):
        g = ((t / self.P) % 1.0) < self.D
        m = p.SwitchStateMask(2)
        m.set(self.i1, g)
        m.set(self.i2, not g)
        return m

    def next_edge_after(self, t):
        k = math.floor(t / self.P)
        for c in (k * self.P, (k + self.D) * self.P, (k + 1) * self.P, (k + 1 + self.D) * self.P):
            if c > t + 1e-15:
                return c
        return math.inf


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("D", [0.37, 0.3612])
def test_a_user_edge_the_state_reads_late_by_round_off_still_switches_there(engine, D):
    """pwl held the old state to the next grid step whenever the state at the reported
    edge read the old side (duty 0.3612 read 0.37709 at 1 us; 0.37 read 0.37175, edges on
    grid points among them). It now reads the new state halfway to the next edge.
    Duty from the circuit, exact for a half bridge into L + R: D = ((R + r) * avg(i) +
    L * di / T) / V; the same schedule without next_edge_after reads it within 1e-7 on
    both engines (4e-12 on pwl with it now)."""
    V, R, L, RON, P = 20.0, 10.0, 10e-3, 1e-3, 5e-5
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "bus", "0", V)
    b.add_switch("S1", "bus", "x", 1.0 / RON, 1e-9)
    b.add_switch("S2", "x", "0", 1.0 / RON, 1e-9)
    b.add_inductor("L1", "x", "o", L)
    b.add_resistor("RL", "o", "0", R)
    r = p.simulate(b, 6e-3, 1e-6 if engine == "pwl" else None, engine=engine,
                   switch_fn=_RoundoffEdgeGate(b, D, P))
    a, c = 2e-3, 6e-3
    ia, ic = np.interp([a, c], np.asarray(r.times), np.asarray(r.i("L1")))
    d = ((R + RON) * r.avg("i(L1)", a, c) * (c - a) + L * (ic - ia)) / (V * (c - a))
    assert abs(d - D) < 1e-6, d


class _ShiftedEdgeGate(_RoundoffEdgeGate):
    """The same schedule with its state read `lag` seconds late (lag > 0) or early (< 0)
    against the edges it reports (review 2026-12-11y R2)."""

    def __init__(self, b, D, P, lag):
        super().__init__(b, D, P)
        self.lag = lag

    def __call__(self, t):
        return super().__call__(t - self.lag)


@pytest.mark.parametrize("sign", [1, -1], ids=["late", "early"])
@pytest.mark.parametrize("lag", [1, 63, 65, 1e3, 1e6, "0.1", "0.5", "0.999", "1.5", "8.9"])
def test_a_user_edge_switches_there_whatever_the_state_lag(lag, sign):
    """pwl read a disagreeing edge's new state 64 ulp past it, so a state that flipped 65
    ulp late was held to the next step (a cliff at 64 ulp: duty -1.2e-3 from 63 ulp on). A
    late state is now read just before the next reported edge; a step start that reads the
    next edge's early state, or the last edge's late one, keeps the state the edges left
    (an early state across the grid point, a tenth of a step: -1.2e-3 before; half a step
    late read +1.27e-2 with the midpoint read of 4b5e0e74). Lags in ulp of the edge time
    (6e-3 s) and in steps of 1 us, up to 8.9 steps; D = 0.3612 at 20 kHz, so a late lag
    also reads the run's start (t = 0, an edge) on the old side. Within the run a lag up to
    just under the gap to the neighbouring edge is read right; at the start only one below
    half the distance to the first reported edge (9.03 steps here: the start's middle tells
    late from early; 17.9 steps inverts the switch, documented). Duty from the circuit as
    above; measured +3.0e-13 at every lag in both directions."""
    D, P, dt = 0.3612, 5e-5, 1e-6
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "bus", "0", 20.0)
    b.add_switch("S1", "bus", "x", 1e3, 1e-9)
    b.add_switch("S2", "x", "0", 1e3, 1e-9)
    b.add_inductor("L1", "x", "o", 10e-3)
    b.add_resistor("RL", "o", "0", 10.0)
    a, c = 2e-3, 6e-3
    shift = float(lag) * dt if isinstance(lag, str) else lag * 2.220446049250313e-16 * c
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, c, dt, engine="pwl",
                       switch_fn=_ShiftedEdgeGate(b, D, P, sign * shift))
    ia, ic = np.interp([a, c], np.asarray(r.times), np.asarray(r.i("L1")))
    duty = ((10.0 + 1e-3) * r.avg("i(L1)", a, c) * (c - a) + 10e-3 * (ic - ia)) / (20.0 * (c - a))
    assert abs(duty - D) < 1e-9, duty - D


class _SpuriousEdgeGate(_ShiftedEdgeGate):
    """The schedule also reports a no-op edge at (k + s) P (no state change there)."""

    def __init__(self, b, D, P, lag, s):
        super().__init__(b, D, P, lag)
        self.s = s

    def next_edge_after(self, t):
        k = math.floor(t / self.P)
        c = sorted(x for j in (k - 1, k, k + 1, k + 2)
                   for x in (j * self.P, (j + self.D) * self.P, (j + self.s) * self.P) if x > t + 1e-15)
        return c[0] if c else math.inf


def _half_bridge():
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "bus", "0", 20.0)
    b.add_switch("S1", "bus", "x", 1e3, 1e-9)
    b.add_switch("S2", "x", "0", 1e3, 1e-9)
    b.add_inductor("L1", "x", "o", 10e-3)
    b.add_resistor("RL", "o", "0", 10.0)
    return b


def _duty(r, a, c):
    ia, ic = np.interp([a, c], np.asarray(r.times), np.asarray(r.i("L1")))
    return ((10.0 + 1e-3) * r.avg("i(L1)", a, c) * (c - a) + 10e-3 * (ic - ia)) / (20.0 * (c - a))


@pytest.mark.parametrize("D,s", [(0.25, 0.3125), (0.25, 0.0125), (0.25, 0.5), (0.3612, 0.37), (0.3612, 0.005)])
def test_a_reported_edge_with_no_state_change_moves_nothing(D, s):
    """With an exact state callable, a spurious edge (no state change) reported beside the
    real ones is a no-op: the run is bit-identical to the same schedule without it. 4b5e0e74
    held a real edge on a grid point to the spurious edge when it was the next step's first
    (duty +-1.25e-2 at P = 40 steps, D = 0.25; review 2026-12-12d)."""
    P, dt, c = (40e-6 if D == 0.25 else 5e-5), 1e-6, 6e-3
    b = _half_bridge()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = p.simulate(b, c, dt, engine="pwl", switch_fn=_ShiftedEdgeGate(b, D, P, 0.0))
        r1 = p.simulate(b, c, dt, engine="pwl", switch_fn=_SpuriousEdgeGate(b, D, P, 0.0, s))
    np.testing.assert_array_equal(np.asarray(r1.times), np.asarray(r0.times))
    np.testing.assert_array_equal(np.asarray(r1.states), np.asarray(r0.states))
    assert abs(_duty(r1, 2e-3, c) - D) < 1e-9


@pytest.mark.parametrize("lag", [0.0, 0.05, -0.05, 63 * 2.220446049250313e-16 * 6e-3 / 1e-6])
def test_a_pulse_shorter_than_a_step_keeps_its_width_whatever_the_state_lag(lag):
    """A 0.4-step pulse (D = 0.008 at P = 50 steps) whose state is late by 63 ulp or 0.05
    step read +9.5e-4 on 4b5e0e74; both edges inside one step switch at the reported
    instants (lag in steps of 1 us)."""
    D, P, dt, c = 0.008, 50e-6, 1e-6, 6e-3
    b = _half_bridge()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, c, dt, engine="pwl", switch_fn=_ShiftedEdgeGate(b, D, P, lag * dt))
    assert abs(_duty(r, 2e-3, c) - D) < 1e-9
