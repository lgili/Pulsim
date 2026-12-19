"""TR-BDF2 restart after an event (update-trbdf2-post-event-restart).

After every gate edge the variable-step engine collapsed its step and
climbed back: the companion history still held the PRE-edge derivative
(inductor voltage, capacitor current), so the first post-edge step had
an O(h) error the controller rightly refused, and the post-edge memory
stored the accepted step, which can only shrink. On the 24 V buck of
the core review (numerics/p6_ratchet.py, p5_trbdf2_edges.py) the
rising-edge step was 8.26e-13 s for the whole 400-period run.

Counters, not wall time: accepted steps, solves and the first step
after each edge.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm

import pulsim as p

from tests._esdirk43_param import generate, per_integrator, trbdf2_integrator  # noqa: E402,F401

# the variable-step event tests also run on integrator='esdirk43'
# (add-high-order-stiff-integrator 4.3; see tests/_esdirk43_param.py)
pytestmark = pytest.mark.usefixtures("trbdf2_integrator")


def pytest_generate_tests(metafunc):
    generate(metafunc)

VIN, L, C, GON, GOFF, T, T0 = 24.0, 100e-6, 47e-6, 1e3, 1e-9, 1e-5, 2e-6
NPER = 400
PERIODS = (1, 2, 3, 5, 10, 50, 100, 399)


def _buck(R, D, **kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", VIN)
    b.add_switch("S", "vin", "sw", GON, GOFF)
    b.add_diode("D1", "gnd", "sw", GON, GOFF)
    b.add_inductor("L", "sw", "vout", L)
    b.add_capacitor("C", "vout", "gnd", C)
    b.add_resistor("RL", "vout", "gnd", R)
    n = b.graph.num_switches
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        ph = (t - T0) / T
        fr = ph - np.floor(ph + 1e-9)
        m.set(k, bool(t >= T0 - 1e-13 and fr < D - 1e-9))
        return m
    return p.simulate(b, t_end=T0 + NPER * T, engine="trbdf2",
                      switch_fn=fn, **kw)


def _ccm_exact():
    """x = [i_L, v_C] at T0 + NPER*T: CCM buck, piecewise LTI, expm."""
    def prop(gs, gd, x, dt):
        k = 1 / (gs + gd)
        M = np.zeros((3, 3))
        M[:2, :2] = [[-k / L, -1 / L], [1 / C, -1 / (1.0 * C)]]
        M[0, 2] = gs * VIN * k / L
        E = expm(M * dt)
        return E[:2, :2] @ x + E[:2, 2]
    x = np.zeros(2)
    for _ in range(NPER):
        x = prop(GON, GOFF, x, 0.5 * T)
        x = prop(GOFF, GON, x, 0.5 * T)
    return x


def _post_edge_step(t, te):
    k = int(np.argmin(np.abs(t - te)))
    assert abs(t[k] - te) < 1e-12, "edge not landed"
    if t[k + 1] - te < 1e-9:  # the committed edge probe (h_probe)
        k += 1
    return t[k + 1] - t[k]


# one run per integrator (tests/_esdirk43_param.py)
ccm = pytest.fixture(name="ccm")(per_integrator(lambda: _buck(1.0, 0.5)))
dcm = pytest.fixture(name="dcm")(per_integrator(lambda: _buck(50.0, 0.3)))


def test_ccm_post_edge_step_and_steps_per_period(ccm):
    """The first step after every edge is sized by a true estimate: above
    1e-8 s at every listed period (8.26e-13 s on the rising edge before
    this change) and at most 8 accepted steps per period (18 before)."""
    t = np.asarray(ccm.times)
    for n in PERIODS:
        for te in (T0 + n * T, T0 + (n + 0.5) * T):
            assert _post_edge_step(t, te) > 1e-8
    st = ccm._trbdf2_stats
    assert st["n_accept"] <= 8 * NPER
    assert st["n_derivative_refreshes"] >= st["n_gate_events"]
    assert st["h_post_event_min"] > 1e-8
    assert st["n_refresh_probes"] == 0   # the edge cascade's probe serves


def test_ccm_error_not_above_twice_the_previous(ccm):
    """End-of-run error against the expm reference: at most twice the
    value before this change (9.84e-4, max of the i_L and v_C errors at
    the default tolerances, probes/trbdf2_baseline.json)."""
    xe = _ccm_exact()
    err = max(abs(np.asarray(ccm.i("L"))[-1] - xe[0]),
              abs(np.asarray(ccm.v("vout"))[-1] - xe[1]))
    assert err < 2 * 9.84e-4


def test_dcm_no_step_below_1e_11(dcm):
    """No integration step below 1e-11 s. Runs of accepted steps between
    4e-14 and 1e-12 s before the post-event restart; 2,606 below 1e-11 s
    before the filtered SDIRK restart on piecewise-linear circuits
    (1,806 of them in the tau ~ 2e-13 s L*g_off mode after each diode
    turn-off, which the raw estimate read as error at any h).

    The only shorter intervals are the two samples recorded AT an event by
    design: the committed gate-edge probe (one per edge) and the post-event
    record of a diode event (one per event). Each starts at an event
    instant; structurally exact, so their count is bounded exactly. The
    run's first nanosecond (h_init) is left out."""
    t = np.asarray(dcm.times)
    k = np.flatnonzero(np.diff(t) < 1e-11)
    k = k[t[k] > 1e-9]   # the start: h_init and the first diode turn-on
    edges = np.concatenate([T0 + np.arange(NPER + 1) * T,
                            T0 + (np.arange(NPER) + 0.3) * T])
    ev = np.asarray([e.t_estimated for e in dcm.commutation_events])
    inst = np.sort(np.concatenate([edges, ev]))
    j = np.clip(np.searchsorted(inst, t[k]), 1, len(inst) - 1)
    dist = np.minimum(np.abs(inst[j] - t[k]), np.abs(inst[j - 1] - t[k]))
    # 5e-13: well above the landing's h_min noise (4e-14) and below the
    # record after a turn-off (>= 9.6e-11 s here), so a short step after
    # the record does not pass as "at the event".
    assert dist.max(initial=0.0) < 5e-13   # every short interval is at an event
    assert len(k) <= len(inst)
    assert dcm._trbdf2_stats["n_diode_events"] > NPER // 2   # the DCM turn-offs ran


def _mosfet_half_bridge(engine, **kw):
    T = 1e-5
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "vdc", "gnd", 48.0)
    b.add_mosfet_level1("M1", "vdc", "sw", "g1", K=20.0, V_T=3.0)
    b.add_mosfet_level1("M2", "sw", "gnd", "g2", K=20.0, V_T=3.0)
    b.add_pulse_voltage_source("Vg1", "g1", "sw", 0.0, 12.0, 0.2e-6, 4.6e-6, T)
    b.add_pulse_voltage_source("Vg2", "g2", "gnd", 0.0, 12.0, 5.2e-6, 4.6e-6, T)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", 5.0)
    return p.simulate(b, t_end=50 * T, engine=engine, **kw)


def _time_mean(res, node):
    t = np.asarray(res.times)
    return float(np.trapezoid(np.asarray(res.v(node)), t) / (t[-1] - t[0]))


def test_body_diode_events_restart_with_an_l_stable_step():
    """One SDIRK(2,2) step after each diode event: TR-BDF2's first step
    read the pre-event derivative of the body-diode commutation. The
    output mean was 5.7 mV off the fixed engine at T/4000 (2.0e-4 V
    with the SDIRK step), in 1555 steps and 772 rejects (1280, 173)."""
    ref = _time_mean(_mosfet_half_bridge("pwl", dt=1e-5 / 4000), "out")
    res = _mosfet_half_bridge("trbdf2")
    st = res._trbdf2_stats
    assert st["n_sdirk_steps"] > 0
    # 2.36e-4 V and 101 rejects with the restart size remembered per
    # diode transition (240 rejects before: 215 of them the restart
    # step taken at the pre-event h and rejected once).
    assert abs(_time_mean(res, "out") - ref) < 3e-4
    assert st["n_reject"] < 200


def test_diode_event_is_recorded_where_it_happens():
    """ll08_buck_mosfet: the SDIRK restart step after a diode event may be
    long (500 ns), and V(sw) jumps at the event. With no sample between
    the event and that step's end the record ramped across it (strict
    error 0.00231 -> 0.0252, edge instants 0.48 us late). The cascade's
    probe under the post-event bits is recorded right after the event."""
    res = _mosfet_half_bridge("trbdf2")
    t = np.asarray(res.times)
    ev = np.array([e.t_estimated for e in res.commutation_events])
    assert ev.size > 100
    assert np.all(np.diff(t) > 0)
    nxt = t[np.searchsorted(t, ev, side="right")]
    assert (nxt - ev).max() < 1e-9


def _tick_buck(**form):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "sw", 100.0, 1e-6, **form)
    b.add_diode("D", "gnd", "sw", 100.0, 1e-6, **form)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 100e-6)
    b.add_resistor("R", "out", "gnd", 10.0)
    return b


def _edges_sampled(r, k_sw):
    """(rising with a post-edge sample within 1 ns, rising, falling with
    one, falling) of switch column k_sw."""
    t = np.asarray(r.times)
    s = np.asarray(r.switch_states)[:, k_sw]
    k = np.flatnonzero(s[1:] != s[:-1])
    near = (t[k + 1] - t[k]) < 1e-9
    up = s[k + 1]
    return (int(np.sum(near & up)), int(np.sum(up)),
            int(np.sum(near & ~up)), int(np.sum(~up)))


def test_a_rising_edge_on_a_controller_tick_gets_its_post_edge_sample():
    """A closed loop's period start is both a tick and a rising edge. The
    tick now fires before the edge probe is committed; before, the commit
    was refused there and 0 of 199 rising edges had a sample just after the
    edge (V(sw) ramped across the first post-edge step). Every edge, both
    directions, structurally."""
    Tp = 1e-5
    b = _tick_buck()
    pi = p.PIController(Kp=0.02, Ki=40.0, output_min=0.1, output_max=0.9)
    loop = p.bind_pi_to_switch(b, pi=pi,
                               measured=lambda x, i=b.node_id_of("out"): x[i],
                               setpoint=5.0, switch="S", freq=1 / Tp)
    r = p.simulate(b, 2e-3, engine="trbdf2", switch_fn=loop.switch_fn,
                   step_observer=loop.step_observer)
    up_s, up, dn_s, dn = _edges_sampled(r, b.switch_index_of("S"))
    assert up > 150 and dn > 150
    assert (up_s, dn_s) == (up, dn)
    assert r._trbdf2_stats["n_ctrl_ticks"] == 200


def test_the_pulse_cap_follows_the_recent_pulses():
    """An opaque gate caps the step at twice the narrowest pulse it has
    shown. That was a run-wide minimum: one 1 ns pulse at start-up held
    every later step at 2 ns (cl_boost_pi: 519,783 steps in 0.3 ms). It now
    follows each gate bit's last pulses, lifted between predicted toggles of
    a periodic direction; the quiet gap before the 10 ns PWM pulses keeps the
    run's minimum, so none of them is stepped over (the cap that lapsed
    there missed 4 of 99). The 1 ns pulse rises on a source breakpoint (a
    step always ends there, whatever the start-up steps), so its rise is a
    step start and its fall is located: gate_pulse_min proves it was seen."""
    Tp = 1e-5
    b = _tick_buck()
    k = b.switch_index_of("S")
    b.add_pulse_voltage_source("Vmark", "mark", "gnd", 0.0, 1.0, 1e-8, 1.0)
    b.add_resistor("Rmark", "mark", "gnd", 1e3)

    def fn(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        on = (1e-8 <= t < 1.1e-8) or (t >= 1e-5 and (t % Tp) < 1e-3 * Tp)
        m.set(k, bool(on))
        return m
    with warnings.catch_warnings():   # undersampling depends on the start-up steps
        warnings.filterwarnings("ignore", message=".*narrower than the spacing")
        r = p.simulate(b, 1e-3, engine="trbdf2", switch_fn=fn)
    assert r._trbdf2_stats["gate_pulse_min"] < 2e-9
    t = np.asarray(r.times)
    assert np.diff(t[t > 0.5e-3]).max() > 1e-7      # 2e-9 before
    up_s, up, dn_s, dn = _edges_sampled(r, k)
    assert (up, dn) == (100, 100)                    # every edge landed
    assert r._trbdf2_stats["n_accept"] < 20_000
    # Once the rises prove periodic, the long phase is not capped: the
    # steady state costs what the same PWM with declared edges costs (the
    # run-wide 1 ns minimum: 2 ns steps, 250,000 in this window).
    ref = p.simulate(b, 1e-3, engine="trbdf2", switch_fn=p.make_pwm_switch_fn(
        1 / Tp, 1e-3, k, b.graph.num_switches))
    tr = np.asarray(ref.times)
    assert np.sum(t > 0.5e-3) <= 2 * np.sum(tr > 0.5e-3)


def _opaque_pulses(form, rises, widths, t_end=1e-3):
    """The tick buck driven by an opaque gate: pulse i is high on
    [rises[i], rises[i] + widths[i]). The first pulse rises on a source
    breakpoint, so a step ends there whatever the start-up steps: it is
    seen. A first pulse narrower than the step's h/4 sampling is otherwise
    seen only by chance: at h = h_max = 1 us the four regular samples are
    250 ns apart and phase-locked to the 10 us period, so only the walking
    sample can hit a 100 ns pulse, one time in ten. Returns
    (the last pre-edge sample, the first post-edge sample, whether it
    rose) at every recorded edge, and the run."""
    b = _tick_buck(**form)
    k = b.switch_index_of("S")
    b.add_pulse_voltage_source("Vmark", "mark", "gnd", 0.0, 1.0, rises[0], 1.0)
    b.add_resistor("Rmark", "mark", "gnd", 1e3)
    ra, wa = np.asarray(rises), np.asarray(widths)

    def fn(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        i = np.searchsorted(ra, t, side="right") - 1
        m.set(k, bool(i >= 0 and t - ra[i] < wa[i]))
        return m
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*narrower than the spacing")
        r = p.simulate(b, t_end, engine="trbdf2", switch_fn=fn)
    t = np.asarray(r.times)
    s = np.asarray(r.switch_states)[:, k]
    j = np.flatnonzero(s[1:] != s[:-1])
    return t[j], t[j + 1], s[j + 1], r


def _assert_edges(form, rises, widths, t_end=1e-3):
    pre, post, up, r = _opaque_pulses(form, rises, widths, t_end)
    ra = np.asarray(rises)
    edges = np.sort(np.r_[ra, ra + np.asarray(widths)])
    assert (int(np.sum(up)), int(np.sum(~up))) == (len(ra), len(ra))
    assert np.all(up[0::2]) and not np.any(up[1::2])
    # The stated event tolerance: an edge is bisected until its bracket is
    # at most h_min (span * 1e-11 here); the step lands on the bracket's
    # post-edge end, recorded under the pre-edge gate (the left limit), and
    # the post-edge sample follows within 1 ns. Algorithm bounds, not pins.
    h_min = 1e-11 * t_end
    assert np.all(pre >= edges) and np.all(pre - edges <= h_min)
    assert np.all(post - pre < 1e-9)
    return r


@pytest.mark.parametrize("form", [{"form": "conductance"}, {"form": "branch"}],
                         ids=["conductance", "branch"])
def test_a_gate_that_gets_faster_loses_no_pulse(form):
    """A 100 ns pulse every third period, then every period (pulse skipping
    resuming). Once the first pulse is seen the step is capped at twice it
    while the gate is quiet, the rises prove periodic at 3T and the cap
    lifts between them; the new pulses come where none is predicted, and
    only the gate samples inside the lifted step can see them: they stay
    half a pulse apart. Every edge, structurally, on both device forms.
    (The first pulse used to be left to chance: both forms missed the 30 us
    pulse, and the branch form's walking sample missed the 60 us one too.)"""
    Tp, w = 1e-5, 1e-7
    rises = [n * Tp for n in range(3, 100) if n % 3 == 0 or n * Tp >= 3e-4 - 1e-12]
    _assert_edges(form, rises, [w] * len(rises))


@pytest.mark.parametrize("form", [{"form": "conductance"}, {"form": "branch"}],
                         ids=["conductance", "branch"])
def test_a_narrow_pulse_after_a_long_quiet_stretch_is_seen(form):
    """A 400 ns pulse, 300 us of nothing, then 220 ns pulses. Over the quiet
    stretch the step is capped at twice the narrowest pulse seen (800 ns)
    and sampled at a quarter of it, so a pulse at least half as wide as the
    narrowest seen cannot fit between two samples: the 220 ns pulses are
    narrower than the steps before them and than h_max / 4, and comparing
    the gate at the two ends of a step would miss each one."""
    rises = [3e-5, 3.3e-4 + 1.234e-7, 6.3e-4 + 3.21e-8, 6.4e-4 + 5e-9]
    r = _assert_edges(form, rises, [4e-7, 2.2e-7, 2.2e-7, 2.2e-7])
    t = np.asarray(r.times)
    q = np.diff(t[(t > 5e-5) & (t < 3.3e-4)])
    assert q.max() > 2.2e-7           # the quiet steps are wider than the pulse


def test_a_learned_probe_floor_leaves_the_turn_offs_unchanged():
    """A capacitor held only by two OFF diodes (1e-9 S against 2C/h) has an
    exactly zero pivot at a femtosecond probe, so the run learns a probe
    floor (> 0), and the buck's DCM turn-offs land with that floor in force.
    The island is decoupled: the buck must read what it reads without it.
    No reachable run has the floor move a secant landing past its root
    (n_interp_floor_landings stays 0 here; a floor large enough aborts in a
    step solve first, DECISIONS #31), so that branch is not asserted."""
    def run(island):
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", VIN)
        b.add_switch("S", "vin", "sw", GON, GOFF)
        b.add_diode("D1", "gnd", "sw", GON, GOFF)
        b.add_inductor("L", "sw", "vout", L)
        b.add_capacitor("C", "vout", "gnd", C)
        b.add_resistor("RL", "vout", "gnd", 20.0)
        if island:
            # legacy subject: the conductance form's 1e-9 S OFF leakage makes the pivot
            b.add_diode("Dx", "x", "gnd", GON, 1e-9, form="conductance")
            b.add_diode("Dy", "gnd", "y", GON, 1e-9, form="conductance")
            b.add_capacitor("Cf", "x", "y", 1e-6)
        n, k = b.graph.num_switches, b.switch_index_of("S")

        def fn(t):
            m = p.SwitchStateMask(n)
            ph = (t - T0) / T
            m.set(k, bool(t >= T0 - 1e-13 and ph - np.floor(ph + 1e-9) < 0.3 - 1e-9))
            return m
        r = p.simulate(b, t_end=T0 + 100 * T, engine="trbdf2", switch_fn=fn)
        t = np.asarray(r.times)
        s = np.asarray(r.switch_states)[:, b.switch_index_of("D1")]
        off = t[:-1][s[:-1] & ~s[1:]]   # the last ON sample: the landing
        return r, off[off > 5e-6]       # past the start-up settle

    r0, off0 = run(False)
    r1, off1 = run(True)
    st = r1._trbdf2_stats
    assert st["probe_floor_used"] > 0
    assert len(off0) == len(off1) == 100
    # Both land to the localisation resolution max(h_min, 1e-4 h), which
    # differs with the step sequence: measured 5.0e-10 s.
    assert np.abs(off1 - off0).max() < 2.5e-9
    v0 = np.interp(np.asarray(r1.times), np.asarray(r0.times), np.asarray(r0.v("vout")))
    # Measured 6.0e-5 V (the two step sequences' own error), 40x under.
    assert np.abs(np.asarray(r1.v("vout")) - v0).max() < 1e-4 * VIN


def test_learning_a_periodic_opaque_gate_is_cheap():
    """cl_boost_pi's loop behind an opaque lambda: the PI starts from duty 0,
    so the first pulses are 0.28 ns and 0.585 ns before three rises prove
    the gate periodic. At a cap of 2 w those two periods took 26,490 steps
    (28,049 in 0.3 ms); at 64 w with the gate sampled every w/2 they take
    866 (2,357 in all, 1,594 with the edges declared). Same edges."""
    def loop_run(opaque):
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", 5.0)
        b.add_resistor("R_dcr", "vin", "n_l", 0.1)
        b.add_inductor("L1", "n_l", "sw", 47e-6)
        b.add_switch("SL", "sw", "gnd", 100.0, 1e-6)
        b.add_diode("D", "sw", "out", 100.0, 1e-6)
        b.add_capacitor("C", "out", "gnd", 470e-6, 10.0)
        b.add_resistor("R", "out", "gnd", 40.0)
        pi = p.PIController(Kp=0.005, Ki=50.0, output_min=0.0, output_max=0.9)
        loop = p.bind_pi_to_switch(b, pi=pi, measured="out", setpoint=10.0,
                                   switch="SL", freq=100e3)
        gate = loop.switch_fn
        with warnings.catch_warnings():   # the 0.28 ns start-up pulse
            warnings.filterwarnings("ignore", message=".*narrower than the spacing")
            r = p.simulate(b, 3e-4, engine="trbdf2",
                           switch_fn=(lambda t: gate(t)) if opaque else gate,
                           step_observer=loop.step_observer)
        s = np.asarray(r.switch_states)[:, b.switch_index_of("SL")]
        tt = np.asarray(r.times)[1:]
        # past the start-up pulses, not t_end; bounds off the 10 us edges
        t = (tt > 2.45e-5) & (tt < 3e-4 - 5e-6)
        return (r, int(np.sum(t & s[1:] & ~s[:-1])),
                int(np.sum(t & ~s[1:] & s[:-1])))

    r, up, dn = loop_run(True)
    _, up_e, dn_e = loop_run(False)
    assert (up, dn) == (up_e, dn_e)
    assert r._trbdf2_stats["n_accept"] < 10_000    # measured 2,357; 28,049 before


@pytest.mark.parametrize("form", [{"form": "conductance"}, {"form": "branch"}],
                         ids=["conductance", "branch"])
def test_a_quiet_bit_keeps_its_samples_while_another_bit_toggles(form):
    """Bit B: a 100 ns pulse (on a source breakpoint), then 60 ns pulses
    after ever longer quiet gaps; bit A: a 50 % opaque PWM at 10 us. B's
    quiet cap holds the step at twice the narrowest pulse, but the samples
    per step followed A's 5 us widths alone: one sample per step, and
    pulses at least half as wide as the narrowest seen went unseen. Every
    B edge, structurally."""
    Tp = 1e-5
    b = _tick_buck(**form)
    b.add_switch("S2", "vin", "x", 100.0, 1e-6, **form)
    b.add_resistor("Rx", "x", "gnd", 100.0)
    b.add_pulse_voltage_source("Vmark", "mark", "gnd", 0.0, 1.0, 3e-5, 1.0)
    b.add_resistor("Rmark", "mark", "gnd", 1e3)
    ka, kb = b.switch_index_of("S"), b.switch_index_of("S2")
    rises, widths, t0 = [3e-5], [1e-7], 3.01e-5
    for g in (1e-6, 3e-6, 7e-6, 15e-6, 31e-6, 63e-6, 127e-6, 255e-6):
        t0 += g + 1.7e-8 * len(rises)        # off any step grid
        rises.append(t0)
        widths.append(6e-8)
        t0 += 6e-8
    ra, wa = np.asarray(rises), np.asarray(widths)

    def fn(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(ka, bool((t % Tp) < 0.5 * Tp))
        i = np.searchsorted(ra, t, side="right") - 1
        m.set(kb, bool(i >= 0 and t - ra[i] < wa[i]))
        return m
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*narrower than the spacing")
        r = p.simulate(b, 1e-3, engine="trbdf2", switch_fn=fn)
    t = np.asarray(r.times)
    s = np.asarray(r.switch_states)[:, kb]
    j = np.flatnonzero(s[1:] != s[:-1])
    edges = np.sort(np.r_[ra, ra + wa])
    assert (int(np.sum(s[j + 1])), int(np.sum(~s[j + 1]))) == (len(ra), len(ra))
    pre = t[j]
    assert np.all(pre >= edges) and np.all(pre - edges <= 1e-11 * 1e-3)
