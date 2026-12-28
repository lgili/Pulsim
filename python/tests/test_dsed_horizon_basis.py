"""dsed without dt: the run's length must not change the trajectory.

Each mode's eigenbasis is judged over the whole run (t_end). Past a propagator defect of
1e-10 over that horizon the mode's step is Pade's (tier 2); the event scan's no-crossing
certificate, the output chord step and the projection read the basis only over one step,
so they keep it when it holds over one step. Before that, a longer t_end switched them
off and the scan lost grazing diode turn-ons (RCD clamp, k = 0.9999, t_end = 5e-5: 44
events where dt=1e-9 takes 48).

Both circuits are run on either side of the switch-over (nominal defects below in the
tests) and compared at their common instants. The defect is an eigenpair error: a few-ulp
change of a resistor moves it by 2x (fuzz seeds), so the side is not asserted; the result
must agree whichever side each run falls on. Over ONE step the RCD mode's pairs also sit at
the threshold (0.7e-10 .. 1.5e-10 under 1-ulp R / C changes): the scan's certificate reads
them up to 1e-6 (kScanPairBound), else 16 of 61 draws lost the turn-on. 15 more draws were
refused at 4.0 us: the Pade check E vs (E^{1/3})^3 read 1.67e-10 where E is 2.9e-12 off a
60-digit exponential (E^{1/3}'s own rounding); now none is refused (fuzz seeds 0..60).
"""
import warnings

import numpy as np
import pulsim as p


def _rcd(k):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_transformer("T", "vin", "sw", "sg", "sp", L_p=100e-6, L_s=100e-6, k=k)
    b.add_switch("Q", "sw", "gnd", 1e3, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", 10e-12)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "vin", 10e-9)
    b.add_resistor("Rc", "cl", "vin", 2e3)
    b.add_diode("D2", "sp", "vo", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vo", "sg", 47e-6)
    b.add_resistor("RL", "vo", "sg", 10.0)
    b.add_resistor("Rt", "sg", "gnd", 1e6)
    return b, 1e-5, 0.4


def _lc_clamp(cs=1e-12):
    """A lightly damped LC tank on a switch node (1 nH + 1 pF parasitic) clamped by a diode."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("L", "vin", "sw", 100e-6)
    b.add_switch("Q", "sw", "gnd", 1e3, 1e-9)
    b.add_capacitor("Cr", "sw", "gnd", 10e-9)
    b.add_resistor("Rp", "sw", "gnd", 1e6)
    b.add_inductor("Lk", "sw", "sx", 1e-9)
    b.add_capacitor("Cs", "sx", "gnd", cs)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "gnd", 1e-6)
    b.add_resistor("Rc", "cl", "gnd", 1e3)
    return b, 2e-5, 0.3


def _rcd_slow():
    """RCD flyback with L = 1 mH (ring 0.63 us) and a 9-ns Coss ring under it."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_transformer("T", "vin", "sw", "sg", "sp", L_p=1e-3, L_s=1e-3, k=0.9999)
    b.add_switch("Q", "sw", "gnd", 1e2, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", 10e-12)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "vin", 10e-9)
    b.add_resistor("Rc", "cl", "vin", 2e3)
    b.add_diode("D2", "sp", "vo", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vo", "sg", 47e-6)
    b.add_resistor("RL", "vo", "sg", 10.0)
    b.add_resistor("Rt", "sg", "gnd", 1e6)
    return b, 2e-5, 0.4


def _slow_fast():
    """A 6-us LC swing grazing a clamp under a 0.2-ns parasitic ring (1 nH, 1 pF)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("L", "vin", "sw", 100e-6)
    b.add_switch("Q", "sw", "gnd", 1e2, 1e-9)
    b.add_capacitor("Cr", "sw", "gnd", 10e-9)
    b.add_resistor("Rp", "sw", "gnd", 1e6)
    b.add_inductor("Lk", "sw", "sx", 1e-9)
    b.add_capacitor("Cs", "sx", "gnd", 1e-12)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "gnd", 1e-6)
    b.add_resistor("Rc", "cl", "gnd", 1e3)
    b.add_resistor("Rbig", "cl", "big", 1e3)
    b.add_capacitor("Cbig", "big", "gnd", 1.0)
    return b, 2e-5, 0.3


def _run(make, t_end, **kw):
    b, T, duty = make()
    n = b.graph.num_switches
    i = b.switch_index_of("Q")

    class Gate:   # Q on over [0, duty) of each period, edges announced exactly
        def __call__(self, t):
            m = p.SwitchStateMask(n)
            m.set(i, bool(((t / T) % 1.0 + 1e-12) % 1.0 < duty))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T) - 1
            while True:
                for e in ((k + 0.0) * T, (k + duty) * T):
                    if e > t * (1 + 1e-15) + 1e-18:
                        return float(e)
                k += 1

    fn = Gate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, switch_fn=fn, engine="dsed", **kw)


def _common(short, long_, t_end):
    """Event instants of both runs inside [0, t_end), and the states at them."""
    # res.n_events counts both: mode changes (event_times) and the diode predicates that
    # kept the mode (event_breaks); the release's late clamp turn-on was one of the latter
    ea, eb = (np.sort(np.concatenate([np.asarray(r.event_times),
                                      np.asarray(r.diagnostics.get("event_breaks", []))]))
              for r in (short, long_))
    ea, eb = ea[ea < t_end * (1 - 1e-9)], eb[eb < t_end * (1 - 1e-9)]
    return ea, eb


def _assert_same(short, long_, t_end):
    ea, eb = _common(short, long_, t_end)
    assert ea.size == eb.size, (ea.size, eb.size)
    # a lost or late grazing turn-on measured 1.4e-9 s .. 5.3e-8 s; agreement is ~1e-17 s
    assert np.max(np.abs(ea - eb)) < 1e-11
    xa = short.states[np.searchsorted(short.times, ea)]
    xb = long_.states[np.searchsorted(long_.times, eb)]
    scale = np.maximum(np.abs(long_.states).max(axis=0), 1e-30)
    # the late event read 1.8e-3 in the states; agreement is <= 1e-9 (two propagators)
    assert np.max(np.abs(xa - xb) / scale) < 1e-6


def test_rcd_clamp_events_do_not_depend_on_t_end():
    # t_end on period ends (1e-5): the last interval of each run then has the same next time
    # event, so the end-of-run projection rule (resolved_scale_) reads alike in all runs
    rcd = lambda: _rcd(0.9999)  # noqa: E731
    # nominal defect over the horizon 7.2e-11 (tier 1) and 1.6e-10 (tier 2, the basis kept)
    short = _run(rcd, 2e-5)
    long_ = _run(rcd, 5e-5)
    fine = _run(rcd, 5e-5, dt=1e-9)
    _assert_same(short, long_, 2e-5)
    # the referee's grid run: same events (the release took 44 for 48, 84 ns late at 17 us)
    _assert_same(long_, fine, 5e-5)


def test_lc_clamp_events_do_not_depend_on_which_side_of_the_tier_switch():
    # crosses the switch-over (defect 3.8e-11 at 2e-5, 1.9e-10 at 1e-4) with no grazing
    # turn-on: the result never depended on the side; it must stay so with the basis kept
    short = _run(_lc_clamp, 2e-5)
    mid = _run(_lc_clamp, 4e-5)
    long_ = _run(_lc_clamp, 1e-4)
    _assert_same(short, long_, 2e-5)
    _assert_same(mid, long_, 4e-5)


# A step without dt spans up to 10 us; its event scan is capped at 1024 intervals, so one
# interval (9.8 ns) can hold several periods of a fast ring. Two readers lost the first
# crossing there: a sign change bracketed several roots (the locator found a later one), and
# a grazing dip under a 0.2-ns ring ran out of halvings. Each case: the no-grid run gives
# the events of the dt = 1e-9 run (dt = 2.5e-10 and trbdf2 at rtol 1e-8 agree with it).


def test_rcd_slow_ring_turn_on_is_the_first_crossing():
    # the release took the clamp turn-on at 72.0062 us 8.9 ns late (one Coss ring period),
    # once t_end reached the 80 us gate edge (the step from 69.9 us then spans 10 us)
    coarse = _run(_rcd_slow, 8e-5)
    fine = _run(_rcd_slow, 8e-5, dt=1e-9)
    _assert_same(coarse, fine, 8e-5)


def test_grazing_dip_under_a_fast_ring_is_read():
    # a 2.3e-5 V approach to the clamp with a 0.2 ns ring on it: 6.5 ns late at 49.71 us
    coarse = _run(_slow_fast, 6e-5)
    fine = _run(_slow_fast, 6e-5, dt=1e-9)
    _assert_same(coarse, fine, 6e-5)


def test_lc_clamp_run_length_does_not_move_the_events():
    # 1 pF: a turn-off at 49.44 us moved 1.386 ns between t_end = 50 us and 100 us
    _assert_same(_run(_lc_clamp, 5e-5), _run(_lc_clamp, 1e-4), 5e-5)
    # 100 pF (2-ns ring): the 100 us run missed the re-turn-on 1.09 ns after the turn-off at
    # 48.847 us and was refused ("the event settle chose a wrong mode"); 50 us ran
    lc100 = lambda: _lc_clamp(1e-10)  # noqa: E731
    long_ = _run(lc100, 1e-4)
    _assert_same(_run(lc100, 5e-5), long_, 5e-5)
    _assert_same(long_, _run(lc100, 1e-4, dt=1e-9), 1e-4)


def _touch(eps):
    """An undamped 99-ps ring (250 pH, 1 pF) swinging 0..2 V; a clamp diode's threshold sits
    eps above its peak: no event ever. Q (always on) is an unrelated branch for the gate."""
    def make():
        b = p.CircuitBuilder()
        b.add_voltage_source("Vdc", "vd", "gnd", 1.0)
        b.add_inductor("Lf", "vd", "n", 2.5e-10)
        b.add_capacitor("Cf", "n", "gnd", 1e-12)
        b.add_voltage_source("Vcl", "cl", "gnd", 2.0 - 0.7 + eps)
        b.add_diode("Dc", "n", "cl", 1e3, 1e-9, V_th=0.7)
        b.add_voltage_source("Vaux", "ax", "gnd", 1.0)
        b.add_resistor("Rax", "ax", "am", 1e3)
        b.add_switch("Q", "am", "gnd", 1e3, 1e-9)
        return b, 1.0, 1.0
    return make


def test_ring_just_under_a_threshold_costs_no_extra_search():
    # The grazing search's budget grows with a capped interval's length (the fix above);
    # its certificate bounds a ring by twice its amplitude, so this ring was never
    # certified and every piece spent the whole budget for nothing (review: a 63-ps ring,
    # t_end 200 us, 3.3 s -> 28.5 s). Predicate reads at t_end = 20 us: 2.71e5 before that
    # fix, 2.08e6 with it; with the ring's own share taken out of the ends (its envelope
    # bounds the rest) 2057 at both margins (macOS; each interval certified at once).
    # (The 63-ps ring itself is refused at t = 0 on 4 of 21 ulp draws: not used here.) Bound 5e4: 24x the
    # measured count (no round-off can move it that far), 5x under the pre-fix count.
    for eps in (1e-6, 1e-2):
        r = _run(_touch(eps), 2e-5)
        assert len(r.event_times) == 0
        assert r.exact["n_predicate_evals"] < 50_000, (eps, r.exact["n_predicate_evals"])


def _flyback():
    """DCM flyback, coupling 0.9999: after each rectifier turn-off its voltage rings (6.28 ns)
    and grazes the threshold again for ~24 ps once per period, late in the run."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_transformer("T", "vin", "sw", "sg", "sp", L_p=50e-6, L_s=50e-6, k=0.9999)
    b.add_switch("Q", "sw", "gnd", 1e2, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", 100e-12)
    b.add_resistor("Rd", "sw", "gnd", 1e5)
    b.add_diode("D2", "sp", "vo", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vo", "sg", 47e-6)
    b.add_resistor("RL", "vo", "sg", 50.0)
    b.add_resistor("Rt", "sg", "gnd", 1e6)
    return b, 1e-5, 0.25


def test_a_turn_on_one_ring_period_after_a_turn_off_is_found():
    # After a turn-off the turn-on predicate starts inside its significance band (7e-13 V,
    # band 1.3e-11 V); the dip search needs a significant start, so a capped first scan
    # interval (7.3 ns on the 7.5 us step to the next gate edge) was never searched and the
    # turn-on 6.26 ns later, inside it, was lost: 1276 turn-ons where dt=1e-9 (and 5e-10)
    # takes 1361 over 190 us, every other one missed around 182.5 us. Bound 2: a grazing
    # blip decided at round-off; the defect missed 85.
    coarse = _run(_flyback, 1.9e-4)
    fine = _run(_flyback, 1.9e-4, dt=1e-9)
    n_c, n_f = ((np.asarray(list(r.event_types)).astype(int) == 2).sum() for r in (coarse, fine))
    assert n_f > 1300 and abs(int(n_c) - int(n_f)) <= 2, (n_c, n_f)
