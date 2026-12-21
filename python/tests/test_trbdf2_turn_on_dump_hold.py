"""trbdf2: a diode that turns on across a small capacitor is not turned off by the dump's ringing.

A flyback with 10 pF across its secondary winding: at each Q1 turn-off D1 turns on with the
10 pF at V_th = 0.7 V, and its 1 mOhm ON resistance dumps it into the 47 uF output (tau 10 fs).
The dump decays monotonically, but TR-BDF2's trapezoidal stage and step end flip its sign, which
read as a turn-off 20 fs after the turn-on; OFF, the winding current recharged the 10 pF in 8 ps
and D1 chattered (66 D1 events per period here, 4.46M steps to 0.3 ms). dsed holds D1 ON: two
D1 events per period (on at the turn-off, off when the secondary current ends).
"""

import warnings

import pulsim as p

T = 1e-5


def _isl_a():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw1", "sg1", "sp1", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw1", "gnd")
    b.add_diode("D1", "sp1", "vo1", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C1", "vo1", "sg1", 47e-6)
    b.add_resistor("RL1", "vo1", "sg1", 10.0)
    b.add_resistor("Rt1", "sg1", "gnd", 1e6)
    b.add_capacitor("Cx", "sp1", "sg1", 10e-12)
    n, k = b.graph.num_switches, b.switch_index_of("Q1")

    def fn(t):   # Q1 on for phase [0, 0.4)
        m = p.SwitchStateMask(n)
        m.set(k, bool(((t / T) % 1.0 + 1e-9) % 1.0 < 0.4))
        return m

    return b, fn


def test_diode_turned_on_across_small_cap_is_held_on():
    b, fn = _isl_a()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=3e-5, switch_fn=fn, engine="trbdf2")
    d1 = b.branch_index_of("D1")
    ev = [e for e in r.commutation_events if 1e-5 <= e.t_estimated < 3e-5 and e.branch_id == d1]
    # two periods, two D1 events each (4); the chatter read 132 (bound: 2x the exact count)
    assert len(ev) <= 8, [(e.t_estimated, e.branch_id, e.new_state) for e in ev[:12]]


def _bridge_capped(c=3.7e-10, f=10e3):
    # a light-load diode bridge with a capacitor across each diode: each turn-on dumps a
    # diode's capacitor (held), and the real turn-off comes ~7 us later, at the line peak
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "s", "c", 0.0, 10.0, f)
    b.add_resistor("Rs", "s", "a", 1.0)
    b.add_resistor("Rg", "c", "gnd", 1e6)
    for nm, an, ca in (("D1", "a", "p"), ("D2", "c", "p"), ("D3", "n", "a"), ("D4", "n", "c")):
        b.add_diode(nm, an, ca, 1e3, 1e-9, V_th=0.7)
        b.add_capacitor("C" + nm, an, ca, c)
    b.add_capacitor("C", "p", "n", 10e-6)
    b.add_resistor("RL", "p", "n", 1e4)
    return b


def _turn_offs(r, b, name):
    import numpy as np
    t, col = np.asarray(r.times), np.asarray(r.switch_states)[:, b.switch_index_of(name)]
    return t[np.nonzero(col[:-1] & ~col[1:])[0] + 1]


def test_held_bridge_diode_turns_off_where_dsed_does():
    # the worst case of a 24-point sweep (10 pF..10 nF across each diode): before the hold the
    # turn-on chattered (6372 turn-offs in 0.6 ms, average 9.463 V for dsed's 9.105 V); with a
    # hold read from the event list, D2 and D3 turning on together had one event, D3 was not held
    # and its turn-off took D2 along: the half-cycle's conduction was lost on 22 of 61 ulp draws
    # (49..67 turn-offs, D2's turn-off 6.7 us off, average 0.020 V off)
    b = _bridge_capped()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=6e-4, engine="trbdf2")
        x = p.simulate(_bridge_capped(), t_end=6e-4, engine="dsed")
    n_off = sum(len(_turn_offs(r, b, d)) for d in ("D1", "D2", "D3", "D4"))
    assert n_off <= 10, n_off   # dsed 4; 4..5 over draws 0..60 (bound 2x)
    for d in ("D2", "D3"):   # the real turn-off at the line peak: <= 4.3 ns over the draws; a miss reads >= 6.7 us
        te, tr = _turn_offs(x, b, d)[-1], _turn_offs(r, b, d)[-1]
        assert abs(tr - te) <= 1e-7, (d, tr, te)
    ea, ra = x.avg("v(p)-v(n)", 3e-4, 6e-4), r.avg("v(p)-v(n)", 3e-4, 6e-4)
    assert abs(ra - ea) <= 5e-3, (ra, ea)   # <= 1.24e-3 V over the draws; a miss 0.020, the chatter 0.358


def _fly_snubberless():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw1", "sg1", "sp1", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_switch("Q1", "sw1", "gnd", 1e3, 1e-9)
    b.add_diode("D1", "sp1", "vo1", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C1", "vo1", "sg1", 47e-6)
    b.add_resistor("RL1", "vo1", "sg1", 10.0)
    b.add_resistor("Rt1", "sg1", "gnd", 1e6)
    b.add_capacitor("Cx", "sp1", "sg1", 10e-12)
    n, k = b.graph.num_switches, b.switch_index_of("Q1")

    class Fn:   # Q1 on for phase [0, 0.1), its edges announced
        def __call__(self, t):
            m = p.SwitchStateMask(n)
            m.set(k, bool(((t / T) % 1.0 + 1e-12) % 1.0 < 0.1))
            return m

        def next_edge_after(self, t):
            j = int(t // T) - 1
            while True:
                for e in (j * T, (j + 0.1) * T):
                    if e > t * (1 + 1e-15) + 1e-18:
                        return e
                j += 1
    return b, Fn()


def test_held_diode_loss_average_skips_the_pre_dump_right_limit():
    # The right limit stored at each held D1 turn-on is the state BEFORE the 10 pF dump (700 A
    # through 1 mOhm); res.avg's line from it over the next 0.7 ps step booked 1.6e-10 J per
    # turn-on (the dump itself holds 2.45e-12 J, which dsed keeps in its capacitor_loop record,
    # not in p()). An ideal switch with no snubber, 10 % duty: p(D1) read +6.3 % against dsed's
    # 3.92697e-4 W (+5.4e-3 at 45 % duty); it now reads the stored samples' trapezoid, +9.4e-4.
    b, fn = _fly_snubberless()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=2e-4, switch_fn=fn, engine="trbdf2")
        assert abs(r.avg("p(D1)", 1e-4, 2e-4) / 3.92697e-4 - 1) < 3e-3   # was +6.3e-2


def test_in_loop_recorder_skips_the_pre_dump_right_limit_too():
    # The in-loop Recorder integrates the line between steps from that same pre-dump limit:
    # p(D1) read +5.0 % above res.avg here (+6.2 % without the snubber); on store_every=50 it took the stored rows, whose
    # line from a sample inside the dump over a merged interval read 8.4x. It now adds the
    # stored rows' local difference at the dump step to its line: both read res.avg of the
    # run that stores every row (measured 1e-14 apart; a miss is >= 6e-2)
    # (with an RC snubber on the switch node and a 10 ns step cap: the snubberless node is
    # ill-posed for trbdf2 and aborts on some ulp draws)
    W = (1e-4, 2e-4)

    def fly():
        b, fn = _fly_snubberless()
        b.add_resistor("Rsn", "sw1", "sn1", 100.0)
        b.add_capacitor("Csn", "sn1", "gnd", 100e-12)
        return b, fn

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, fn = fly()
        ref = p.simulate(b, t_end=2e-4, switch_fn=fn, engine="trbdf2", dt=1e-8).avg("p(D1)", *W)
        for se in (1, 50):
            b, fn = fly()
            rec = [p.Recorder("w", ["p(D1)", "i(D1)"], keep="none", windows=[W])]
            r = p.simulate(b, t_end=2e-4, switch_fn=fn, engine="trbdf2", dt=1e-8, store_every=se,
                           recorders=rec)
            got = float(r.recorded["w"].windows["p(D1)"]["avg"][0])
            assert abs(got / ref - 1) < 1e-3, (se, got, ref)
