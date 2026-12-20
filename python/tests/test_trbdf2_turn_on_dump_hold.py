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
