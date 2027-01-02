"""trbdf2: an LLC half bridge's gate edges, where two rules ground a run to max_steps.

Half-bridge LLC (400 V, 120 kHz, Cr 24 nF, Lr 60 uH, a 64:1 transformer at k = 0.999, a diode bridge
into 100 uF || 5 Ohm floating on 1 MOhm, 200 pF on the switch node). Plain trbdf2, default rtol.

1. 476ced86 re-read every "noisy" capacitor's slot at the gate edge that commits its probe from a
   longer probe; the switch node's 200 pF charges through the 1 mOhm switch (tau 0.2 ps) and that
   probe caught it mid-transient: its slot read 174 kA, and the run aborted at the next edge (all
   four ulp draws 0..3, max_steps at 8-17 us). Such a capacitor (moved by more than 1e-3 of its
   voltage over the probe) now keeps the committed probe's own slot.
2. Older (OLD aborted 7 of 21 draws): a floor step (5e-15 s) that the landing stretched to a gate
   edge within h_min/2 past it was rejected (err 142), and its retake was stretched to the same
   step forever. That step is now the floor (a confessed forced accept).

h_max 500 ns is the one t_end = 500 us gives; 30 us shows both (the abort took ~38 s at 8.3 us).
"""

import warnings

import pulsim as p


def _llc():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 400.0)
    b.add_switch("SH", "vin", "m", 1e3, 1e-9)
    b.add_switch("SL", "m", "gnd", 1e3, 1e-9)
    b.add_diode("DH", "m", "vin", 1e3, 1e-9)
    b.add_diode("DL", "gnd", "m", 1e3, 1e-9)
    b.add_capacitor("Cr", "m", "r1", 24e-9)
    b.add_inductor("Lr", "r1", "r2", 60e-6)
    b.add_transformer("T", "r2", "gnd", "s1", "s2", L_p=300e-6, L_s=300e-6 / 64, k=0.999)
    for nm, a_, k in (("D1", "s1", "o"), ("D2", "s2", "o"), ("D3", "on", "s1"), ("D4", "on", "s2")):
        b.add_diode(nm, a_, k, 1e3, 1e-9, V_f=0.7)
    b.add_capacitor("C", "o", "on", 100e-6)
    b.add_resistor("R", "o", "on", 5.0)
    b.add_resistor("Rt", "on", "gnd", 1e6)
    b.add_capacitor("Cm", "m", "gnd", 200e-12)
    b.add_capacitor("Cr2", "r2", "gnd", 50e-12)
    b.add_capacitor("Cs1", "s1", "on", 1e-9)
    b.add_capacitor("Cs2", "s2", "on", 1e-9)
    n, kh, kl = b.graph.num_switches, b.switch_index_of("SH"), b.switch_index_of("SL")
    fh = p.make_pwm_switch_fn(120e3, 0.48, kh, n, 0.0)
    fl = p.make_pwm_switch_fn(120e3, 0.48, kl, n, 0.5)

    class Fn:
        def __call__(self, t):
            m = p.SwitchStateMask(n)
            m.set(kh, fh(t).get(kh))
            m.set(kl, fl(t).get(kl))
            return m

        def next_edge_after(self, t):
            return min(fh.next_edge_after(t), fl.next_edge_after(t))

    return b, Fn()


def test_llc_gate_edges_do_not_grind():
    b, fn = _llc()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=30e-6, dt=5e-7, switch_fn=fn, engine="trbdf2")
    # the build before 476ced86 read 1.15921-1.15980 V over ulp draws 0..3 (no dsed: its event
    # settle refuses this circuit); a lost edge or a 174 kA slot moves it by volts
    assert abs(r.avg("v(o)-v(on)", 0.0, 30e-6) - 1.1595) <= 5e-3
    # ~43k steps on every build that finishes (a grind is 1e7)
    assert r.stats.n_accept + r.stats.n_reject < 100_000
