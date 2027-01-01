"""trbdf2: a full-bridge LLC whose diode bridge floats on 1 MOhm (battery case llc_fb).

Two defects of the 3.2 line, both on this circuit, both gone here:

1. aae888608 refined every probe-sized stage solve up to 4 times, keeping a step whenever the
   componentwise backward error fell. The floating secondary's common mode is held only by Rt
   (1e-6 S) against 2L/h ~ 1e10 at a 6e-15 s stage, so each step amplified that near-null direction
   (400 V -> 1.7e7 V at a backward error of 4.5e-16, then 1e14 V rows) and the diode signals lost
   their digits: the output average moved by 0.2 % when rtol moved by 0.1 % (3.1.0: 1e-6 %).
2. 484ffb6a8's twin check held R1/R4's spurious turn-on after R2/R3's zero-current turn-off at
   48.9856 us, but with no right limit the next step started from the held probe's reflection
   (R1/R4 forward by 87 V; dsed: -9.7 V), re-found the turn-on 2.4 ps later and cycled through
   three masks for 0.57 us: 270 549 rows against 3.1.0's 10 007.

The bounds below are far from both failures: rows < 30 000 (fixed: ~10 000, broken: 250 000+),
node voltages < 1e4 V (the 400 V source; broken: 1e14), the rtol spread < 0.005 V (fixed: 1e-4,
broken: 0.08 .. 0.23) and every average within 0.03 V of the exact engine (fixed: <= 0.02).
"""

import warnings

import numpy as np

import pulsim as p

T = 1e-5
T_END = 0.3e-3
WIN = (0.2e-3, 0.3e-3)


def _build():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 400.0)
    for n, a, k in (("S1", "vin", "a"), ("S2", "a", "gnd"), ("S3", "vin", "c"), ("S4", "c", "gnd")):
        b.add_switch(n, a, k, 1e3, 1e-9)
        b.add_diode("D" + n, k, a, 1e3, 1e-9)
        b.add_capacitor("C" + n, a, k, 100e-12)
    b.add_capacitor("Cr", "a", "r1", 50e-9)
    b.add_inductor("Lr", "r1", "r2", 40e-6)
    b.add_transformer("T", "r2", "c", "s1", "s2", L_p=400e-6, L_s=400e-6 / 16, k=0.999)
    for n, a, k in (("R1", "s1", "o"), ("R2", "s2", "o"), ("R3", "on", "s1"), ("R4", "on", "s2")):
        b.add_diode(n, a, k, 1e3, 1e-9, V_f=0.7)
    b.add_capacitor("C", "o", "on", 47e-6)
    b.add_resistor("R", "o", "on", 10.0)
    b.add_resistor("Rt", "on", "gnd", 1e6)
    n = b.graph.num_switches
    ix = b.switch_index_of
    specs = [(ix("S1"), 0, 0.48), (ix("S4"), 0, 0.48), (ix("S2"), 0.5, 0.98), (ix("S3"), 0.5, 0.98)]
    bps = sorted({x for _, a, c in specs for x in (a, c)} | {0.0})

    class Fn:
        def __call__(self, t):
            ph = (t / T) % 1.0 + 1e-9
            ph = ph - 1.0 if ph >= 1.0 else ph
            m = p.SwitchStateMask(n)
            for k, a, c in specs:
                m.set(k, bool(a <= ph < c))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T) - 1
            while True:
                for bp in bps:
                    e = k * T + bp * T
                    if e > t * (1 + 1e-15) + 1e-18:
                        return float(e)
                k += 1

    return b, Fn()


def _run(engine, **kw):
    b, fn = _build()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=T_END, switch_fn=fn, engine=engine, **kw)


def _avg(r):
    return float(r.avg("v(o)-v(on)", *WIN))


def test_llc_floating_secondary_no_chatter_and_no_runaway_refinement():
    ref = _avg(_run("dsed"))
    r = _run("trbdf2")
    X = np.asarray(r.states)
    volts = np.asarray(r.state_units) == "V"
    assert len(r.times) < 30_000, len(r.times)
    assert np.all(np.isfinite(X))
    assert np.max(np.abs(X[:, volts])) < 1e4
    assert abs(_avg(r) - ref) < 0.03, (_avg(r), ref)
    avgs = []
    for rt in (1e-6, 0.999e-6, 1.001e-6, 0.99e-6, 1.01e-6):
        rr = _run("trbdf2", rtol=rt)
        assert np.max(np.abs(np.asarray(rr.states)[:, volts])) < 1e4, rt
        avgs.append(_avg(rr))
    assert max(avgs) - min(avgs) < 0.005, avgs
    assert all(abs(a - ref) < 0.03 for a in avgs), (avgs, ref)
