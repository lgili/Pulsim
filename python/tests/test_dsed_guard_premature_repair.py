"""dsed: the mode guard does not turn a diode ON before its own crossing.

Half-bridge LLC with body diodes and 1 nF across each rectifier diode (the standing
battery's `llc`). At 145.8256 us D2 reaches V_f; D3, held by its snubber, is still 0.27 mV
short of V_f and crosses 1.06 ps later. The guard judges an OFF diode 100 resolutions
ahead, saw D3 forward-biased there and let the complementarity selection turn both ON at
D2's instant: D3 entered carrying -0.268 A and the end-of-run diode-law check refused the
run. A repair that only adds diodes clearly inside their OFF law (none of their predicates
has crossed) is now left to the locator: D3 turns on at its own crossing.
"""
import warnings

import numpy as np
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
    for nm, a, k in (("D1", "s1", "o"), ("D2", "s2", "o"), ("D3", "on", "s1"), ("D4", "on", "s2")):
        b.add_diode(nm, a, k, 1e3, 1e-9, V_f=0.7)
    b.add_capacitor("C", "o", "on", 100e-6)
    b.add_resistor("R", "o", "on", 5.0)
    b.add_resistor("Rt", "on", "gnd", 1e6)
    b.add_capacitor("Cm", "m", "gnd", 200e-12)
    b.add_capacitor("Cr2", "r2", "gnd", 50e-12)
    b.add_capacitor("Cs1", "s1", "on", 1e-9)
    b.add_capacitor("Cs2", "s2", "on", 1e-9)
    n, f = b.graph.num_switches, 120e3
    ih, il = b.switch_index_of("SH"), b.switch_index_of("SL")
    fh = p.make_pwm_switch_fn(f, 0.48, ih, n, 0.0)
    fl = p.make_pwm_switch_fn(f, 0.48, il, n, 0.5 / f)

    class Fn:
        def __call__(self, t):
            m = p.SwitchStateMask(n)
            m.set(ih, fh(t).get(ih))
            m.set(il, fl(t).get(il))
            return m

        def next_edge_after(self, t):
            return min(fh.next_edge_after(t), fl.next_edge_after(t))
    return b, Fn()


def test_llc_with_snubbed_rectifier_runs_and_d3_turns_on_at_its_own_crossing():
    b, fn = _llc()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1.47e-4, engine="dsed", switch_fn=fn)   # refused before
    guard = r.diagnostics["mode_guard"]
    assert guard["deferred"] >= 1, guard
    t = np.asarray(r.event_times)
    near = t[np.abs(t - 1.458256069e-4) < 1e-10]
    # D2's turn-on, then D3's 1.06 ps later (two events where the repair made one)
    assert len(near) == 2 and 0.5e-12 < near[1] - near[0] < 2e-12, near
    # no rectifier diode is ON in reverse at its turn-on (g_on 1e3: -0.268 A was -0.27 mV)
    for d in ("D1", "D2", "D3", "D4"):
        assert float(np.min(r.i(d))) > -1e-3, d
    # trbdf2 at rtol 1e-8: 31.7834923 V; pwl at dt = 1.25e-10: 31.78372 V
    assert abs(r.avg("v(o)-v(on)", 1.2e-4, 1.47e-4) - 31.7834923) < 3e-4
