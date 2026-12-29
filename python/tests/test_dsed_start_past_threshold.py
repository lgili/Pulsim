"""dsed: a predicate that starts significantly past its threshold still sees its next crossing.

Forward converter, k = 0.99999, 22 Ohm / 220 pF snubber on the rectifier. The start decision
turns D1 ON while it carries -2.1 nA (the OFF diodes' leakage: -2.1e-12 V against its bound
1.1e-13 V), because its current rises at once. The first step runs to the gate edge at 4 us in
1024 scan intervals of 3.9 ns, and the first one holds D1's whole 1.28 ns ring half-wave: both
ends were read past / on the admissible side, the start's "way back" is no event, so the
turn-off at 1.283 ns was lost, D1 stayed ON down to -0.10 A, and the law check refused the run
("D1 ... is ON while carrying -2.23e-02 A at t = 1.297e-09 s"). The dip-exit probe a graze
re-start already had now also covers such a start: the scan starts where g leaves the event
side, and the turn-off is found where the dt = 1e-9 run finds it.
"""
import warnings

import numpy as np
import pulsim as p


def _forward():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_transformer("T", "vin", "sw", "sp", "sg", L_p=500e-6, L_s=125e-6, k=0.99999)
    b.add_switch("Q", "sw", "gnd", 1e2, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", 47e-12)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "vin", 22e-9)
    b.add_resistor("Rc", "cl", "vin", 10e3)
    b.add_diode("D1", "sp", "x", 1e3, 1e-9, V_th=0.5)
    b.add_diode("D3", "sg", "x", 1e3, 1e-9, V_th=0.5)
    b.add_capacitor("Cj", "x", "sg", 30e-12)
    b.add_resistor("Rsn", "x", "sn", 22.0)
    b.add_capacitor("Csn", "sn", "sg", 220e-12)
    b.add_inductor("Lo", "x", "vo", 20e-6)
    b.add_capacitor("Co", "vo", "sg", 47e-6)
    b.add_resistor("RL", "vo", "sg", 20.0)
    b.add_resistor("Rt", "sg", "gnd", 1e6)
    n, i, T = b.graph.num_switches, b.switch_index_of("Q"), 1e-5

    class Gate:   # Q on over [0, 0.4 T), edges announced exactly
        def __call__(self, t):
            m = p.SwitchStateMask(n)
            m.set(i, bool(((t / T) % 1.0 + 1e-12) % 1.0 < 0.4))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T) - 1
            while True:
                for e in (k * T, (k + 0.4) * T):
                    if e > t * (1 + 1e-15) + 1e-18:
                        return float(e)
                k += 1
    return b, Gate()


def _run(t_end=2e-5, **kw):
    b, g = _forward()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, engine="dsed", switch_fn=g, **kw)


def _first(res):
    return float(np.asarray(res.event_times)[0])


def test_the_first_ring_half_wave_after_a_start_past_the_threshold_is_found():
    r = _run()          # refused before (law check, D1 ON at -22 mA, 1.297 ns)
    o = _run(dt=1e-9)   # the oracle: its 1 ns first step brackets the turn-off
    # dt=1e-9: 1.282865528771665e-09 s (a turn-off, type 2); a lost one would put the first
    # event at the 4 us gate edge. Two located roots of the same instant agree far inside
    # 1e-12 s (the locator's t_tol is 4e-18 s here)
    assert abs(_first(r) - 1.282865528771665e-09) <= 1e-12, _first(r)
    assert int(list(r.event_types)[0]) == 2
    assert abs(_first(r) - _first(o)) <= 1e-12
    # the cure is the start probe's: it ran and read D1 back on its admissible side
    assert r.exact["n_start_probe_hits"] >= 1, r.exact["n_start_probe_hits"]
    # readings: the dt run's, rel 1e-6 (0.1 ms runs differ by 3e-7 on avg v(vo))
    for e in ("v(vo)-v(sg)", "i(Lo)"):
        a, b = r.avg(e, 1e-5, 2e-5), o.avg(e, 1e-5, 2e-5)
        assert abs(a - b) <= 1e-6 * abs(b), (e, a, b)


def test_the_events_after_the_gate_edge_do_not_depend_on_the_run_length():
    """At Dc's turn-on (4.0010219 us) D3 is still 0.155 V under its threshold and crosses
    4.7 ps later. Runs shorter than 9 us (and those with dt = 1e-9) had the mode guard turn
    D3 ON with Dc: five events before 4.9 us instead of six, and 3.6e-13 J booked to D3 for
    closing onto its 30 pF. The repair is now left to D3's own crossing."""
    ref = np.asarray(_run().event_times)
    ref = ref[ref < 4.9e-6]
    # D3's own turn-on (4.0010266 us in the dt = 1e-9 run); bounds: two resolutions (0.82 ps)
    assert len(ref) == 6 and np.min(np.abs(ref - 4.0010266e-6)) < 2e-12, ref
    for t_end in (5e-6, 8e-6):
        for kw in ({}, {"dt": 1e-9}):
            r = _run(t_end, **kw)
            e = np.asarray(r.event_times)
            e = e[e < 4.9e-6]
            assert len(e) == 6 and np.max(np.abs(e - ref)) <= 2e-12, (t_end, kw, e)
