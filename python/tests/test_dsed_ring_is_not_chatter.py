"""dsed: a diode that really conducts once per ring period is not chattering.

The chatter guard refused any diode that fired 32 times inside dt_max / 100 (100 ns without
dt). A DCM boost whose 5 nH / 50 pF parasitic ring (3.14 ns) lifts the diode past its
threshold once per period (dt=1e-9: 1416 turn-ons between 50 and 60 us) was refused at
55.6 us. Chattering is a mode loop: re-fires with no time advance the locator resolves.
The boost now runs, and its readings are the dt=1e-9 run's (which converges: dt=5e-10
agrees to 1.3e-10). (The 500 MHz rectifier: test_convergence_failure_typed.py.)
"""
import warnings

import numpy as np
import pulsim as p


def _boost(snub):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 5e-6)
    b.add_switch("Q", "sw", "gnd", 1e2, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", 50e-12)
    b.add_inductor("Lp", "sw", "sa", 5e-9)
    b.add_diode("D", "sa", "vo", 1e3, 1e-9, V_th=0.5)
    if snub:
        b.add_resistor("Rsn", "sa", "sn", 20.0)
        b.add_capacitor("Csn", "sn", "vo", 100e-12)
    b.add_capacitor("Co", "vo", "gnd", 47e-6)
    b.add_resistor("RL", "vo", "gnd", 100.0)
    return b


def _gate(b, T=1e-5, duty=0.3):
    n, i = b.graph.num_switches, b.switch_index_of("Q")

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
    return Gate()


def _readings(r, a, b):
    return {"avg v(vo)": r.avg("v(vo)", a, b), "avg i(L)": r.avg("i(L)", a, b),
            "rms i(D)": r.rms("i(D)", a, b), "avg p(D)": r.avg("p(D)", a, b)}


def test_a_dcm_boost_ring_runs_and_matches_its_dt_run():
    # refused before: "D is chattering at t = 5.56e-05 s" (snubbed: 5.61e-05 s)
    t_end = 6.5e-5   # past the refusal instant, through a whole ringing idle interval
    for snub in (False, True):
        out = {}
        for kw in ({}, {"dt": 1e-9}):
            b = _boost(snub)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = p.simulate(b, t_end=t_end, switch_fn=_gate(b), engine="dsed", **kw)
            out[bool(kw)] = (_readings(r, 4e-5, t_end), np.asarray(list(r.event_types)).astype(int))
        (ng, ty_ng), (dt, ty_dt) = out[False], out[True]
        # a ring of real turn-ons: thousands, the dt run's count (equal on macOS; bound 2: a
        # grazing blip decided at round-off; a missed ring period is ~1000 here)
        n_ng, n_dt = int((ty_ng == 2).sum()), int((ty_dt == 2).sum())
        assert n_ng > 1000 and abs(n_ng - n_dt) <= 2, (snub, n_ng, n_dt)
        for k in ng:
            tol = 1e-4 if k == "avg p(D)" else 1e-6
            assert abs(ng[k] - dt[k]) <= tol * abs(dt[k]), (snub, k, ng[k], dt[k])
