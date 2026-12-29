"""dsed: the scan's dip-exit probe runs only at starts that are significantly past a threshold.

The probe (a start past a diode predicate's threshold, read on rungs L*2^-j for where g comes
back to its admissible side) is for a graze re-start and for a mode decided by look-ahead. Its
guard re-read the predicate's significance bound at every step start on the event side, which
with sine sources rebuilds the source vector: a light-load diode bridge ran 43 % slower with
the same 60052 steps and 6 events, and the probe itself never ran. The counters in
``res.exact`` (``n_start_probes`` / ``n_start_probe_hits``) show where it runs.
"""
import warnings

import pulsim as p


def _bridge_light():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "c", 0.0, 10.0, 50.0)
    b.add_resistor("Rg", "c", "gnd", 1e6)
    b.add_diode("D1", "a", "p", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D2", "c", "p", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D3", "n", "a", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D4", "n", "c", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C", "p", "n", 1e-6)
    b.add_resistor("RL", "p", "n", 1e5)
    return b


def test_a_plain_diode_bridge_runs_the_start_probe_at_most_once_per_event():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge_light(), t_end=60e-3, engine="dsed")
    ex = r.exact
    n_ev = len(r.event_times)
    assert n_ev >= 2, n_ev
    # a start past the threshold without a fire is the look-ahead's case, at most once
    # per event (the step after it); 4 more for the run's start. A probe at every step
    # start would count ~60000 here
    assert ex["n_start_probes"] <= n_ev + 4, (ex["n_start_probes"], n_ev)
    assert ex["n_start_probe_hits"] <= ex["n_start_probes"]
