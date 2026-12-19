"""trbdf2: a diode's turn-off band follows the load it carries now, not the run's heaviest.

A half-wave rectifier into 1 MOhm with a 10 Ohm load switched off mid-run. The band of an ON
diode (events::held_tolerance) is capped at 1e-3 of its peak forward signal; that peak was the
run's maximum, so after the 10 Ohm phase the cap sat at the ampere scale and the diode never
turned off again: the 2-4 ms average read 0 V against 0.159 V (both integrators, g_off 1e-6 and
1e-4), and a run resumed from a snapshot (which held no peak) read the right value. The peak now
restarts at every committed mode change, so it is the peak of what the diode carries in the
present topology. The oracle is the closed form of the light phase.
"""

import warnings

import numpy as np
import pytest

import pulsim as p

G_ON = 1e3
G_SW_OFF = 1e-12   # the opened switch's leakage, in series with the 10 Ohm load


def _closed_form(g_off):
    g_load = 1e-6 + 1.0 / (1.0 / G_SW_OFF + 10.0)   # 1 MOhm || (open switch + 10 Ohm)
    return (G_ON / (G_ON + g_load) - g_off / (g_off + g_load)) / np.pi


def _circuit(g_off, t_drop):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 1.0, 1e3)
    b.add_diode("D1", "a", "o", G_ON, g_off)
    b.add_resistor("R", "o", "gnd", 1e6)
    b.add_switch("S", "o", "h", 1e3, G_SW_OFF)
    b.add_resistor("Rh", "h", "gnd", 10.0)
    n, k = b.graph.num_switches, b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, bool(t < t_drop))
        return m

    return b, fn


def _run(g_off, t_drop, integrator, t_end, **kw):
    b, fn = _circuit(g_off, t_drop)
    if integrator == "esdirk43":
        kw["integrator"] = "esdirk43"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, engine="trbdf2", switch_fn=fn, **kw)


# 1 ms: the drop falls in an OFF interval (the reviewer's circuit); 1.25 ms: inside a conduction
# interval, at the forward peak, so only the mode-change restart lowers the peak
@pytest.mark.parametrize("t_drop", [1e-3, 1.25e-3])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
@pytest.mark.parametrize("g_off", [1e-6, 1e-4])
def test_light_phase_after_heavy_matches_closed_form(g_off, integrator, t_drop):
    res = _run(g_off, t_drop, integrator, 4e-3)
    cf = _closed_form(g_off)
    assert res.avg("v(o)", 2e-3, 4e-3) == pytest.approx(cf, rel=1e-3)
    # the diode turns off at every current zero after the drop: 1.5, 2.5, 3.5 ms
    offs = [e.t_estimated for e in res.commutation_events
            if not e.new_state and e.t_estimated > t_drop]
    assert offs[:3] == pytest.approx([1.5e-3, 2.5e-3, 3.5e-3], abs=1e-6)


# snapshot before the drop (diode ON at the heavy peak), inside the first light conduction
# interval, and in a later OFF interval, and exactly at the drop (the mode change); the resumed
# run must match the continuous one
@pytest.mark.parametrize("t_snap", [0.25e-3, 1e-3, 1.3e-3, 1.7e-3])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_resume_matches_continuous_and_closed_form(integrator, t_snap):
    g_off = 1e-6
    cf = _closed_form(g_off)
    full = _run(g_off, 1e-3, integrator, 4e-3)
    first = _run(g_off, 1e-3, integrator, t_snap)
    sec = _run(g_off, 1e-3, integrator, 4e-3, resume_from=first.final_snapshot)
    a_full = full.avg("v(o)", 2e-3, 4e-3)
    a_sec = sec.avg("v(o)", 2e-3, 4e-3)
    assert a_full == pytest.approx(cf, rel=1e-3)
    assert a_sec == pytest.approx(cf, rel=1e-3)
    assert a_sec == pytest.approx(a_full, rel=1e-3)
