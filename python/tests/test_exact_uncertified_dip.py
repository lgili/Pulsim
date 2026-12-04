"""The exact engine's event locator in a mode with no tier-1 eigenbasis (a Pade-tier
mode: no F-X-5 no-crossing certificate). Before 2026-12-04 it read only the ends of
each scan interval there, so a diode signal that dipped through its threshold and
back inside one interval (positive at both ends) was stepped over: the ideal diode
stayed ON through a negative current and no event was recorded. Until a later pass
the same day the check's slope held the state's share only, so a dip driven by a
source was still stepped over.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).parent))
from test_release_findings_c import _psfb  # noqa: E402


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


def _tank(pade):
    """An ideal diode carrying 1 A minus a 1 uH / 1 uF tank current of 1.001 A
    amplitude: its current dips to -1 mA for 127 ns (2 % of the 6.28 us period)
    around t = pi/2 * 1 us. `pade`: a critically damped series RLC beside it,
    decoupled from the diode, makes the whole mode near-defective (kappa > 1e5),
    so every mode of the run is Pade-tier."""
    b = p.CircuitBuilder()
    b.add_current_source("I1", "a", "gnd", 1.0)
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("CD", "a", "gnd", 10e-9, 0.0)
    b.add_inductor("L2", "a", "b", 1e-6, 0.0)
    b.add_capacitor("C2", "b", "gnd", 1e-6, -1.001)
    if pade:
        b.add_voltage_source("V3", "v3", "gnd", 1.0)
        b.add_resistor("R3", "v3", "m3", 2.0)   # R = 2 sqrt(L / C): a double pole
        b.add_inductor("L3", "m3", "n3", 1e-6)
        b.add_capacitor("C3", "n3", "gnd", 1e-6)
    return b


@pytest.mark.parametrize("mode", [None, "lcp"])
def test_a_dip_inside_one_scan_interval_is_located_in_a_pade_mode(mode):
    kw = {} if mode is None else {"mode_selection": mode}
    runs = {pade: _quiet(lambda pade=pade: p.simulate(_tank(pade), 3e-6, engine="exact", **kw))
            for pade in (False, True)}
    # the precondition: the twin with the RLC runs every mode on the Pade tier,
    # the one without has the tier-1 certificate
    assert {m["tier"] for m in runs[True].exact["masks"]} == {2}
    assert {m["tier"] for m in runs[False].exact["masks"]} == {1}
    ref = np.asarray(runs[False].event_times)
    got = np.asarray(runs[True].event_times)
    # turn-off at 1.526 us, turn-on at 1.653 us; the stepped-over run had no event
    # and read i(D) = +0.0898 A at its samples
    assert len(ref) == 2 and len(got) == 2
    # two engine resolutions would be ~1e-15 s; a miss is the whole 127 ns dip
    assert np.max(np.abs(got - ref)) <= 1e-9
    assert np.asarray(runs[True].i("D")).min() > -1e-9


def _sine_driven(pade):
    """The same dip driven by a source instead of the state: an ideal diode carrying
    1 A + 1.001 A sin(2 pi 100 kHz t), below zero for 0.142 us of each 10 us period
    (first at 7.4289 us, the zero of 1 + 1.001 sin). The diode current's slope is
    the source's, so a slope from the state alone never points at the dip."""
    b = p.CircuitBuilder()
    b.add_sine_current_source("I1", "a", "gnd", 1.0, 1.001, 1e5)
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("CD", "a", "gnd", 10e-9, 0.0)
    if pade:
        b.add_voltage_source("V3", "v3", "gnd", 1.0)
        b.add_resistor("R3", "v3", "m3", 2.0)
        b.add_inductor("L3", "m3", "n3", 1e-6)
        b.add_capacitor("C3", "n3", "gnd", 1e-6)
    return b


def test_a_source_driven_dip_is_located_in_a_pade_mode():
    # 50 us: the tier-1 twin is refused on longer runs (an OFF diode read forward-
    # biased by 2e-13 V, 88 us into a 400 us run), a separate defect
    runs = {pade: _quiet(lambda pade=pade: p.simulate(_sine_driven(pade), 50e-6, engine="exact"))
            for pade in (False, True)}
    assert {m["tier"] for m in runs[True].exact["masks"]} == {2}
    assert {m["tier"] for m in runs[False].exact["masks"]} == {1}
    ref = np.asarray(runs[False].event_times)
    got = np.asarray(runs[True].event_times)
    # five periods, a turn-off and a turn-on each; the state-only slope found none
    assert len(ref) == 10 and len(got) == 10
    assert ref[0] == pytest.approx((np.pi + np.arcsin(1 / 1.001)) / (2 * np.pi * 1e5), rel=1e-6)
    assert np.max(np.abs(got - ref)) <= 1e-9
    assert np.asarray(runs[True].i("D")).min() > -1e-9


def test_psfb_branch_form_with_capacitances_runs_at_one_milliohm(tmp_path):
    """The phase-shifted full bridge, branch form R_on = 1e-3 (the conductance
    form's g_on = 1e3) with 300 pF across each switch and 100 pF across each
    rectifier diode: a rectifier dip under a Pade-tier mode was stepped over and
    the law check refused the run at 1.0024 ms. Truth: the conductance twin
    (24.0715542 V; 24.0715542 V with dt = 2 ns too)."""
    lc, fn = _psfb(tmp_path, "      form: branch\n      R_on: 1.0e-3\n      g_off: 1.0e-9\n", coss=True)
    r = _quiet(lambda: p.simulate(lc, t_end=2e-3, engine="exact", switch_fn=fn, mode_selection="auto"))
    t = np.asarray(r.times)
    assert t[-1] == pytest.approx(2e-3, rel=1e-12)
    assert p.time_average(t, np.asarray(r.v("vout")), t_from=1.8e-3) == pytest.approx(24.07155, rel=1e-5)
