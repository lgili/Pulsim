"""add-complementarity-mode-selection D10 / DECISIONS F14: gauge islands of the ideal form.

A single-phase bridge with branch-form diodes of g_off = 0 leaves its DC rail {p, n} with no path
to ground while every diode is OFF. On the exact engine the rail's common mode is reported at the
centre of the interval its four OFF diodes allow; with V_on = 0 and the source between a and
ground that centre is v(p) + v(n) = v(a), i.e. v(p) = (v(a) + v_C) / 2 (hand case, DESIGN.md).
"""

import warnings

import numpy as np
import pytest

import pulsim as p

VS, F, C, R, R_ON = 100.0, 50.0, 1e-3, 100.0, 0.01
EPS = np.finfo(float).eps


def _bridge(r_on=R_ON):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, VS, F)
    for n, a, k in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, k, g_off=0.0, form="branch", R_on=r_on)
    b.add_capacitor("C", "p", "n", C)
    b.add_resistor("R", "p", "n", R)
    return b


@pytest.fixture(scope="module")
def run():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(), t_end=0.05, engine="dsed")
    t = np.asarray(r.times if hasattr(r, "times") else r.time)
    s = np.asarray(r.switch_states).reshape(len(t), -1)
    v = {k: np.asarray(r.v(k)) for k in "apn"}
    return r, t, s, v, s.sum(axis=1) == 0


def test_island_potential_is_the_centre_of_the_allowed_interval(run):
    _, _, _, v, off = run
    assert off.sum() > 100   # the run has OFF intervals
    vc = v["p"] - v["n"]
    centre = 0.5 * (v["a"] + vc)
    # the centre is (L + U)/2 of O(Vs) terms, a handful of roundings each
    bound = 64 * EPS * (np.abs(v["a"]) + np.abs(vc))
    assert np.all(np.abs(v["p"] - centre)[off] <= bound[off])


def test_no_boundary_diode_violates_its_off_condition(run):
    _, _, _, v, off = run
    va, vp, vn = v["a"], v["p"], v["n"]
    vd = np.stack([va - vp, -vp, vn - va, vn])[:, off]   # D1, D3, D2, D4 (V_on = 0)
    # the judge's OFF-side tolerance (DECISIONS F11): 1e-9 of the voltage scale
    assert vd.max() <= 1e-9 * VS
    # the OFF interval is valid (width = v_C - |v_a| >= 0) and ends where it closes
    assert ((vp - vn) - np.abs(va))[off].min() >= -1e-9 * VS


def test_island_charge_is_conserved_across_mode_changes(run):
    _, t, _, v, off = run
    vc = v["p"] - v["n"]
    starts = np.where(off[1:] & ~off[:-1])[0] + 1
    ends = np.where(off[:-1] & ~off[1:])[0]
    assert len(starts) >= 2
    for i0 in starts:
        later = ends[ends >= i0]
        i1 = later[0] if len(later) else len(t) - 1
        # inside the island mode only R discharges C: exact RC decay (no charge leaves the island)
        k = np.arange(i0, i1 + 1)
        decay = vc[i0] * np.exp(-(t[k] - t[i0]) / (R * C))
        assert np.all(np.abs(vc[k] - decay) <= 1e-9 * np.abs(vc[i0]))
        # entering it the capacitor voltage is continuous: |dv_C/dt| <= v_C/(RC) on both sides
        # of a turn-off (the diode current is 0 there)
        assert abs(vc[i0] - vc[i0 - 1]) <= 2 * (t[i0] - t[i0 - 1]) * vc[i0 - 1] / (R * C)


def test_gauge_nodes_lists_the_island(run):
    r = run[0]
    assert r.diagnostics["gauge_nodes"] == {"0b0000 N=4": ["p", "n"]}


def test_lcp_on_a_gauge_mode_is_refused_by_name():
    with pytest.raises(p.UnsupportedError, match="gauge island"):
        p.simulate(_bridge(), t_end=0.02, engine="dsed", mode_selection="lcp")


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_other_engines_keep_the_refusal(engine):
    kw = {"dt": 1e-5} if engine == "pwl" else {}
    with pytest.raises(p.UnsupportedError, match="no path to ground"):
        p.simulate(_bridge(), t_end=0.02, engine=engine, **kw)


def test_island_bounded_only_by_switches_is_still_refused():
    # V - S1 - c, C c-d, d - S2 - gnd, both open: no diode bounds the common mode, no centre
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 10.0)
    b.add_resistor("Rs", "s", "x", 1.0)
    b.add_switch("S1", "x", "c", g_off=0.0, form="branch", R_on=0.0)
    b.add_capacitor("Cf", "c", "d", 1e-6)
    b.add_switch("S2", "d", "gnd", g_off=0.0, form="branch", R_on=0.0)

    def gate(t):
        m = p.SwitchStateMask(2)
        m.set(0, t < 5e-4)
        m.set(1, t < 5e-4)
        return m

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.UnsupportedError, match="no path to ground"):
            p.simulate(b, t_end=1e-3, engine="dsed", switch_fn=gate)


def test_a_run_that_starts_in_the_gauge_mode_runs():
    # a switch_fn starts every diode bit OFF: the first mode is the gauge mode (review F14)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(), t_end=0.02, engine="dsed", switch_fn=lambda t: p.SwitchStateMask(4))
    v = {k: np.asarray(r.v(k)) for k in "apn"}
    s = np.asarray(r.switch_states).reshape(len(v["a"]), -1)
    off = s.sum(axis=1) == 0
    vc = v["p"] - v["n"]
    assert off.any() and (~off).any()
    assert np.all(np.abs(v["p"] - 0.5 * (v["a"] + vc))[off]
                  <= 64 * EPS * (np.abs(v["a"]) + np.abs(vc))[off])
