"""Declared nominals, round N8 (add-variable-nominal-and-units; review of round N7):

* M1: a nominal declared far too large is capped on the variable-step engines too (the
  tolerance floor atol x nominal), and the run says so;
* L1: every nominal warning is a ``pulsim.NominalWarning``; the raw entry names the unknowns;
  the path-aware sweeps carry the nominals instead of dropping them;
* derived nominals: a node with no declaration follows the largest one declared in its
  galvanic network (task 5.2's leftover: example 22 with only its DC bus declared);
* 4.1 / 4.3: the singular-pivot test reads the scaled matrix, so a microampere circuit
  factors like its ampere copy on all four engines.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

VARIABLE = {"trbdf2": {}, "esdirk43": {"integrator": "esdirk43"}}


def _run(b, t_end, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end, **kw)
    return r, caught


def _half_avg(r, t_end):
    t = np.asarray(r.times)
    x = np.asarray(r.states)
    m = t >= 0.5 * t_end
    return np.trapezoid(x[m], t[m], axis=0) / (t[m][-1] - t[m][0])


# --- M1 ------------------------------------------------------------------------------------


def _halfwave(factor):
    """The review's rectifier: 100 V / 50 Hz, diode + freewheel diode, 1 mH, 100 uF, 10 Ohm."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 100.0, 50.0)
    b.add_diode("D", "a", "k", 1e3, 1e-9, 0.7)
    b.add_inductor("L", "k", "o", 1e-3)
    b.add_diode("Df", "gnd", "k", 1e3, 1e-9, 0.7)
    b.add_capacitor("C", "o", "gnd", 100e-6)
    b.add_resistor("R", "o", "gnd", 10.0)
    if factor is not None:
        for n, v in {"a": 100.0, "k": 100.0, "o": 100.0, "i(L)": 10.0}.items():
            b.set_nominal(n, v * factor)
    return b


@pytest.mark.parametrize("engine", VARIABLE)
def test_a_nominal_1000x_too_large_is_capped_on_the_variable_step_engines(engine):
    """Measured before the cap (review of N7): the half-cycle averages moved 2.4e-4 (trbdf2)
    and 6.8e-4 (esdirk43) per unit with nominals 1000x too large, silently. Capped, the
    floor is at most 10x the honest one: trbdf2 reads the honestly declared run within
    HW_TRBDF2; esdirk43, whose result follows `atol` in proportion on this circuit (the
    undeclared run at atol = 1e-5 moves 2.8e-5; its own error at the default tolerances is
    3.4e-4 against rtol = 1e-7), within HW_ESDIRK."""
    kw = dict(engine="trbdf2", **VARIABLE[engine])
    ref, w_ref = _run(_halfwave(1.0), 40e-3, **kw)
    big, w_big = _run(_halfwave(1e3), 40e-3, **kw)
    a, b = _half_avg(ref, 40e-3), _half_avg(big, 40e-3)
    assert np.max(np.abs(b - a)) / np.max(np.abs(a)) <= {"trbdf2": 1e-5, "esdirk43": 1e-4}[engine]
    said = [x for x in w_big if issubclass(x.category, p.NominalWarning)]
    assert len(said) == 1 and "declared for" in str(said[0].message), [str(x.message) for x in w_big]
    assert "capped" in str(said[0].message)
    assert not [x for x in w_ref if issubclass(x.category, p.NominalWarning)]
    assert big.newton.nominal_cap_note == str(said[0].message)


def _bridge_leak(nominal):
    """The review's island: a diode bridge on 47 uF || 1 kOhm held by 1 GOhm and 3 GOhm."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "c", 0.0, 100.0, 50.0)
    for n, x, y in (("D1", "a", "p"), ("D2", "c", "p"), ("D3", "n", "a"), ("D4", "n", "c")):
        b.add_diode(n, x, y, 1e3, 1e-9, 0.7)
    b.add_capacitor("C", "p", "n", 47e-6, 0.0)
    b.add_resistor("RL", "p", "n", 1e3)
    b.add_resistor("Rl1", "p", "gnd", 1e9)
    b.add_resistor("Rl2", "n", "gnd", 3e9)
    b.add_sine_voltage_source("Vg", "g1", "gnd", 0.0, 20.0, 1e3)   # a grounded Newton part
    b.add_shockley_diode("Dg", "g1", "g2", 1e-12, 1.0, 0.025852, 1e-12)
    b.add_capacitor("Cg", "g2", "gnd", 1e-6)
    b.add_resistor("Rg", "g2", "gnd", 100.0)
    if nominal is not None:
        for n in ("a", "c", "p", "n", "g1", "g2"):
            b.set_nominal(n, nominal)
    return b


# Decided at round-off: with every R and C perturbed by a few ulp (tools/fuzzplug.py, seeds
# 0..60) the island is held on 58 draws and passes 2e3 V on 3 (seeds 30, 36, 56: 2.9 kV,
# 3.2 MV, 0.94 MV; N8's build: 1 draw, seed 57, 5.9e7 V). Not at the zero start: each is ONE
# sample, on a sliver step (1e-13 .. 1e-11 s) committed right after a landing mid-run (35.2,
# 15.2, 15.2 ms; seed 57 on N8 at 13.26 ms), where the whole island (a, c, p, n) moves
# together and the next sample is back. The honestly declared run does it too (seed 56,
# 100 V declared: 1.83 kV at 23.26 ms, on N8's build as well): not the cap's doing. Not
# cured: docs/known-limitations.md.
@pytest.mark.xfail(strict=False, reason="held on 58 of 61 ulp draws; one sliver-step sample moves the island")
def test_a_100_kv_nominal_on_a_100_v_island_is_capped_on_esdirk43():
    """The review's second case (esdirk43, first step 1e-5 s): with 1e5 V declared on a 100 V
    island the tolerance floor was 1 mV and the island's nodes reached 557 kV. Capped, they
    stay at the honestly declared run's order, and the bridge's output reads that run's.
    The island's own level is not graded here: no variable-step engine holds it (its leak
    balance is 0.1 .. 3 of 100 V / 1 GOhm off, declared or not; `pwl` reads 3.5e-4)."""
    kw = dict(engine="trbdf2", integrator="esdirk43", dt=1e-5)

    def read(nominal):
        r, w = _run(_bridge_leak(nominal), 40e-3, **kw)
        t = np.asarray(r.times)
        m = t >= 20e-3
        vd = r.v("p") - r.v("n")
        return (np.trapezoid(vd[m], t[m]) / 20e-3, max(np.max(np.abs(r.v(n))) for n in "acpn"),
                [x for x in w if issubclass(x.category, p.NominalWarning)])

    vd, peak, w = read(100.0)
    vd_big, peak_big, w_big = read(1e5)
    assert not w and len(w_big) == 1 and "declared for" in str(w_big[0].message)
    assert peak_big <= 2e3                  # was 5.57e5 V; the honest run: about 1e2
    assert vd_big == pytest.approx(vd, rel=5e-4)


def _pwm_rc():
    """The review's recipe (round N9): a 5 V PWM source into 1 kOhm and 1 uF."""
    b = p.CircuitBuilder()
    b.add_pwm_voltage_source("V", "in", "gnd", 5.0, 0.0, 10e3, 0.5)
    b.add_resistor("R", "in", "o", 1e3)
    b.add_capacitor("C", "o", "gnd", 1e-6)
    return b


@pytest.mark.parametrize("engine", VARIABLE)
def test_the_cap_warning_names_only_what_was_declared(engine):
    """Only v(o) declared (5 V, its honest value): i(V) keeps the default nominal 1 A while it
    reaches 5 mA, and the run warned "nominal 1 A declared for i(V)" on N8. A default is
    capped silently; a declared nominal far too large is still named, once."""
    kw = dict(engine="trbdf2", **VARIABLE[engine])
    b = _pwm_rc()
    b.set_nominal("o", 5.0)
    r, w = _run(b, 1e-3, **kw)
    assert not [x for x in w if issubclass(x.category, p.NominalWarning)], [str(x.message) for x in w]
    assert r.newton.nominal_cap_note == ""
    b = _halfwave(None)
    b.set_nominal("i(L)", 1e4)   # 1000x the inductor's 10 A
    r, w = _run(b, 40e-3, **kw)
    said = [str(x.message) for x in w if issubclass(x.category, p.NominalWarning)]
    assert len(said) == 1 and "declared for i(L)" in said[0], said


def _two_stage_lc(declare):
    """The review's two-stage LC behind a Shockley diode (50 V / 400 Hz into 20 Ohm)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 50.0, 400.0)
    b.add_shockley_diode("D", "a", "k", 1e-12, 1.0, 0.025852, 1e-12)
    b.add_inductor("L1", "k", "m", 1e-3)
    b.add_capacitor("C1", "m", "gnd", 10e-6)
    b.add_inductor("L2", "m", "o", 1e-3)
    b.add_capacitor("C2", "o", "gnd", 10e-6)
    b.add_resistor("R", "o", "gnd", 20.0)
    if declare:   # 2x each unknown's peak on the undeclared run
        for n, v in {"a": 100.0, "k": 98.5, "m": 117.3, "o": 125.7, "i(L1)": 9.03, "i(L2)": 7.17}.items():
            b.set_nominal(n, v)
    return b


def test_an_honestly_declared_run_from_zero_is_not_forced_at_the_h_floor():
    """N8's cap followed the state to zero at the start (atol x 10 x a peak that grows from
    0), which leaves the error test relative only: LTE ~ h^3 against rtol |x| ~ rtol t needs
    h -> 0 as t -> 0, and this run took 11 steps forced at the h floor in its first ns (the
    undeclared run: none). The cap now stops at 1e-3 of the nominal. Bound: at most one
    forced step (the undeclared runs of the review's ten circuits have 0 or 1)."""
    r, w = _run(_two_stage_lc(True), 5e-3, engine="trbdf2", dt=1e-6)
    assert r._trbdf2_stats.get("n_forced_accepts", 0) <= 1, r._trbdf2_stats.get("n_forced_accepts")
    t = np.asarray(r.times)
    assert np.count_nonzero(np.diff(t[t < 1e-6]) < 1e-12) <= 1   # N8: 25 such steps (11 forced)


# --- L1------------------------------------------------------------------------------------


def _newton_rc(nu=None):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_resistor("R", "a", "o", 10.0)
    b.add_shockley_diode("D", "o", "k", 1e-12, 1.0, 0.025852, 1e-12)
    b.add_capacitor("C", "k", "gnd", 1e-6)
    b.add_resistor("RL", "k", "gnd", 100.0)
    if nu:
        b.set_nominal("o", nu)
    return b


def test_the_raw_entry_warns_with_the_nominal_category_and_names_the_unknowns():
    b = _newton_rc(10.0)
    b.set_nominal("k", 10.0)
    cache = p.PwlStateSpaceCache(b.graph, b.pool)
    cache.build_lazy(1e-6)
    o = p.SimulationOptions(t_start=0.0, t_end=2e-5, dt=1e-6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p.run_transient(cache, b.graph, b.pool, o, lambda t: p.SwitchStateMask(b.graph.num_switches))
    said = [x for x in caught if issubclass(x.category, p.NominalWarning)]
    assert len(said) == 1, [str(x.message) for x in caught]
    assert "run_transient" in str(said[0].message) and "v(o), v(k)" in str(said[0].message)
    with warnings.catch_warnings():   # one category silences them
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=p.NominalWarning)
        p.run_transient(cache, b.graph, b.pool, o, lambda t: p.SwitchStateMask(b.graph.num_switches))


@pytest.mark.parametrize("who", ["sweep", "monte_carlo"])
def test_the_path_aware_sweeps_carry_declared_nominals(who):
    """They replayed the raw kernel, which dropped the nominals (round N7: with a warning
    that named run_transient). Declared, each point now takes simulate(): no such warning,
    and the readings are simulate()'s own."""
    def kpi(r, _params=None):
        return {"v": float(np.asarray(r.states)[-1, 2])}
    b = _newton_rc(10.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if who == "sweep":
            out = p.sweep_path_aware(b, params={"RL": [50.0, 100.0]}, kpi_fn=kpi,
                                     t_end=1e-4, dt=1e-6, verbose=False)
        else:
            out = p.monte_carlo_path_aware(
                b, distributions={"RL": lambda rng: 100.0 * (1 + 0.1 * rng.standard_normal())},
                kpi_fn=kpi, n_samples=3, t_end=1e-4, dt=1e-6, seed=1, verbose=False)
    assert not [x for x in caught if "raw kernel entry" in str(x.message)], [str(x.message) for x in caught]
    assert not out.failed and np.all(np.isfinite(out.kpis["v"]))
    if who == "sweep":
        ref = _newton_rc(10.0)
        ref.set_value("RL.R", 50.0)
        r, _ = _run(ref, 1e-4, dt=1e-6, engine="pwl")
        assert out.kpis["v"][0] == pytest.approx(float(np.asarray(r.states)[-1, 2]), rel=1e-9)


# --- derived nominals ------------------------------------------------------------------------


def test_an_undeclared_node_follows_its_network():
    """Bus declared; the switch node, the inductor node and the node behind the diode follow
    (same unit, reached through devices); the gate driver (through ground only), a thermal
    node and a transformer's secondary keep 1."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 48.0)
    b.add_resistor("Rs", "in", "x", 0.1)
    b.add_inductor("L", "x", "sw", 1e-3)
    b.add_diode("D", "sw", "bus", 1e3, 1e-9, 0.7)
    b.add_capacitor("C", "bus", "gnd", 100e-6)
    b.add_resistor("R", "bus", "gnd", 100.0)
    b.add_pwm_voltage_source("Vg", "g", "gnd", 12.0, 0.0, 20e3, 0.5)
    b.add_resistor("Rg", "g", "gnd", 1e3)
    b.add_transformer("T", "bus", "gnd", "s", "gnd", 1e-3, 0.25e-3, 0.99)
    b.add_resistor("Rsec", "s", "gnd", 10.0)
    b.add_voltage_source("Ta", "ta", "gnd", 25.0)
    b.add_resistor("Rth", "ta", "tj", 1.0)
    b.add_capacitor("Cth", "tj", "gnd", 1e-2)
    for n in ("ta", "tj"):
        b.node(n, "thermal")
    b.set_nominal("bus", 400.0)
    c = b.build()
    nu, _ = c.nominal_tables()
    got = {n: nu[c.node_id_of(n)] for n in ("in", "x", "sw", "bus", "g", "s", "ta", "tj")}
    assert got == {"in": 400.0, "x": 400.0, "sw": 400.0, "bus": 400.0,
                   "g": 1.0, "s": 1.0, "ta": 1.0, "tj": 1.0}
    assert c.nominal_of("sw") is None and c.nominal_of("bus") == 400.0   # derived, not declared
    b.set_nominal("sw", 5.0)      # a declaration always wins
    assert b.build().nominal_tables()[0][c.node_id_of("sw")] == 5.0


def test_a_row_follows_the_current_declared_in_its_network():
    """A node no declared current touches takes the network's (a rectifier's p / n behind
    the diodes): with nu_v x 1 S a microampere bridge's rows read 1e7 times too large."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0, 50.0)
    b.add_diode("D1", "a", "p", 1e-3, 1e-15, 0.7)
    b.add_resistor("R", "p", "gnd", 1e10)
    b.set_nominal("a", 100.0)
    b.set_nominal("i(Vs)", 1e-5)
    c = b.build()
    nu, rho = c.nominal_tables()
    assert (nu[c.node_id_of("p")], rho[c.node_id_of("a")], rho[c.node_id_of("p")]) == (100.0, 1e-5, 1e-5)


def test_the_bus_alone_runs_as_the_whole_island_declared():
    """Example 22's input stage (test_weak_island_newton_stall): with 400 V on the bus only,
    the island's nodes follow it, so the run is the one with every node declared, sample
    for sample (measured on example 22 itself at 0.15 s, 827 000 solves: 2789 at the budget
    with the bus alone before, 6 with all eleven nodes declared)."""
    def stage(names):
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("V1", "n1", "n2", 0.0, 311.0, 60.0, 0.0)
        for name, a, k in (("Da", "n1", "rp"), ("Db", "n2", "rp"), ("Dc", "gnd", "n1"),
                           ("Dd", "gnd", "n2")):
            b.add_diode(name, a, k, 1e3, 1e-9, 0.7, form="conductance")
        b.add_resistor("Rl0", "rp", "x", 0.1)
        b.add_inductor("L", "x", "sw", 5e-3)
        b.add_shockley_diode("Db0", "sw", "bus", 1e-14, 1.0, 0.025852, 1e-9)
        b.add_pwm_voltage_source("Vg", "g", "gnd", 12.0, 0.0, 20e3, 0.1)
        b.add_mosfet_level1("Q", "sw", "gnd", "g", 0.1, 2.0, 0.0, 15.0, False)
        b.add_capacitor("C", "bus", "gnd", 470e-6, 400.0)
        b.add_resistor("R", "bus", "gnd", 2000.0)
        for n in names:
            b.set_nominal(n, 400.0)
        r, _ = _run(b, 20e-3, engine="pwl", dt=5e-7)
        return r

    bus, whole = stage(("bus",)), stage(("rp", "x", "sw", "n1", "n2", "bus"))
    assert np.array_equal(np.asarray(bus.states), np.asarray(whole.states))
    ips = np.asarray(bus.newton.iterations_per_solve)
    assert np.mean(ips >= 50) <= 1e-3 and bus.newton.nominal_island_accepts > 0


# --- 4.1 / 4.3: the pivot test on the scaled matrix ----------------------------------------

ENGINES = {"pwl": dict(engine="pwl", dt=1e-5), "trbdf2": dict(engine="trbdf2"),
           "esdirk43": dict(engine="trbdf2", integrator="esdirk43"), "dsed": dict(engine="dsed")}


def _bridge(kz, declare):
    """The light-load bridge of the scaling battery at impedance level kz (100 V, 50 Hz)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0, 50.0, 0.0)
    for n, a, c in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, c, 1e3 / kz, 1e-9 / kz, 0.0, 0.7, form="conductance")
    b.add_capacitor("C", "p", "n", 1e-3 / kz)
    b.add_resistor("R", "p", "n", 1e4 * kz)
    if declare:
        for n in "apn":
            b.set_nominal(n, 100.0)
        b.set_nominal("i(Vs)", 10.0 / kz)
    return b


@pytest.mark.parametrize("engine", ENGINES)
def test_a_microampere_bridge_factors_like_its_ampere_copy(engine):
    """kz = 1e6: g_off 1e-15 S is under the absolute pivot test 1e-14, and every engine
    refused the circuit (dsed as a "floating island": its port problem factors through the
    same cache). Declared, the test reads the scaled matrix (rho / nu = 1e-7) and the run is
    the kz = 1 run per unit; undeclared it still refuses."""
    kw = ENGINES[engine]
    with pytest.raises(Exception, match="singular"):
        _run(_bridge(1e6, False), 0.1, **kw)
    r, _ = _run(_bridge(1e6, True), 0.1, **kw)
    r1, _ = _run(_bridge(1.0, True), 0.1, **kw)
    vc = r.avg("v(p)", 0.05, 0.1) - r.avg("v(n)", 0.05, 0.1)
    vc1 = r1.avg("v(p)", 0.05, 0.1) - r1.avg("v(n)", 0.05, 0.1)
    assert vc == pytest.approx(vc1, rel=1e-6)
