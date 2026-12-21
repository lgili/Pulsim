"""TR-BDF2's stage-point interpolation test (update-trbdf2-commutation-resolution).

The truncation estimate sees only capacitor voltages and inductor currents. A
switch node with no capacitance commutates on node voltages and branch
currents alone, so the controller stepped across a gate ramp in one step and
device_loss_summary read the edge's energy from a straight chord. The test
rejects a step whose trapezoidal stage lies off the chord between its ends.

Oracles: the same circuit, every element included, on trbdf2 with the step
capped at 1/500 (leg, 0.2 ns) or 1/200 (buck, 0.1 ns) of the gate ramp,
recorded once as constants (the probes' references; the buck's agrees with pwl
at 0.1 ns within 0.38 %). Measured at the defaults (2026-12-11, base c7150555
without the test in brackets): leg worst edge +0.18 % (+396 %), whole run
+0.02 % (+17.2 %); buck worst edge +1.00 % (-14.0 %), last five periods
-0.01 % (+0.12 %); gate ramp +0.04 % (+20.8 %). Over fuzz seeds 0..20 (a few
ulp on every R and C) no figure moved by 1e-6 % (absolute); the leg has no R or
C for the fuzz to move. Every band is far more than 10x that spread; the bands
are the acceptance figures of the change (the buck's 2 % is 2x its 1.00 %).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

import pulsim as p

ROOT = Path(__file__).resolve().parents[2]


def _energy(b, r, dev, a, c):
    rows = [d for d in p.device_loss_summary(b, r, t_from=a, t_to=c) if d["name"] == dev]
    return rows[0]["E_total"]


def _run(b, t_end, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end, engine="trbdf2", **kw)


# ---------------------------------------------------------------- circuits ---
T_LEG, TD_LEG, TR_LEG = 50e-6, 300e-9, 100e-9


def igbt_leg():
    """Level-1 IGBT half-bridge leg, PWL antiparallel diodes, 5 A into 1 mH to a
    200 V midpoint, 20 kHz, 100 ns gate ramps, 300 ns dead time. No capacitance
    anywhere at the switch node."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 400.0)
    b.add_voltage_source("Vmid", "mid", "gnd", 200.0)
    T, td, tr = T_LEG, TD_LEG, TR_LEG
    w = T / 2 - td - 2 * tr
    b.add_pulse_voltage_source("Vgh", "gh", "sw", 0.0, 15.0, td, w, T, tr, tr)
    b.add_pulse_voltage_source("Vgl", "gl", "gnd", 0.0, 15.0, T / 2 + td, w, T, tr, tr)
    b.add_igbt_level1("Q1", "dc", "sw", "gh", V_T=5.0, kappa=4.0, v_knee=0.01)
    b.add_igbt_level1("Q2", "sw", "gnd", "gl", V_T=5.0, kappa=4.0, v_knee=0.01)
    b.add_diode("D1", "sw", "dc", 1e3, 1e-9)
    b.add_diode("D2", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "mid", 1e-3, 5.0)
    return b


def buck_l1():
    """48 V buck, Level-1 MOSFET high side with a gate RC (5 ohm, 1 nF), Shockley
    freewheel diode, 47 uH (i0 8 A), 20 uF || 2.5 ohm, 100 kHz, 20 ns gate ramps,
    no capacitance at the switch node (the third-lot review's loss_ref.py)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet_level1("Q", "vin", "sw", "g", 1.43, 3.0, 0.0, 15.0, False)
    b.add_pulse_voltage_source("Vg", "drv", "sw", 0.0, 12.0, 0.0, 4e-6, 1e-5, 20e-9, 20e-9)
    b.add_resistor("Rg", "drv", "g", 5.0)
    b.add_capacitor("Cgs", "g", "sw", 1e-9)
    b.add_shockley_diode("D", "gnd", "sw")
    b.add_inductor("L", "sw", "out", 47e-6, i0=8.0)
    b.add_capacitor("C", "out", "gnd", 20e-6)
    b.add_resistor("RL", "out", "gnd", 2.5)
    return b


def gate_ramp():
    """24 V, 10 ohm, Level-1 IGBT, 0 -> 15 V gate, 1 us ramps (on at 0, off at
    51 us): no state variable at all."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 24.0)
    b.add_resistor("RQ", "dc", "c", 10.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 15.0, 0.0, 5e-5, 0.0, 1e-6, 1e-6)
    b.add_igbt_level1("Q", "c", "gnd", "g", V_T=5.0, kappa=4.0, v_knee=0.01)
    return b


def mos_l1():
    """golden_baseline.py's mos_l1 (Level-1 MOSFET boost-like chopper, 100 ns ramps)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdd", "vdd", "gnd", 24.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 10.0, 0.0, 5e-6, 10e-6, 1e-7, 1e-7)
    b.add_mosfet_level1("M1", "sw", "gnd", "g", 5.0, 3.0)
    b.add_inductor("L", "vdd", "sw", 100e-6)
    b.add_resistor("Rs", "sw", "out", 1.0)
    b.add_capacitor("C", "out", "gnd", 1e-6)
    b.add_resistor("RL", "out", "gnd", 20.0)
    return b


# -------------------------------------------------------- reference values ---
# Q1 per edge window (gate ramp start - 0.2 us .. ramp end + 1.5 us), uJ, at dt 0.2 ns.
_LEG_RAMPS = [(k * T_LEG + off, TR_LEG) for k in range(4)
              for off in (TD_LEG, T_LEG / 2 - TR_LEG, T_LEG / 2 + TD_LEG, T_LEG - TR_LEG)]
_LEG_REF = [20.6831, 18.5033, 0.0118283, 16.3374, 19.8536, 18.1312, 0.0118283, 15.6617,
            19.0307, 17.7607, 0.0118283, 14.9911, 18.2145, 17.3917, 0.0118283, 0.00197133]
_LEG_ALL = 1385.61
# Q per period k: turn-on (k*10us - 0.1us .. +1us), turn-off (k*10us + 3.9 .. 5 us), uJ, at dt 0.1 ns.
_BUCK_ON = [3.41617, 6.58641, 9.19402, 10.7151, 10.7981, 9.70661, 7.99959, 6.01693,
            4.18775, 2.78419]
_BUCK_OFF = [1.78798, 2.63663, 3.27597, 3.50373, 3.45084, 3.09045, 2.58811, 2.03155,
             1.54268, 1.14398]
_BUCK_LAST5 = 129.394


def leg_errors(**kw):
    b = igbt_leg()
    r = _run(b, 2e-4, **kw)
    edges = []
    for (t0, L), ref in zip(_LEG_RAMPS, _LEG_REF):
        if ref > 1.0:   # Q1's own edges (Q2's leave it ~0.01 uJ of conduction)
            e = _energy(b, r, "Q1", max(t0 - 2e-7, 0.0), min(t0 + L + 1.5e-6, 2e-4)) * 1e6
            edges.append(e / ref - 1)
    whole = _energy(b, r, "Q1", 0.0, 2e-4) * 1e6 / _LEG_ALL - 1
    return edges, whole, r


def buck_errors(**kw):
    b = buck_l1()
    r = _run(b, 1e-4, **kw)
    edges = []
    for k in range(10):
        a = k * 1e-5 - 1e-7 if k else 0.0
        edges.append(_energy(b, r, "Q", a, k * 1e-5 + 1e-6) * 1e6 / _BUCK_ON[k] - 1)
        edges.append(_energy(b, r, "Q", k * 1e-5 + 3.9e-6, k * 1e-5 + 5e-6) * 1e6
                     / _BUCK_OFF[k] - 1)
    last5 = _energy(b, r, "Q", 5e-5, 1e-4) * 1e6 / _BUCK_LAST5 - 1
    return edges, last5, r


def ramp_errors(**kw):
    b = gate_ramp()
    r = _run(b, 2e-4, **kw)
    return [_energy(b, r, "Q", 0.0, 3e-6) * 1e6 / 10.7767 - 1,
            _energy(b, r, "Q", 4.9e-5, 5.4e-5) * 1e6 / 10.7768 - 1,
            _energy(b, r, "Q", 0.0, 2e-4) * 1e6 / 187.543 - 1], r


def mos_errors(**kw):
    b = mos_l1()
    r = _run(b, 2e-4, **kw)
    return [_energy(b, r, "M1", 190e-6, 191e-6) * 1e6 / 69.257 - 1,
            _energy(b, r, "M1", 195e-6, 196e-6) * 1e6 / 1.1807 - 1,
            _energy(b, r, "M1", 0.0, 2e-4) * 1e6 / 1093.41 - 1], r


# ------------------------------------------------------------------- tests ---
def test_igbt_leg_switching_energies():
    # Measured: worst edge 0.18 %, whole run 0.02 %. Without the test:
    # +396 % / +17.2 %.
    edges, whole, r = leg_errors()
    assert len(edges) == 11
    assert max(abs(e) for e in edges) < 0.02, edges
    assert abs(whole) < 0.005, whole
    st = r._trbdf2_stats
    assert st["n_interp_rejects"] > 0   # the test is what resolved the edges
    # the device commutates: Q1 dissipates at every one of its edges
    assert min(e for e in _LEG_REF if e > 1.0) > 10.0


def test_igbt_leg_off_switch_reads_the_chord():
    # interp_tol=0 is the step control before the test: the turn-on edges
    # read from a chord across the gate ramp (+330 % on the first).
    edges, whole, r = leg_errors(interp_tol=0.0)
    assert r._trbdf2_stats["n_interp_rejects"] == 0
    assert max(abs(e) for e in edges) > 1.0
    assert abs(whole) > 0.1


def test_buck_capacitance_free_switch_node():
    # Measured: worst edge 1.00 % (off0), last five periods 0.01 %. Without
    # the test: -14.0 % / +0.12 %.
    edges, last5, r = buck_errors()
    assert max(abs(e) for e in edges) < 0.02, edges
    assert abs(last5) < 0.005, last5
    assert r._trbdf2_stats["n_interp_rejects"] > 0
    off, _, _ = buck_errors(interp_tol=0.0)
    assert max(abs(e) for e in off) > 0.05   # the base read -14 %


def test_stateless_gate_ramp():
    # Measured +0.02 / +0.04 % on the two edges; without the test +20.8 %.
    errs, r = ramp_errors()
    assert max(abs(e) for e in errs) < 0.01, errs
    off, _ = ramp_errors(interp_tol=0.0)
    assert abs(off[0]) > 0.05


def test_mos_l1_not_worse_than_before():
    # Base (interp_tol=0): +0.6408 / +0.1233 / +0.4583 %; with the test
    # +0.1235 / +0.1232 / +0.0894 % (fuzz spread 1e-4 % at most). Bands: the
    # base's own error, + 1e-4 (0.01 %, 100x that spread).
    errs, _ = mos_errors()
    base, _ = mos_errors(interp_tol=0.0)
    for e, e0 in zip(errs, base):
        assert abs(e) <= abs(e0) + 1e-4, (errs, base)


def slow_buck(K=1000.0):
    """The 48 V Level-1 buck (no switch-node capacitance) at a 10 us * K
    period, L and C scaled by K, the 20 ns gate ramps kept."""
    Tp = 1e-5 * K
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet_level1("Q", "vin", "sw", "g", 1.43, 3.0, 0.0, 15.0, False)
    b.add_pulse_voltage_source("Vg", "drv", "sw", 0.0, 12.0, 0.0, 0.4 * Tp, Tp, 20e-9, 20e-9)
    b.add_resistor("Rg", "drv", "g", 5.0)
    b.add_capacitor("Cgs", "g", "sw", 1e-9)
    b.add_shockley_diode("D", "gnd", "sw")
    b.add_inductor("L", "sw", "out", 47e-6 * K, i0=8.0)
    b.add_capacitor("C", "out", "gnd", 20e-6 * K, c0=19.2)
    b.add_resistor("RL", "out", "gnd", 2.5)
    return b, Tp


def test_ramp_floor_at_a_10_ms_period():
    # The test's step floor was 1e-7 of span_ref = 1000 * period/20 = 50 ns,
    # above the 20 ns ramp: silent, +3.36 % / +4.37 %. Now <= 1e-2 of the
    # shortest ramp: -0.25 % / -0.02 %. References: pwl at 1e-10 / 5e-11 s from
    # the interp_tol=0 run's state 1 us before the edge, extrapolated (2026-12-11).
    def edges(**kw):
        b, Tp = slow_buck()
        T = 3 * Tp
        r = _run(b, T, **kw)
        return [_energy(b, r, "Q", e - 1e-7, e + 1e-6) * 1e6 / ref - 1
                for e, ref in ((T - Tp, 2.7088), (T - 0.6 * Tp, 1.2851))], r
    on, r = edges()
    assert max(abs(e) for e in on) < 0.02, on
    assert r._trbdf2_stats["n_interp_rejects"] > 0
    off, _ = edges(interp_tol=0.0)
    assert max(abs(e) for e in off) > 0.03, off


def _lv_buck(rail):
    """A 1.2 V Level-1 buck (~20 mA), optionally beside an independent 400 V /
    4 Ohm rail."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 1.2)
    b.add_mosfet_level1("Q", "vin", "sw", "g", 0.05, 1.5, 0.0, 15.0, False)
    b.add_pulse_voltage_source("Vg", "drv", "sw", 0.0, 5.0, 0.0, 4e-6, 1e-5, 20e-9, 20e-9)
    b.add_resistor("Rg", "drv", "g", 5.0)
    b.add_capacitor("Cgs", "g", "sw", 1e-9)
    b.add_shockley_diode("D", "gnd", "sw")
    b.add_inductor("L", "sw", "out", 470e-6, i0=0.016 * 1.2)
    b.add_capacitor("C", "out", "gnd", 20e-6, c0=0.38 * 1.2)
    b.add_resistor("RL", "out", "gnd", 25.0)
    if rail:
        b.add_voltage_source("Vbig", "big", "gnd", 400.0)
        b.add_resistor("Rbig", "big", "gnd", 4.0)
    return b


def test_an_independent_rail_does_not_set_the_scale():
    # One scale per kind let the 400 V rail blunt the test: turn-off +3.90 %
    # (159 rejects), test off -0.43 %. Per connected part the rail changes
    # nothing: +0.27 % / -0.01 %, the same rows with and without it. References:
    # pwl 1e-10 / 5e-11 s over the whole run, extrapolated (2026-12-11).
    T = 3e-5
    out = []
    for rail in (False, True):
        b = _lv_buck(rail)
        r = _run(b, T)
        out.append((len(r.times),
                    _energy(b, r, "Q", T - 1e-5 - 1e-7, T - 1e-5 + 1e-6) * 1e9 / 0.071761 - 1,
                    _energy(b, r, "Q", T - 6e-6 - 1e-7, T - 6e-6 + 1e-6) * 1e9 / 0.058893 - 1))
    # the same steps (a one-row difference under a few-ulp change of a resistor,
    # fuzz seed 18: 1970 vs 1971, a reject decided at round-off; one scale per kind
    # took 159 more); the energies differ only by the solve's round-off (2e-7)
    assert abs(out[0][0] - out[1][0]) <= 2, out
    assert all(abs(a - b) < 1e-5 for a, b in zip(out[0][1:], out[1][1:])), out
    assert max(abs(out[1][1]), abs(out[1][2])) < 0.01, out


def test_interp_standdowns_are_counted():
    """The interpolation test's stand-downs are counted per cause. bridge1_vf07 at the
    defaults: a reject chain reaches the step floor at a pair turn-on, retaken at the
    chain's first step with the test off over it. How many turn-ons do so is decided at
    round-off (the default settle's turn-on chain, update-3.0-follow-ups 13.22): 0 on
    Windows where macOS read 1; 2 to 8 over ulp draws of C (4 nominal, 2026-12-11).
    Five draws (C x (1 + k 2.2e-16), k = -4..4 step 2) read 26 together on macOS,
    none of 27 draws read 0: the floor cause must show on at least one of them. The
    total is the sum of the three causes by construction (the binding adds them), so
    the test checks the floor cause itself: here only it, and once per chain."""
    from tests.oracles import lcp_pulsim_bridge as B  # noqa: PLC0415
    add_c = p.CircuitBuilder.add_capacitor
    floors = rejects = 0
    for k in (-4, -2, 0, 2, 4):
        p.CircuitBuilder.add_capacitor = (
            lambda self, n, a, c, v, *r, _k=k, **kw: add_c(self, n, a, c, v * (1 + _k * 2.2e-16), *r, **kw))
        try:
            b = B.FAMILIES["bridge1_vf07"].builder(0.0)
        finally:
            p.CircuitBuilder.add_capacitor = add_c
        st = p.simulate(b, t_end=0.2, engine="trbdf2")._trbdf2_stats
        # only the floor reason applies here: the turn-on's reject chain reaches the
        # step floor; no jump (the deviation falls with h) and no Newton stand-down
        assert st["n_interp_standdowns_jump"] == 0, st
        assert st["n_interp_standdowns_newton"] == 0, st
        floors += st["n_interp_standdowns_floor"]
        rejects += st["n_interp_rejects"]
    # The floor cause at a pair turn-on WAS defect 13.22: the pair's turn-on is now located on
    # the sum of the two diode signals (cb3763ea), so the chain no longer reaches the floor
    # here (0 on every draw and variant tried on macOS, 2026-12-16). `floors > 0` is therefore
    # gone; a count is not asserted to be 0 either, because how a chain ends is decided at
    # round-off on other platforms. Positive coverage of the floor counter is owed as a C++
    # test that drives a reject chain to the step floor (open item in tasks.md, 13.22 notes).
    # one per chain that reached the floor, not one per reject: over 61 fuzz seeds x 5 draws
    # each draw read 1..10 floors against 47..88 rejects, rejects >= 7.4 x floors per draw
    # and >= 9.8 x over the five (12..38 against 287..387). Bound 4x: a counter bumped on
    # more than one reject in four fails it, one in four exactly passes at equality (review
    # 2026-12-11p L5: `<` passed a counter bumped on every reject but one; 2026-12-11u L4).
    assert 4 * floors <= rejects, (floors, rejects)
    off = p.simulate(B.FAMILIES["bridge1_vf07"].builder(0.0), t_end=0.2, engine="trbdf2",
                     interp_tol=0.0)._trbdf2_stats
    assert off["n_interp_standdowns"] == 0


def test_the_floor_stand_down_is_not_counted_where_it_does_not_apply():
    """The floor cause must stay 0 where interpolation rejects happen but no chain
    reaches the floor: a 48 V Level-1 buck (20 ns gate ramps) stands down on jumps only
    (its MOSFET's switch node crossing sides inside a step), and a pulse-driven RC
    rejects and stands down on nothing. Measured: 50 rejects, 3 jump stand-downs, floor
    0; 5 rejects, none."""
    st = _run(buck_l1(), 3e-5)._trbdf2_stats
    assert st["n_interp_rejects"] > 0, st
    assert st["n_interp_standdowns_jump"] > 0, st
    assert st["n_interp_standdowns_floor"] == 0, st
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "a", "gnd", 0.0, 10.0, 0.0, 5e-6, 1e-5, 1e-8, 1e-8)
    b.add_resistor("R", "a", "b", 10.0)
    b.add_capacitor("C", "b", "gnd", 1e-7)
    st = _run(b, 5e-5)._trbdf2_stats
    assert st["n_interp_rejects"] > 0, st
    assert st["n_interp_standdowns"] == 0, st


# Accepted steps at the base (c7150555, the test absent), Mac.
_BASE_STEPS = {
    "buck_trbdf2": 2463, "vsi_trbdf2": 2347, "rlc152_trbdf2": 1877,
    "rlc1502_trbdf2": 2546, "shockrect51_trbdf2": 1664, "shockrect483_trbdf2": 1043,
    "shockbuck_trbdf2": 2122, "mosl1_trbdf2": 3054, "xfmr_trbdf2": 1094,
}
_BASE_LL = {"ll08": 1990, "ll12": 7469, "ll14": 20684}


def _golden_runs():
    sys.path[:0] = [str(ROOT / "openspec/changes/update-linear-time-assembly/probes")]
    import golden_baseline as g  # noqa: PLC0415
    for name, (factory, kw) in g.CASES.items():
        if name in _BASE_STEPS:
            b, sw = factory()
            yield name, lambda b=b, sw=sw, kw=kw: _quiet(p.simulate, b, switch_fn=sw, **kw)


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def test_step_count_on_resolved_circuits():
    # Measured at the defaults (2026-12-11): at most 1.044x on the nine goldens
    # (mosl1 1.085x), 1.135x on ll08, 1.007x ll12, 1.000x ll14.
    seen = 0
    for name, run in _golden_runs():
        n = run()._trbdf2_stats["n_accept"]
        assert n <= 1.3 * _BASE_STEPS[name], (name, n)
        seen += 1
    assert seen == len(_BASE_STEPS)
    sys.path[:0] = [str(ROOT / "benchmarks" / "tools"), str(ROOT / "benchmarks")]
    import v1_reader  # noqa: PLC0415
    for key, base in _BASE_LL.items():
        y = next((ROOT / "benchmarks" / "circuits").rglob(f"{key}_*.yaml"))
        n = _quiet(v1_reader.load(y).run, "trbdf2")._trbdf2_stats["n_accept"]
        assert n <= 1.3 * base, (key, n)


@pytest.mark.parametrize("bad", [-1e-3, float("nan"), float("inf")])
def test_interp_tol_is_validated(bad):
    with pytest.raises(p.OptionsError, match="interp_tol"):
        _run(gate_ramp(), 1e-5, interp_tol=bad)


def test_interp_tol_is_refused_on_the_fixed_engine():
    with pytest.raises(p.UnsupportedError, match="interp_tol"):
        _quiet(p.simulate, gate_ramp(), 1e-6, dt=1e-8, interp_tol=1e-3)


@pytest.mark.skipif(sys.platform != "darwin",
                    reason="bit identity is a local gate (digests recorded on the developer Mac)")
# The digest walks every attribute of the result, the deprecated snapshot
# history views included (they are part of the bit identity).
@pytest.mark.deprecated_surface
def test_off_switch_is_bit_identical():
    # interp_tol=0 against the base engine's digests (c7150555, before the
    # test existed): benchmarks/goldens/trbdf2_interp_off. buck_trbdf2's entry
    # was recorded again on fix/loop-charges-all-engines (2026-12-16; 57 of 557
    # digests, the diode-cache currents and the trajectory after the first edge):
    # a gate edge that changes the mode now commits its probe by backward Euler,
    # whatever interp_tol says. The trapezoid there books dtp/2 of the pre-edge
    # slope (the old mode's inductor voltage) into the post-edge step; backward
    # Euler reads only the new mode's, and the rows integrate it by its own rule.
    # 2026-12-17: buck_trbdf2's `.right_limit_states` digest recorded again, that one of
    # 557 and nothing else (b825a0f7: at a diode turn-off the right-limit row of a lone
    # inductor fed only by OFF leaks reads the slow manifold when the leak mode is a jump;
    # the rows, the stats and every other digest are bit-identical).
    # wave 24: buck_trbdf2 recorded again (83 digests, from its 5th diode event on): that event,
    # Q1's body diode switched off at a D1 turn-off, came from a cascade probe's trapezoidal
    # reflection of the pre-event inductor voltage (v(sw) above the rail); a flip the probe's
    # backward-Euler twin does not propose is held now, so 31 -> 30 diode events, all D1's.
    # mosl1_trbdf2 is the base engine's digests but for two counters (wave 16, factor reuse):
    # `.newton.factorizations` and `.stats.n_factorizations` 22655 -> 21158, the other 1497
    # Jacobians being bit for bit the last factorised one (`.newton.factor_skips`, a new key).
    sys.path[:0] = [str(ROOT / "benchmarks" / "tools"), str(ROOT / "benchmarks")]
    import json  # noqa: PLC0415

    import pwl_identity as pt  # noqa: PLC0415
    base = json.loads((ROOT / "benchmarks/goldens/trbdf2_interp_off/trbdf2_identity.json")
                      .read_text(encoding="utf-8"))
    sys.path[:0] = [str(ROOT / "openspec/changes/update-linear-time-assembly/probes")]
    import golden_baseline as g  # noqa: PLC0415
    for name in ("buck_trbdf2", "mosl1_trbdf2"):
        factory, kw = g.CASES[name]
        b, sw = factory()
        # edge_limits=False: the records before 3.2 (the trbdf2 linear-edge right limits
        # move the step-start currents the digest walks; the trajectory is the same)
        got = pt.run(lambda: p.simulate(b, switch_fn=sw, interp_tol=0.0, edge_limits=False, **kw))
        assert pt.first_difference(base[name], got) is None, name


def test_esdirk43_tests_inside_a_gate_ramp():
    # ESDIRK43 (integrator='esdirk43') keeps its own embedded estimate and tests its
    # c = 1/2 stage only from a gate edge whose femtosecond probe moved the stored
    # states (an L/R_off spike: test_spike_energy_balance.py) and on steps inside a
    # pulse source's ramp. Before the ramp rule one 79 ns step crossed the leg's 100 ns
    # turn-on ramp (v(sw) 0 -> 398 V inside it): worst Q1 edge +544.5 %, whole run
    # +26.8 % (update-3.0-follow-ups 13.20). Measured now +0.19 % / +0.02 %
    # (TR-BDF2 +0.18 % / +0.02 %); the bands are TR-BDF2's.
    edges, whole, r = leg_errors(integrator="esdirk43")
    assert max(abs(e) for e in edges) < 0.02, edges
    assert abs(whole) < 0.005, whole
    assert r._trbdf2_stats["n_interp_rejects"] > 0
    off = leg_errors(integrator="esdirk43", interp_tol=0.0)[2]
    assert off._trbdf2_stats["n_interp_rejects"] == 0


def test_a_source_set_node_and_its_curvature_cost_no_rows():
    """A 10 V 50 kHz sine joined by 1 MOhm to an RC decaying from 20 V: linear, nothing
    commutates. The test rejected on the sine's own node and current (2180 rows against
    1005, 2026-12-11 review); a source-set node is now left out and its part may bend as
    much as its source does. Bound 2 % over interp_tol=0 (measured: the same rows)."""
    def mk():
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("Vac", "in", "gnd", 0.0, 10.0, 50e3)
        b.add_resistor("Rj", "in", "out", 1e6)
        b.add_resistor("RL", "out", "gnd", 100.0)
        b.add_capacitor("C", "out", "gnd", 10e-6, c0=20.0)
        return b
    on = p.simulate(mk(), 1e-3, engine="trbdf2")
    off = p.simulate(mk(), 1e-3, engine="trbdf2", interp_tol=0.0)
    assert len(on.times) <= 1.02 * len(off.times), (len(on.times), len(off.times))


def test_a_gate_rc_sets_the_floor_where_the_source_has_ideal_edges():
    """A 48 V Level-1 buck at a 10 ms period whose gate source has ideal edges: the gate
    ramps over Rg*Cgs = 5 ns (and the Miller plateau). The floor was 1e-4 h_max = 50 ns
    and the test was silent: turn-off +7.09 % (2026-12-11 review). 1e-2 of the gate's RC
    is the floor now. Reference from two integrators, each converged in rtol (atol 1e-3
    rtol): trbdf2 at 1e-11 / 3e-12 / 1e-12 / 3e-13 / 1e-13: on 2.40617 / 2.40612 / 2.40607
    / 2.40607 / 2.40606, off 0.83722 / 0.83729 / 0.83739 / 0.83741 / 0.83742 uJ; esdirk43
    (an order-3 ESDIRK, no shared stage) at 1e-11 / 1e-12 / 3e-13 / 1e-13: on 2.40834 /
    2.40604 / 2.40626 / 2.40607, off 0.83269 / 0.83652 / 0.83739 / 0.83741 uJ. They agree
    to 1e-5 on both edges at 1e-13 (review 2026-12-11p M4 read esdirk43 at 1e-11 only, not
    yet converged: -0.56 %). dsed refuses the Level-1 MOSFET; the pwl references at
    1e-10 .. 1.25e-11 s did not converge (0.8331 .. 0.8443, non-monotone). Measured -0.20 % /
    -0.40 % (macOS); the 50 ns floor read about +7.9 % off. Bound 1 %: 2.5x the worse
    edge's error, far under the 50 ns floor's."""
    K = 1000
    tp = 1e-5 * K
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet_level1("Q", "vin", "sw", "g", 1.43, 3.0, 0.0, 15.0, False)
    b.add_pulse_voltage_source("Vg", "drv", "sw", 0.0, 12.0, 0.0, 0.4 * tp, tp, 0.0, 0.0)
    b.add_resistor("Rg", "drv", "g", 5.0)
    b.add_capacitor("Cgs", "g", "sw", 1e-9)
    b.add_shockley_diode("D", "gnd", "sw")
    b.add_inductor("L", "sw", "out", 47e-6 * K, i0=8.0)
    b.add_capacitor("C", "out", "gnd", 20e-6 * K, c0=19.2)
    b.add_resistor("RL", "out", "gnd", 2.5)
    t_end = 3 * tp
    r = _run(b, t_end)
    on = _energy(b, r, "Q", t_end - tp - 1e-7, t_end - tp + 1e-6) * 1e6
    off = _energy(b, r, "Q", t_end - 0.6 * tp - 1e-7, t_end - 0.6 * tp + 1e-6) * 1e6
    assert abs(on / 2.40607 - 1) < 0.01, on
    assert abs(off / 0.83741 - 1) < 0.01, off


def _ideal_edge_buck(K):
    tp = 1e-5 * K
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet_level1("Q", "vin", "sw", "g", 1.43, 3.0, 0.0, 15.0, False)
    b.add_pulse_voltage_source("Vg", "drv", "sw", 0.0, 12.0, 0.0, 0.4 * tp, tp, 0.0, 0.0)
    b.add_resistor("Rg", "drv", "g", 5.0)
    b.add_capacitor("Cgs", "g", "sw", 1e-9)
    b.add_shockley_diode("D", "gnd", "sw")
    b.add_inductor("L", "sw", "out", 47e-6 * K, i0=8.0)
    b.add_capacitor("C", "out", "gnd", 20e-6 * K, c0=19.2)
    b.add_resistor("RL", "out", "gnd", 2.5)
    return b, 3 * tp


@pytest.mark.parametrize("K", [1, 10])
def test_an_ideal_gate_edge_at_t0_runs_from_the_consistent_row(K):
    """update-3.0-follow-ups 13.26: the 48 V Level-1 buck whose floating gate source has an
    ideal edge at t = 0 aborted on its first step for periods up to 100 us, decided at
    round-off (51 of 61 fuzz draws). The start x keeps its algebraic unknowns at zero
    (drv = sw = 0, 12 V off the source's own row; the diode at 0 V and the MOSFET off hold
    nothing at sw), so the first step's factor collapsed and LM stalled at every h. A start
    solve that fails is now retried from the consistent row 0 (the step's h -> 0 limit)
    before the linear-solve retry: 61 of 61 draws run at K = 0.3, 1, 3 and 10.
    Reference (K = 1), trbdf2 converged in rtol (atol 1e-3 rtol) at 1e-9 / 1e-10 / 1e-11:
    on 2.583371 / 2.583352 / 2.583350, off 0.835022 / 0.835034 / 0.835031 uJ; esdirk43 at
    1e-10 / 1e-11 / 1e-12 approaches it (on 2.583798 / 2.583498 / 2.583398, off
    0.835579 / 0.835235 / 0.835098). dsed refuses the Level-1 MOSFET. Measured at the
    defaults: +0.016 % / +0.061 %. Bound 0.5 %: 8x the worse edge's error."""
    b, t_end = _ideal_edge_buck(K)
    r = _run(b, t_end)
    assert r.times[-1] == pytest.approx(t_end, rel=1e-9)
    if K != 1:
        return
    tp = t_end / 3
    on = _energy(b, r, "Q", t_end - tp - 1e-7, t_end - tp + 1e-6) * 1e6
    off = _energy(b, r, "Q", t_end - 0.6 * tp - 1e-7, t_end - 0.6 * tp + 1e-6) * 1e6
    assert abs(on / 2.583350 - 1) < 5e-3, on
    assert abs(off / 0.835031 - 1) < 5e-3, off


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_the_mosfet_pivot_hint_is_left_out_where_no_mosfet_reaches_the_node(engine):
    """Review 2026-12-11u L7: the collapsed-pivot hint about a saturated MOSFET and a
    reverse-biased diode was appended to every collapsed pivot. A node held only by two
    1e300 Ohm resistors collapses with the generic hint alone; the MOSFET clause is kept for
    a node that a MOSFET and a diode both reach."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "b", 1.0)
    b.add_capacitor("C", "b", "gnd", 1e-6)
    b.add_resistor("Rx", "b", "c", 1e300)
    b.add_resistor("Ry", "c", "gnd", 1e300)
    with pytest.raises(Exception) as e:
        _quiet(p.simulate, b, 1e-5, engine=engine, **({"dt": 1e-7} if engine == "pwl" else {}))
    m = str(e.value)
    assert "elimination collapsed at node c" in m and "MOSFET" not in m, m
