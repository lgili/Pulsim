"""add-complementarity-mode-selection tasks 6 and 4: ``mode_selection='lcp'`` and the default guard on dsed.

'lcp' replaces the settle: the LCP on the diode ports decides the mode at t = 0 and at every event
(DECISIONS.md #13). The default keeps the settle and judges each settled mode; an inconsistent one
is decided by the LCP instead and recorded in ``diagnostics['mode_guard']`` (DECISIONS.md #15).
Since the number-changing release the default ('auto') IS 'lcp' on dsed for a circuit with a PWL
diode; the guarded settle these tests compare against is ``mode_selection='legacy'``.

References: trbdf2 at rtol 1e-10 (probes/guard_survey.out, probes/extra_circuits.out) or the
prototype's exact LCP simulation (test_mode_selection_today.py). The bridges compare p - n: their
DC side floats and the common mode is a gauge the engines set differently (design D10).
"""
import warnings

import numpy as np
import pytest

import pulsim as p
import pulsim._dsed_dispatch as DD
from tests.oracles import lcp_pulsim_bridge as B

T = 1e-5
GON, GOFF = 1e3, 1e-9


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _boost(R, vth=0.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 100e-6)
    b.add_switch("S", "sw", "gnd", GON, GOFF)
    b.add_diode("D1", "sw", "out", GON, GOFF, vth)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("R", "out", "gnd", R)
    return b, p.make_pwm_switch_fn(1 / T, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)


def _buck(L=100e-6, vth=0.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", GON, GOFF)
    b.add_diode("D1", "gnd", "sw", GON, GOFF, vth)
    b.add_inductor("L", "sw", "vout", L)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("R", "vout", "gnd", 50.0)
    return b, p.make_pwm_switch_fn(1 / T, 0.3, b.switch_index_of("S"), b.graph.num_switches, 0.0)


def _half_wave_rl():
    """benchmarks/circuits/diodes/diode_half_wave_rl_load (a v1 netlist the 2.0 loader refuses)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "in", "gnd", 0.0, 10.0, 50.0)
    b.add_diode("D1", "in", "out", 200.0, 1e-6)
    b.add_resistor("R1", "out", "nl", 10.0)
    b.add_inductor("L1", "nl", "gnd", 1e-3)
    return b


def _sim(b, t_end, fn=None, guard=True, **kw):
    """guard=False: the settle alone, with BOTH guards off (the kernel's
    MODE_GUARD and the stored-sample diode-law check, which would name
    the wrong mode instead of returning it)."""
    if fn is not None:
        kw["switch_fn"] = fn
    # legacy subject: "the default" here is the guarded settle (pre-release default)
    kw.setdefault("mode_selection", "legacy")
    kw.setdefault("output_rtol", 0)  # release: the subject is the engine, not the default output rule's samples
    saved = DD.MODE_GUARD, DD.DIODE_LAW_REL
    DD.MODE_GUARD = guard
    if not guard:
        DD.DIODE_LAW_REL = 0.0
    try:
        return p.simulate(b, t_end=t_end, engine="dsed", **kw)
    finally:
        DD.MODE_GUARD, DD.DIODE_LAW_REL = saved


def _end(r, node):
    if "-" in node:
        a, c = node.split("-")
        return float(np.asarray(r.v(a))[-1] - np.asarray(r.v(c))[-1])
    return float(np.asarray(r.v(node))[-1])


def _tw_mean(r, node):
    t, v = np.asarray(r.times), np.asarray(r.v(node))
    return float(np.trapezoid(v, t) / (t[-1] - t[0]))


def test_lcp_buck_at_rest_stays_at_zero():
    b, _ = _buck()
    r = _sim(b, 1e-6, lambda t: p.SwitchStateMask(b.graph.num_switches), mode_selection="lcp")
    assert abs(_end(r, "sw")) < 1e-9
    assert r.diagnostics["mode_selection"]["lcp_count"] >= 1


def test_lcp_dcm_buck_4000_periods_matches_the_prototype():
    b, fn = _buck()
    r = _sim(b, 4000 * T, fn, mode_selection="lcp")
    assert _end(r, "vout") == pytest.approx(8.996246971827961, abs=4e-7)   # measured +1.2e-7
    assert r.diagnostics["mode_selection"]["max_pivots_per_event"] <= 2


# trbdf2 rtol 1e-10, 400 T; the settle and 'lcp' agree to the last digit here (no wrong event)
L_DELTA_REF = {(1e-5, 1): 9.100180227, (1e-5, -1): 9.100245895, (1e-4, 1): 9.099884742,
               (1e-4, -1): 9.100541421, (1e-2, 1): 9.067580214, (1e-2, -1): 9.133251029}


@pytest.mark.parametrize("delta,sign", list(L_DELTA_REF))
def test_lcp_dcm_buck_with_perturbed_inductance_completes(delta, sign):
    b, fn = _buck(L=100e-6 * (1 + sign * delta))
    r = _sim(b, 400 * T, fn, mode_selection="lcp")
    assert _end(r, "vout") == pytest.approx(L_DELTA_REF[(delta, sign)], abs=3e-6)   # measured +1.1e-6
    assert r.n_events == 1178


# R -> (trbdf2 rtol 1e-10 end v(out), events settle-only, events 'lcp')
BOOST = {20.0: (23.786198209, 852, 856), 50.0: (23.806428021, 969, 978), 500.0: (44.721664927, 1133, 1157)}


@pytest.mark.parametrize("R", list(BOOST))
def test_lcp_and_guard_fix_the_zero_threshold_boost(R):
    """With V_th = 0 the settle kept D1 ON through the DCM current zero (-0.86 / -1.07 / -1.18 A
    at R = 20 / 50 / 500 ohm), and with the guard off it refused there (DECISIONS #26). Since
    exact engine session 11 decisions at a located diode event are read on the candidate mode's slow manifold (its parasitic transient settled first),
    so the settle alone, the guarded default and 'lcp' take the same events to the last bit,
    with no repair."""
    ref, ev_settle, ev_lcp = BOOST[R]
    b, fn = _boost(R)
    r_set = _sim(b, 400 * T, fn, guard=False)
    r_lcp = _sim(b, 400 * T, fn, mode_selection="lcp")
    r_def = _sim(b, 400 * T, fn)
    assert _end(r_lcp, "out") == pytest.approx(ref, abs=2e-5)          # measured -1.5e-6 .. -1.24e-5
    assert r_lcp.n_events == ev_lcp
    assert np.array_equal(np.asarray(r_lcp.states), np.asarray(r_def.states))
    assert np.array_equal(np.asarray(r_set.states), np.asarray(r_def.states))
    assert r_def.diagnostics["mode_guard"]["repairs"] == 0


def test_half_wave_rl_rectifier_matches_the_exact_truth():
    """Against the exact truth (truth2 benchmarks/tools/exact_truth.py, diode_half_wave_rl_load,
    50 digits): D1 ON from t = 0, OFF at 10.0999172, 30.0999172, 50.0999172 ms, ON at 20 and
    40 ms + 1 us; mean v(out) 3.18069264315 V. The settle once held D1 OFF at t = 0 (1.06 V
    low; fixed by the significance ladder) and then kept it ON at the 30.0999 ms turn-off: the
    OFF probe read the root's residual (5e-15 A through g_off: +5e-9 V for ~1 ns), which is the
    located root's own error, now part of the ladder's bound. The settle alone (no guard, no
    law check) decides every event; the guard repairs nothing."""
    b = _half_wave_rl()
    truth_off = [10.0999172e-3, 30.0999172e-3, 50.0999172e-3]
    truth_on = [20.000001e-3, 40.000001e-3]
    for guard in (False, True):
        r = _sim(b, 60e-3, guard=guard)
        assert _tw_mean(r, "out") == pytest.approx(3.18069264315096, abs=1e-6)   # measured -1.1e-8
        et, ty = np.asarray(r.event_times), np.asarray(r.event_types)
        assert len(et) == 5
        assert et[ty == 2] == pytest.approx(truth_off, abs=1e-9)
        assert et[ty == 1] == pytest.approx(truth_on, abs=1e-9)
        on = np.asarray(r.switch_states)[:, b.switch_index_of("D1")].astype(bool)
        vd = np.asarray(r.v("in")) - np.asarray(r.v("out"))
        assert vd[~on].max() < 1e-3
    assert r.diagnostics["mode_guard"]["repairs"] == 0
    r_lcp = _sim(b, 60e-3, mode_selection="lcp")
    assert np.array_equal(np.asarray(r_lcp.states), np.asarray(r.states))


def test_lcp_double_crossing_with_a_band_switches_at_the_exact_instants():
    """test_double_crossing_inside_one_step_is_seen's tank at V_th = 1e-3: the correct conduction
    windows are 1.2536-1.8877 us and 7.537-8.170 us. (V_th = 0, where the turn-off inside the step
    after the turn-on used to be missed by the locator, DECISIONS.md #16 and #19: see
    test_double_crossing_inside_one_step_is_seen.)"""
    b = p.CircuitBuilder()
    b.add_capacitor("C", "t", "gnd", 100e-9)
    b.add_inductor("L", "t", "gnd", 10e-6, i0=-1.0)
    b.add_diode("D", "t", "k", GON, GOFF, 1e-3)
    b.add_resistor("R", "k", "r", 1e3)
    b.add_voltage_source("Vr", "r", "gnd", 9.5)
    r = _sim(b, 10e-6, mode_selection="lcp")
    t = np.asarray(r.times)
    on = np.asarray(r.switch_states)[:, b.switch_index_of("D")].astype(int)
    edges = t[np.flatnonzero(np.diff(on))]          # a row holds the mode of the interval ending at it
    assert edges == pytest.approx([1.2536e-6, 1.8877e-6, 7.5374e-6, 8.1703e-6], abs=1e-10)


# family, V_th, t_end, node, trbdf2 rtol 1e-9 end, tolerance (measured |error| x ~3)
BRIDGES = [
    ("bridge1_vf07", 0.0, 0.2, "p-n", 93.838054911, 3e-6),
    ("bridge1_vf0", 0.0, 0.2, "p-n", 95.171116006, 3e-6),
    ("bridge1_vf0", 1e-2, 0.2, "p-n", 95.171116116, 3e-6),
    ("bridge3_cfilter", 0.0, 0.2, "p-n", 171.787833603, 1e-7),
    ("bridge3_cfilter", 1e-2, 0.2, "p-n", 171.787833603, 1e-7),
]


@pytest.mark.parametrize("fam,vth,t_end,node,ref,tol", BRIDGES)
def test_lcp_bridges_match_trbdf2(fam, vth, t_end, node, ref, tol):
    b = B.FAMILIES[fam].builder(vth)
    r = _sim(b, t_end, mode_selection="lcp")
    assert _end(r, node) == pytest.approx(ref, abs=tol)
    ms = r.diagnostics["mode_selection"]
    assert ms["max_pivots_per_event"] <= 2 * (4 if fam.startswith("bridge1") else 6)   # 2k (D9)
    if fam == "bridge3_cfilter":
        assert ms["leak_pins"] > 0     # the floating DC bus is held by one diode's leak current


def test_lcp_series_lc_tank_into_a_diode():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_inductor("L", "in", "a", 100e-6)
    b.add_diode("D", "a", "out", GON, GOFF)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    r = _sim(b, 1e-4, mode_selection="lcp")
    r_ref = p.simulate(b, t_end=1e-4, engine="trbdf2", rtol=1e-10)
    assert _end(r, "out") == pytest.approx(_end(r_ref, "out"), abs=1e-5)
    assert _end(r, "out") > 19.0       # the tank overshoots to ~2 V_in and the diode holds it


def test_lcp_hysteresis_half_wave_rectifier():
    """V_th = 0.5 V is a hysteresis band (V_f = 0): the LCP holds the diode OFF inside it and
    releases it at the threshold; the run equals the default's and trbdf2's."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 50.0)
    b.add_diode("D", "in", "out", GON, GOFF, 0.5)
    b.add_resistor("R", "out", "gnd", 100.0)
    b.add_capacitor("C", "out", "gnd", 100e-6)
    r, r0 = _sim(b, 0.04, mode_selection="lcp"), _sim(b, 0.04)
    assert np.array_equal(np.asarray(r.states), np.asarray(r0.states))
    assert _end(r, "out") == pytest.approx(2.345320201, abs=1e-5)       # trbdf2 rtol 1e-10
    assert r.diagnostics["mode_selection"]["hysteresis_released"] >= 1


def test_lcp_banded_dcm_buck_equals_the_default():
    b, fn = _buck(vth=1e-2)
    r0, r1 = _sim(b, 400 * T, fn), _sim(b, 400 * T, fn, mode_selection="lcp")
    assert np.array_equal(np.asarray(r0.times), np.asarray(r1.times))
    assert np.array_equal(np.asarray(r0.states), np.asarray(r1.states))
    assert r1.diagnostics["mode_selection"]["lcp_count"] > r1.n_events      # the LCP decided


@pytest.mark.parametrize("fam,vth,t_end", [("dcm_buck", 0.0, 400 * T), ("bridge3_cfilter", 0.0, 0.06),
                                           ("boost_500", 1e-3, 100 * T)])
def test_guard_leaves_consistent_runs_bit_identical(fam, vth, t_end):
    b = B.FAMILIES[fam].builder(vth)
    sws = [a[0] for k, *a in B.FAMILIES[fam].parts if k == "S"]
    fn = None
    if sws:
        fn = p.make_pwm_switch_fn(1 / T, 0.5 if fam.startswith("boost") else 0.3,
                                  b.switch_index_of(sws[0]), b.graph.num_switches, 0.0)
    r_off, r_on = _sim(b, t_end, fn, guard=False), _sim(b, t_end, fn)
    assert np.array_equal(np.asarray(r_off.times), np.asarray(r_on.times))
    assert np.array_equal(np.asarray(r_off.states), np.asarray(r_on.states))
    g = r_on.diagnostics["mode_guard"]
    assert g["repairs"] == 0 and g["checks"] == r_on.n_events + 1
    g_off = r_off.diagnostics["mode_guard"]                 # judged, nothing to refuse
    assert (g_off["checks"], g_off["repairs"]) == (g["checks"], 0)


def _floating_bridge(source):
    """A four-diode bridge whose AC side floats (1 Mohm to ground) and whose DC bus is tied to it
    by 1 Mohm and the g_off leaks only: the bus common mode is an island with a 1 uS pivot."""
    b = p.CircuitBuilder()
    if source == "sine":
        b.add_sine_voltage_source("V", "s", "r", 0.0, 50.0, 50.0)
    else:
        b.add_sine_voltage_source("V", "a", "gnd", 0.0, 100.0, 50.0)
        b.add_ideal_transformer("T1", "a", "gnd", "s", "r", 0.5)
    b.add_resistor("Rr", "r", "gnd", 1e6)
    for name, an, ca in (("D1", "s", "p"), ("D2", "n", "s"), ("D3", "r", "p"), ("D4", "n", "r")):
        b.add_diode(name, an, ca, GON, GOFF)
    b.add_capacitor("C", "p", "n", 100e-6)
    b.add_resistor("R", "p", "n", 100.0)
    b.add_resistor("Rn", "n", "r", 1e6)
    return b, {"D1": ("s", "p"), "D2": ("n", "s"), "D3": ("r", "p"), "D4": ("n", "r")}


@pytest.mark.parametrize("source", ["sine", "transformer"])
@pytest.mark.parametrize("h_e_rel", [1e-7, 1e-9, 1e-10])
def test_lcp_bridge_on_a_floating_source_is_not_decided_by_rounding(source, h_e_rel, monkeypatch):
    """DECISIONS.md #21: 'lcp' ended at 11.726610 V with D2 and D3 never ON and D2 blocking
    +49.86 V, and the answer flipped with H_E_REL (wrong at 1e-10, 1e-9, 1e-7). The port model's
    history term C*v_C/h_e (1.6e6 A) left 2e-10 A of rounding on the island's 1 uS pivot: 2e-4 V
    on D2's gap at its turn-on root, where h_e moves it 3e-5 V. Reference: pwl at dt = 1e-7,
    31.876241232 V; the default (settle + guard) 31.876241228 V."""
    monkeypatch.setattr(DD, "H_E_REL", h_e_rel)
    b, pairs = _floating_bridge(source)
    r = _sim(b, 0.04, mode_selection="lcp")
    assert _end(r, "p-n") == pytest.approx(31.876241232, abs=2e-8)     # measured -4e-9
    sw = np.asarray(r.switch_states).astype(bool)
    for d, (a, c) in pairs.items():
        on = sw[:, b.switch_index_of(d)]
        v = np.asarray(r.v(a)) - np.asarray(r.v(c))
        assert on.any(), d                                              # D2 and D3 never conducted
        assert v[~on].max() < 1e-9, d                                   # D2 blocked +49.86 V
    if h_e_rel == DD.H_E_REL == 1e-7:
        # Not bit-identical to the default since F-4-3 (group C): at D4's turn-off (5.98 ms) the
        # LCP decides D1 OFF (reverse-biased, -3.6e-6 V or less, no tie) and the band-tie release
        # no longer reopens it; the default keeps D1 ON for a few samples at -7.8e-11 A.
        r0 = _sim(b, 0.04)
        assert _end(r, "p-n") == pytest.approx(_end(r0, "p-n"), rel=1e-12)


def _bridge_bank(n, ls=0.2e-3):
    """n three-phase diode bridges, each on its own 200 uF || 50 ohm bus behind 0.2 mH line
    inductors, 100 V 50 Hz, the bridges 6 deg apart."""
    b = p.CircuitBuilder()
    for k in range(n):
        for ph, ang in (("a", 0.0), ("b", -120.0), ("c", 120.0)):
            b.add_sine_voltage_source(f"V{k}{ph}", f"s{k}{ph}", "gnd", 0.0, 100.0, 50.0,
                                      np.deg2rad(ang + 6.0 * k))
            b.add_inductor(f"L{k}{ph}", f"s{k}{ph}", f"x{k}{ph}", ls)
            b.add_diode(f"Dt{k}{ph}", f"x{k}{ph}", f"p{k}", 1e3, 1e-9, 0.0)
            b.add_diode(f"Db{k}{ph}", f"n{k}", f"x{k}{ph}", 1e3, 1e-9, 0.0)
        b.add_capacitor(f"C{k}", f"p{k}", f"n{k}", 200e-6)
        b.add_resistor(f"R{k}", f"p{k}", f"n{k}", 50.0)
        b.add_resistor(f"Rg{k}", f"n{k}", "gnd", 1e6)
    return b


@pytest.mark.parametrize("mode", [None, "lcp"])
def test_a_widened_pass_does_not_release_a_diode_before_its_own_turn_off(mode):
    """DECISIONS #24. Two bridge banks over 20 ms (h_e = 2 ns): at a commutation the widened
    pass (1e4*h_e = 20 us) saw a conducting diode's current reach zero inside the window, read
    it as a contradiction, released the diode and cut it 11 us early, 0.128 V off pwl. The
    widening is now capped at half the decided mode's next event: within 1e-3 V of pwl
    extrapolated in dt (measured 3.3e-4 V), and the cap fires."""
    t_end, n = 0.02, 2
    tg = np.linspace(0.0, t_end, 2001)

    def buses(r):
        return [np.interp(tg, r.times, np.asarray(r.v(f"p{k}")) - np.asarray(r.v(f"n{k}")))
                for k in range(n)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b2 = (buses(p.simulate(_bridge_bank(n), t_end=t_end, engine="pwl", dt=dt))
                 for dt in (5e-7, 2.5e-7))
        # None: the guarded settle (mode_selection='legacy'; 'auto' is 'lcp' since the release)
        kw = {"mode_selection": "legacy" if mode is None else mode}
        r = p.simulate(_bridge_bank(n), t_end=t_end, engine="dsed", output_rtol=0, **kw)
    ref = [2 * y - x for x, y in zip(a, b2)]
    dev = max(np.abs(v - e).max() for v, e in zip(buses(r), ref))
    assert dev <= 1e-3, dev
    d = r.diagnostics
    if mode is None:
        # legacy: the guard's judge no longer reads the diode's own turn-off at its second
        # horizon as a violation (it held clearly at the first: scheduler.hpp judge_), so no
        # widened LCP repair runs and the cap has nothing to cap
        assert d["mode_guard"]["lcp"]["capped"] == 0
        return
    assert d["mode_selection"]["capped"] > 0


def _paralleled_bank(n, form="conductance", phase=0.0):
    b = p.CircuitBuilder()
    for k in range(n):
        for ph, ang in (("a", 0.0), ("b", -120.0), ("c", 120.0)):
            b.add_sine_voltage_source(f"V{k}{ph}", f"s{k}{ph}", "gnd", 0.0, 100.0, 50.0,
                                      np.deg2rad(ang + 6.0 * k) + phase)
            b.add_inductor(f"L{k}{ph}", f"s{k}{ph}", f"x{k}{ph}", 0.2e-3)
            b.add_diode(f"Dt{k}{ph}", f"x{k}{ph}", "p", 1e3, 1e-9, 0.0, form=form)
            b.add_diode(f"Db{k}{ph}", "n", f"x{k}{ph}", 1e3, 1e-9, 0.0, form=form)
    b.add_capacitor("C", "p", "n", 2e-3)
    b.add_resistor("R", "p", "n", 5.0)
    b.add_resistor("Rg", "n", "gnd", 1e6)
    return b


@pytest.mark.parametrize("n", [3, 5])
def test_paralleled_bridges_run_their_cluster_modes_on_the_pade_tier(n):
    """add-exact-propagator-strategy D2 (exact engine 7): identical paralleled bridges reach
    modes whose eigenpairs miss the defect bar (a degenerate cluster near -5 /s: defect 3.3e-7
    with three banks, backward error 3.8 u). Those modes take the Pade tier, accepted on its
    own estimated error (two scalings, a u-perturbed matrix; max over h_max/2^k): measured
    2.8e-11 (three) and 4.1e-11 (five), the true error of one such mode against a 60-digit
    exponential 0.9e-11 / 1.7e-11. Bus voltage against pwl+split at dt = 1e-7 (dt/2 moves it
    1.1e-4 V with three banks, 1.3e-6 V with five): 1.1e-4 V, the same offset two banks show
    on eigenpairs alone (test_a_settle_that_hits_its_round_cap_is_decided_by_the_lcp)."""
    t_end = 0.02
    tg = np.linspace(0.0, t_end, 2001)

    def bus(r):
        return np.interp(tg, r.times, np.asarray(r.v("p")) - np.asarray(r.v("n")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_paralleled_bank(n), t_end=t_end, engine="dsed", output_rtol=0)
        ref = p.simulate(_paralleled_bank(n), t_end=t_end, engine="pwl", dt=1e-7,
                         discontinuity_restart=True, enable_substep_state_correction=True)
    rows = r.exact["masks"]
    # which modes miss the eigenpair bar depends on the eigensolver's basis inside the
    # cluster; whatever their tier, each stated its bar
    assert rows and all(m["tier"] in (1, 2) for m in rows)
    assert all(m["defect"] <= 1e-10 for m in rows if m["tier"] == 1)
    assert all(m["pade_defect"] <= 1e-10 for m in rows if m["tier"] == 2)
    assert np.abs(bus(r) - bus(ref)).max() <= 1e-3


@pytest.mark.parametrize("n", [1, 5, 10])
def test_pwl_lcp_keeps_a_located_crossing_and_converges_on_branch_bridges(n):
    """Paralleled bridges with branch-form diodes (R_on = 1e-3) on pwl under 'lcp'
    with the restart rule and the split. The LCP read a located crossing's leftover
    (-2.7e-13 V on the port, -2.6e-8 A with a partner's g_off*v_bus) as real and
    reverted the flip; the restart's sub-steps then fell to 1e-13 s, below the OFF
    legs' L*g_off = 0.2 ps pole, and read microamps of history as kilovolts. The bus
    at 10 ms was 1.35 V (dt 1e-7) / 3.06 V (5e-8) off with five bridges, 0.23 V
    (1e-7) / 2.6 V mid-run (2.5e-8) with ten, not converging. Now the start mode
    stands where the selection only reverts located flips inside their band.
    Against the exact engine on its own samples (the tests now compare on a 1e-5 s grid, see
    _EVERY): measured 3.4e-7 / 3.2e-7 / 3.1e-7 V
    (one bridge: the floor), 2.1e-6 / 5.5e-7 / 1.6e-7 (five) and 4.8e-6 / 1.2e-6 /
    2.5e-7 (ten) at dt = 1e-7 / 5e-8 / 2.5e-8: second order (log2 ratios 1.8..2.2).
    Bound 1e-4 V (20x the largest, 4 decades below the defect); with several bridges
    the error must fall at least first order from 1e-7 to 2.5e-8 (a factor 4; the
    measured factors are 14 and 19, the defect's rose)."""
    make = lambda: _paralleled_bank(n, "branch")  # noqa: E731
    exact = _exact_bus(make, 0.01)
    err = [_bus_error(make, 0.01, dt, exact=exact) for dt in (1e-7, 5e-8, 2.5e-8)]
    assert max(err) <= 1e-4, err
    if n > 1:
        assert err[2] <= err[0] / 4, err


@pytest.mark.parametrize("phase", [1.3e-8, 2.2e-8, 2.4e-8])
def test_pwl_lcp_holds_a_located_turn_on_until_its_leftover_leaves_the_band(phase):
    """The test above's five bridges at dt = 2.5e-8, every source shifted by `phase` rad
    (a round-off-sized change of the trajectory: on Linux the unshifted run read 0.318 V).
    Near a grazing turn-on the located diode's real current grows as (dv/dt)*tau^2/(2L) and
    still sat below its leftover (-7.8e-8 A, band 3e-6 A) one step after the crossing; the
    keep interval ended there, the next step's LCP reverted the flip and the restart fell
    to 2.5e-14 s: the bus 0.318 V off the exact engine at these three shifts (macOS, before).
    The site at the interval's end, when it keeps, now extends it once by a grid step.
    Measured after: 1.55e-7 V each.
    Bound 1e-4 V, the test above's (a defect reads 3e3 times that)."""
    err = _bus_error(lambda: _paralleled_bank(5, "branch", phase), 0.01, 2.5e-8)
    assert err <= 1e-4, err


@pytest.mark.parametrize(("n", "k"), [(5, 1), (5, 8), (10, 2), (10, 3)])
def test_pwl_split_takes_a_crossing_too_near_a_step_end_at_that_end(n, k):
    """The keeps test's bridges with every source shifted by k*3.7e-9 rad (a round-off-sized
    change of the trajectory). A diode crossing located 7e-14..1.3e-12 s before a step end
    left a second piece whose backward-Euler stage (gamma*h) stamped C/(gamma*h) = 5.8e-6 S
    of round-off onto the 2 mF bus's two nodes, above the 1e-6 S that holds their common
    mode: the start solve moved the bus 3.4e5 V, every OFF diode turned on and the bus lost
    charge. Before: n = 5, k = 1 / 8 read 0.30 / 0.15 V at dt 5e-8; n = 10, k = 2 read 0.31 V
    (5e-8) and 1.97e32 V (2.5e-8), k = 3 0.86 V (5e-8). A crossing closer to an end than
    100*eps*C/(gamma*g_hold) (g_hold = 1e-6 S, the bus's driving-point conductance to ground:
    1.5e-10 s here) is now taken at that end, and the restart's sub-steps (63 pieces of
    4.2e-14 s blew ten bridges up to 5e32 V at another shift) are no shorter. Measured after
    on the 1e-5 s grid, dt 1e-7 / 5e-8 / 2.5e-8: 1.7e-6 / 3.9e-7 / 1.6e-7 (five), 3.4e-6 /
    7.9e-7 / 1.4e-7 (ten, k = 2); on the exact engine's own samples over 40 shifts x 3 dt x both sizes no cell above
    4.8e-6 (10 of 120 cells above 1e-4 before). Bound 1e-4 V, the keeps test's (a defect
    reads 1e3 times that or more); second order shows as a factor ~10 from 1e-7 to 2.5e-8,
    asserted at 4 (first order)."""
    make = lambda: _paralleled_bank(n, "branch", k * 3.7e-9)  # noqa: E731
    exact = _exact_bus(make, 0.01)
    err = [_bus_error(make, 0.01, dt, exact=exact) for dt in (1e-7, 5e-8, 2.5e-8)]
    assert max(err) <= 1e-4, err
    assert err[2] <= err[0] / 4, err


# Both engines are compared on a 1e-5 s output grid: the exact engine's dt_out rows (its
# steps unchanged) against every (1e-5/dt)-th pwl row (store_every keeps those rows
# bit-equal). Keeping every pwl row cost one result 2.7x its states array (ten bridges at
# dt 2.5e-8: 400001 x 182 states, 1.5 GB peak); the lost charge a defect leaves on the bus
# shows at every later grid row.
_EVERY = 1e-5


def _bus(r):
    return np.asarray(r.v("p")) - np.asarray(r.v("n"))


def _exact_bus(make, t_end):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(make(), t_end=t_end, engine="dsed", mode_selection="auto",
                        dt_out=_EVERY)
    return np.asarray(ex.times), _bus(ex)


def _bus_error(make, t_end, dt, split=True, exact=None):
    te, ve = exact if exact is not None else _exact_bus(make, t_end)
    every = round(_EVERY / dt)
    assert abs(every * dt - _EVERY) <= 1e-9 * _EVERY
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(make(), t_end=t_end, engine="pwl", dt=dt, mode_selection="auto",
                       discontinuity_restart=True, enable_substep_state_correction=split,
                       store_every=every)
    tr, vr = np.asarray(r.times), _bus(r)
    # the exact engine's grid rows (its event rows fall between them)
    kk = np.rint(te / _EVERY).astype(int)
    on = (np.abs(te - kk * _EVERY) <= 1e-6 * dt) & (kk < len(tr)) & (te > t_end * 0.01)
    assert on.sum() >= 0.9 * t_end / _EVERY
    assert np.abs(tr[kk[on]] - te[on]).max() <= 1e-6 * dt
    return float(np.abs(vr[kk[on]] - ve[on]).max())


def test_pwl_split_minimum_piece_holds_off_the_swept_grid():
    """Ten bridges, shift 8.5 x 3.7e-9 rad, dt 4e-8 (a cell off the grid the length was first
    swept on): with the length read from the total OFF leakage (2.5e-11 s) the restart's
    sub-steps followed the OFF legs' 0.2 ps L*g_off mode with pieces whose common-mode pivot
    was ~10 % round-off; the bus common mode swung ~90 V inside one step, two legs kept a
    1.9 mA circulating current (L/R = 0.2 s) and the bus drifted: 5.15e-4 V (5.24e-4 V with
    the holding-conductance length at a tenth of its ratio). Now the piece's pivot keeps 1 %
    (kPieceR = 100: 1.5e-10 s): 4.9e-7 V on the 1e-5 s grid. Bound 1e-4 V, the keeps test's."""
    err = _bus_error(lambda: _paralleled_bank(10, "branch", 8.5 * 3.7e-9), 0.01, 4e-8)
    assert err <= 1e-4, err


def test_pwl_split_takes_a_source_edge_too_near_a_step_start_at_it():
    """Five bridges plus an unrelated pulse source whose edge falls 3e-13 s after a grid point
    (dt 4e-8): the split cut the step there, and the 3e-13 s piece stamped the floating 2 mF
    bus past its round-off (the gate edge / source jump windows kept the old 4e-14 s snap):
    0.706 V off the exact engine. The edge is now taken at the grid point (the piece length
    floor applies to scheduled events too): 2.4e-7 V on the 1e-5 s grid. Bound 1e-4 V (a defect reads 7e3 times
    that)."""
    def make():
        b = _paralleled_bank(5, "branch")
        b.add_pulse_voltage_source("Vp", "q", "gnd", 0.0, 1.0, 5.8144e-3 + 3e-13, 1e-3)
        b.add_resistor("Rq", "q", "gnd", 1e3)
        return b
    err = _bus_error(make, 0.01, 4e-8)
    assert err <= 1e-4, err


def test_pwl_split_stays_on_for_a_large_well_held_floating_bus():
    """A single-phase bridge onto a floating 0.1 F bus with g_off = 1e-12: the length divided by
    the total OFF leakage (4e-12 S) was 1.9e-5 s, above dt, and silently took every crossing at
    a step end: 1.17e-3 V, the split-off reading. The bus is held by its 1 MOhm resistor, so the
    length is 100*eps*C/(gamma*1e-6) = 7.7e-9 s: 8.0e-7 V on the 1e-5 s grid (split off 1.17e-3 V). Bound 1e-5 V,
    100 times under the split-off reading."""
    err = _bus_error(_held_rectifier, 0.04, 1e-6)
    assert err <= 1e-5, err


def _held_rectifier(rg=1e6):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Va", "a", "gnd", 0.0, 100.0, 50.0, 0.3)
    b.add_inductor("L", "a", "x", 1e-3)
    b.add_resistor("Rs", "gnd", "y", 1e-3)
    for nm, an, ca in (("D1", "x", "p"), ("D2", "y", "p"), ("D3", "n", "x"), ("D4", "n", "y")):
        b.add_diode(nm, an, ca, 1e3, 1e-12, 0.0, form="branch")
    b.add_capacitor("C", "p", "n", 0.1)
    b.add_resistor("R", "p", "n", 10.0)
    b.add_resistor("Rg", "n", "gnd", rg)
    return b


def test_pwl_split_minimum_piece_is_reported_when_it_reaches_the_step():
    """The same rectifier with its bus held by 1 GOhm: the minimum piece is 7.6e-6 s, 7.6 steps
    of 1e-6 s, so every crossing is taken at a step end (the split-off reading, 1.17e-3 V; the
    old 4e-14 s snap read 2e-6 V here: the floor is reckoned with every diode OFF and is
    conservative). Not silent: res.counters['split_piece_min_dt'] states it (7.7e-3 with
    1 MOhm; no warning: simulate's bytecode ratchet has no room for one)."""
    def run(rg):
        return p.simulate(_held_rectifier(rg), t_end=2e-3, engine="pwl", dt=1e-6,
                          mode_selection="auto", discontinuity_restart=True,
                          enable_substep_state_correction=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        held = run(1e6).counters["split_piece_min_dt"]
        weak = run(1e9).counters["split_piece_min_dt"]
    assert 1e-3 < held < 0.1, held
    assert weak > 1, weak


def test_pwl_split_minimum_piece_ignores_an_island_no_diode_touches():
    """A 10 V pulse 0.3 us wide every 10 us charges 1 uF through a diode (each conduction is
    shorter than the 1e-6 s step), next to an idle 10 mF capacitor held by 1 GOhm that no
    diode touches. Counting that island set the minimum piece to 7.6e-7 s for the whole run:
    every conduction was cut short and the output read 6.25 V against 7.34 V (2.13 V off,
    review 2026-12-01). The common mode is algebraic, so its round-off in a piece only harms
    an island whose diodes read it: the island now sets no minimum (counter 0) and the run
    reads what it reads without the island (1.24e-4 V on the 1e-5 s grid). Bound: 2x that."""
    def make(island):
        b = p.CircuitBuilder()
        b.add_pulse_voltage_source("Vp", "s", "gnd", 0.0, 10.0, 1.3e-6, 3e-7, 1e-5)
        b.add_resistor("Rs", "s", "a", 10.0)
        b.add_diode("D", "a", "p", 1e3, 1e-12, 0.0, form="branch")
        b.add_capacitor("C1", "p", "gnd", 1e-6)
        b.add_resistor("RL", "p", "gnd", 1e3)
        b.add_resistor("Rn", "n", "gnd", 1.0)   # _bus reads p - n
        if island:
            b.add_capacitor("C2", "u", "w", 0.01)
            b.add_resistor("R2", "u", "w", 1e3)
            b.add_resistor("Rg2", "w", "gnd", 1e9)
        return b
    exact = _exact_bus(lambda: make(False), 1e-3)
    plain = _bus_error(lambda: make(False), 1e-3, 1e-6, exact=exact)
    err = _bus_error(lambda: make(True), 1e-3, 1e-6, exact=exact)
    assert err <= 2 * plain, (err, plain)


@pytest.mark.parametrize("cap", [64, 1])
def test_a_settle_that_hits_its_round_cap_is_decided_by_the_lcp(cap, monkeypatch):
    """DECISIONS #25. Bridges paralleled on one 2 mF || 5 ohm bus: at rest every diode
    pair fights over the bus, and on macOS five of them made the settle raise "did not
    settle after 64 rounds" at t = 1.8e-26 s (on Linux / Windows the same fight settles:
    0 caps, a rounding outcome). With the guard on, such an event is decided by the LCP
    from the held state. The engine's own cap at 1 round (the test hook) throws at any
    event where a diode flips, so the give-up is forced on any platform; either way the
    result is within 1e-3 V of pwl extrapolated in dt (measured 1.1e-4 V), and the forced
    cap is counted. Five bridges again since the cluster modes of identical banks take the
    Pade tier (exact engine 7; slices 5-6 had cut it to two while those modes were refused)."""
    monkeypatch.setattr(DD, "SETTLE_ROUND_CAP", cap)
    t_end, n = 0.02, 5
    tg = np.linspace(0.0, t_end, 2001)

    def bank():
        return _paralleled_bank(n)

    def bus(r):
        return np.interp(tg, r.times, np.asarray(r.v("p")) - np.asarray(r.v("n")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b2 = (bus(p.simulate(bank(), t_end=t_end, engine="pwl", dt=dt)) for dt in (5e-7, 2.5e-7))
        # legacy subject: the settle's round cap (mode_selection='legacy'; 'auto' is 'lcp')
        r = p.simulate(bank(), t_end=t_end, engine="dsed", mode_selection="legacy", output_rtol=0)
    assert np.abs(bus(r) - (2 * b2 - a)).max() <= 1e-3
    if cap == 1:
        assert r.diagnostics["mode_guard"]["settle_caps"] > 0


def _island_bridge(r_tie, c_bus):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "s", "r", 0.0, 50.0, 50.0)
    b.add_resistor("Rr", "r", "gnd", r_tie)
    for name, an, ca in (("D1", "s", "p"), ("D2", "n", "s"), ("D3", "r", "p"), ("D4", "n", "r")):
        b.add_diode(name, an, ca, GON, GOFF)
    b.add_capacitor("C", "p", "n", c_bus)
    b.add_resistor("R", "p", "n", 100.0)
    b.add_resistor("Rn", "n", "r", r_tie)
    return b


@pytest.mark.parametrize("h_e_rel", [1e-10, 1e-5])
def test_port_factor_cancellation_stays_below_the_tie_tolerance(h_e_rel, monkeypatch):
    """DECISIONS #27. The factor G + C/h cancels on a floating island's pivot: the island gap
    carries eps*C*|dv/dt|/G_tie of rounding, independent of h_e (the 1/h of the cancellation
    and the h of the increment cancel). 2 mF on a 1 uS island at 1.6e4 V/s: 7.0e-9 V, under the
    tie tolerance 1e-9*vscale = 5e-8 V, so no mode is decided by rounding at any h_e: 'lcp'
    ends 6.1e-9 V from pwl at H_E_REL 1e-10 and 1e-5 alike. Where the bound exceeds the
    tolerance the factor's pivot check refuses by name (below)."""
    monkeypatch.setattr(DD, "H_E_REL", h_e_rel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = p.simulate(_island_bridge(1e6, 2e-3), t_end=0.04, engine="pwl", dt=1e-7)
    r = _sim(_island_bridge(1e6, 2e-3), 0.04, mode_selection="lcp")
    assert _end(r, "p-n") == pytest.approx(_end(ref, "p-n"), abs=2e-8)


@pytest.mark.parametrize("engine", ["dsed", "exact"])
def test_port_factor_beyond_the_bound_refuses_instead_of_rounding(engine):
    """The same bridge on 1 Tohm ties (bound 7e-3 V, 1.4e5 x the tie tolerance): the port
    factor is numerically singular at the island's node and the run stops with the typed
    refusal naming that node; no run returns a mode chosen by rounding (DECISIONS #27, the
    sweep). 'exact' and 'dsed' refuse alike."""
    with pytest.raises(p.UnsupportedError, match="numerically singular") as ei:
        p.simulate(_island_bridge(1e12, 2e-3), t_end=0.04, engine=engine, mode_selection="lcp")
    e = ei.value
    assert (e.engine, e.feature, e.kind) == ("dsed", "floating_island", "Node")
    assert e.device in {"s", "r", "p", "n"}


def test_dsed_lcp_runs_the_gauge_release():
    """7.1 (F9 on dsed): 'lcp' on the exact engine runs the shared selector's gauge release. On
    the three-phase C-filter bridge every D5 pin it tries is refused by the judge (without the
    pin a diode is ~8 V forward), so the run keeps its pins; the counter is reported."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(B.FAMILIES["bridge3_cfilter"].builder(0.0), t_end=0.05, engine="dsed",
                       mode_selection="lcp")
    ms = r.diagnostics["mode_selection"]
    assert ms["gauge_released"] == 0 and ms["leak_pins"] > 0 and ms["errors"] == 0


def _floating_island(off, variant="plain", probe=False):
    """2 mF between p and n charged to 100 V, held to ground by 1 MOhm per node, no diode
    on it; a pulse edge `off` s before the step end at 2 us elsewhere (into an RC). "L": a
    1 mH inductor from p through 1 kOhm back to n (its current crosses the island's edge).
    probe: a 0 A current source p -> n, which stamps no matrix entry and makes the island
    ineligible for the common-mode correction (the uncorrected run, bit for bit)."""
    b = p.CircuitBuilder()
    b.add_capacitor("Ci", "p", "n", 2e-3, 100.0)
    b.add_resistor("Rp", "p", "gnd", 1e6)
    b.add_resistor("Rn", "n", "gnd", 1e6)
    if variant == "L":
        b.add_inductor("Li", "p", "q", 1e-3)
        b.add_resistor("Rq", "q", "n", 1e3)
    b.add_pulse_voltage_source("Vp", "u", "gnd", 0.0, 10.0, t_start=2e-6 - off, pulse_width=1.0)
    b.add_resistor("Ru", "u", "w", 10.0)
    b.add_capacitor("Cw", "w", "gnd", 1e-7)
    if probe:
        b.add_current_source("I0", "p", "n", 0.0)
    return b


def _island_errors(off, variant):
    """max |v - exact| over p and n, rows after t = 0, split off and on (exact: dsed on a 1 ns
    grid: its default output stores no row between t = 0 and the edge, and interpolating
    across that gap read volts off the exact curve)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(_floating_island(off, variant), t_end=4e-6, engine="dsed", dt=1e-9)
        out = []
        for split in (False, True):
            r = p.simulate(_floating_island(off, variant), t_end=4e-6, dt=1e-6, engine="pwl",
                           discontinuity_restart=True, enable_substep_state_correction=split)
            t = np.asarray(r.times)
            out.append(max(np.max(np.abs(np.asarray(r.v(n)) - np.interp(t, ex.times, ex.v(n)))[1:])
                           for n in ("p", "n")))
    return out


def test_a_diode_free_floating_island_keeps_its_stored_sample_after_a_short_piece():
    """The split cuts the step 3 ps before its end: the trailing piece's backward-Euler stage
    stamps C/(gamma*h) with a round-off of eps*C/(gamma*h*g_hold) = 0.25 of the island's 2e-6 S
    hold, and the sample stored at 2 us read v(p) = 52.0 V for 50.0 V. After each piece of a
    cut step the islands' summed KCL (Rp, Rn: no capacitor term) sets their common mode
    again: the run reads what the split-off run reads (1.46e-5 V, the step's own error)."""
    off, on = _island_errors(3e-12, "plain")
    # bound 1e-5 of the 100 V span: 1e-3 V (a miss: 2.0 V)
    assert on <= 1e-3, (on, off)


@pytest.mark.parametrize("off_t", [1e-11, 5e-11])
def test_a_floating_island_common_mode_is_set_by_its_summed_kcl_after_a_short_piece(off_t):
    """The measured short pieces (before the fix: 2.0 V at 1e-11 s, 1.06 V at 5e-11 s). Bound,
    derived: the fix leaves the common mode solving an equation of conductance-sized terms
    (round-off ~eps*100 V), so what is left is the differential's integration error, the
    split-off run's (1.46e-5 V; the 1e-11..5e-11 s piece adds O(h) of it); 2x that (two
    resolutions, AGENT_RULES). A miss measures 3.6e4-6.8e4 x the bound."""
    off, on = _island_errors(off_t, "plain")
    assert on <= 2 * off, (on, off)


def _winding_island(k, L2, probe):
    """The 3 ps test island plus a winding L2 from p to ground, coupled (k) to a winding L1
    shorted by a 0 V source (exact v(p) at 2 us: ~0)."""
    b = _floating_island(3e-12, probe=probe)
    b.add_inductor("L2", "p", "gnd", L2)
    b.add_inductor("L1", "a", "gnd", L2)
    b.add_voltage_source("Va", "a", "gnd", 0.0)
    if k > 0:
        b.add_inductor_coupling("L1", "L2", k)
    return b


def _two_islands(probe):
    """Review of 887a5499: the 3 ps island and a second one (1 mF r-s on 200 kOhm / 5 MOhm)
    joined by a 1 mH inductor n -> r."""
    b = _floating_island(3e-12, probe=probe)
    b.add_capacitor("C2", "r", "s", 1e-3, 30.0)
    b.add_resistor("Rr", "r", "gnd", 2e5)
    b.add_resistor("Rs", "s", "gnd", 5e6)
    b.add_inductor("Lx", "n", "r", 1e-3)
    if probe:
        b.add_current_source("I1", "r", "s", 0.0)
    return b


def _island_beside_an_inductor(probe):
    """Review of 887a5499: the 3 ps island tied by Rp to a node m that a 1 mH inductor (and
    1 MOhm) holds to ground."""
    b = p.CircuitBuilder()
    b.add_capacitor("Ci", "p", "n", 2e-3, 100.0)
    b.add_resistor("Rp", "p", "m", 1e6)
    b.add_inductor("Lm", "m", "gnd", 1e-3)
    b.add_resistor("Rm", "m", "gnd", 1e6)
    b.add_resistor("Rn", "n", "gnd", 1e6)
    b.add_pulse_voltage_source("Vp", "u", "gnd", 0.0, 10.0, t_start=2e-6 - 3e-12, pulse_width=1.0)
    b.add_resistor("Ru", "u", "w", 10.0)
    b.add_capacitor("Cw", "w", "gnd", 1e-7)
    if probe:
        b.add_current_source("I0", "p", "n", 0.0)
    return b


@pytest.mark.parametrize("case", [("w", 0.0, 1e-6), ("w", 0.999, 1e-6), ("w", 0.999, 1e-3), "two", "beside", "q"])
def test_an_island_an_inductor_cannot_shift_with_is_not_shifted(case):
    """Review of 028303ff: it read an inductor's current as a crossing current and shifted
    the inductor's ends apart, which moved the current that carries the stage's error and
    left a coupled winding's mutual term out (v(p) at 2 us, uncorrected -> 028303ff:
    k = 0 / 1 uH -0.723 -> +0.979 V, k = 0.999 / 1 uH -8.6e-3 -> -3.49 V, k = 0.999 / 1 mH
    -2.40 -> +1.79 V). An inductor to ground (a winding from p; one holding a node the island
    is tied to by a resistor) or between two capacitor islands (each loses its own common
    mode: one shift made r, s 1.01 V off for 0.146 V uncorrected, review of 887a5499)
    disables the correction there, as does a resistor from the inductor's untied node out of
    the island (q to ground: a uniform shift would break q's own KCL): the run equals, bit
    for bit, the same circuit with 0 A probe sources that make the islands ineligible. The
    uncorrected error itself is decided at round-off (the common mode lost at assembly), so
    its size is not asserted."""
    def build(probe):
        if case == "two":
            return _two_islands(probe)
        if case == "beside":
            return _island_beside_an_inductor(probe)
        if case == "q":
            b = _floating_island(3e-12, "L", probe)
            b.add_resistor("Rg", "q", "gnd", 1e6)
            return b
        return _winding_island(case[1], case[2], probe)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for probe in (False, True):
            r = p.simulate(build(probe), t_end=4e-6, dt=1e-6, engine="pwl", discontinuity_restart=True,
                           enable_substep_state_correction=True)
            rows.append((np.asarray(r.times), np.asarray(r.v("p")), np.asarray(r.v("n"))))
    assert all(np.array_equal(a, b) for a, b in zip(rows[0], rows[1]))


def _coupled_inside_island():
    """The 3 ps island with a 1 uH winding p -> q -> 1 kOhm -> n on it, coupled (k = 0.999)
    to a winding from a to ground loaded by 10 Ohm."""
    b = _floating_island(3e-12)
    b.add_inductor("L2", "p", "q", 1e-6)
    b.add_resistor("Rq", "q", "n", 1e3)
    b.add_inductor("L1", "a", "gnd", 1e-6)
    b.add_resistor("Ra", "a", "gnd", 10.0)
    b.add_inductor_coupling("L1", "L2", 0.999)
    return b


@pytest.mark.parametrize("case", [3e-12, 1e-11, "coupled"])
def test_an_inductor_inside_a_floating_island_shifts_with_it(case):
    """An inductor (a coupled winding too) that brings a node no capacitor or source ties
    (q, its resistor to n) into the island shifts with it: p, q and n move alike, its
    voltage, current and mutual term are untouched and its current cancels in the summed
    KCL. Before, an inductor disabled the correction and the split run's sample at 2 us
    read the common mode off (dsed: 0; the differential and the inductor current were
    right): 1 mH island 0.104 V at a 3 ps piece, 3.15 V at 10 ps, the coupled winding
    13.4 V; now 3.1e-7 / 3.1e-7 / 4.7e-10 V (split off: 4.7e-6 / 4.7e-6 / 3.0e-5 V). Bound on
    that sample: 1e-5 of the 100 V span, 1e-3 V; a miss measures 100x-1.3e4x."""
    build = _coupled_inside_island if case == "coupled" else (lambda: _floating_island(case, "L"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(build(), t_end=4e-6, engine="dsed")
        r = p.simulate(build(), t_end=4e-6, dt=1e-6, engine="pwl", discontinuity_restart=True,
                       enable_substep_state_correction=True)
    t = np.asarray(r.times)
    k = int(np.argmin(np.abs(t - 2e-6)))
    err = max(abs(np.asarray(r.v(n))[k] - np.interp(t[k], ex.times, ex.v(n))) for n in ("p", "n"))
    assert err <= 1e-3, err


@pytest.mark.parametrize("off", [3e-12, 0.5e-6], ids=["short", "long"])
def test_an_island_with_an_injected_current_is_not_shifted(off):
    """Second review: a current a `b_extra_fn` injects into an island node is not in the
    resistors' sum, so the correction removed the common mode it sets: 10 uA into p (1 MOhm
    per node: v(p) + v(n) = 10 V) read v(p) = 50 V for 55 V on every cut step, long pieces
    included. A run with a `b_extra_fn` is not corrected: on the long piece (nothing lost)
    the split run's sample equals the split-off run's to the integration error; on the 3 ps
    piece it keeps the uncorrected, round-off-decided sample (size not asserted), and the
    next sample is right again."""
    rows = []
    for split in (False, True):
        b = _floating_island(off)
        n, kp = b.pool.state_size(b.graph), b.node_id_of("p")

        def bx(_t, n=n, kp=kp):
            o = [0.0] * n
            o[kp] = -1e-5
            return o
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=4e-6, dt=1e-6, engine="pwl", discontinuity_restart=True,
                           enable_substep_state_correction=split, b_extra_fn=bx)
        rows.append(np.asarray(r.v("p")) + np.asarray(r.v("n")))
    k = 2 if off > 1e-9 else 3   # the cut step's sample (long piece); the one after (short)
    assert abs(rows[1][k] - 10.0) <= 1e-3, rows[1]   # the defect read 0.0
    assert abs(rows[1][k] - rows[0][k]) <= 1e-3


def test_a_floating_island_common_mode_jumps_with_a_source_inside_it():
    """The common mode is algebraic, so it may legitimately jump inside a piece: a 10 V edge of
    a source INSIDE the island (in series with the 2 mF), 3 ps before the step end, held by
    1 MOhm (p) and 3 MOhm (n). KCL: v(p) = (v_C + 10)/4 = 27.5 V after the edge (25 V before);
    the fix solves the summed KCL at the piece's end, it does not hold the start's common
    mode. Bound: 2x the split-off row's error at 2 us (2.9e-5 V, the inconsistent 100 V start)."""
    def build():
        b = p.CircuitBuilder()
        b.add_capacitor("Ci", "p", "m", 2e-3, 100.0)
        b.add_pulse_voltage_source("Vf", "m", "n", 0.0, 10.0, t_start=2e-6 - 3e-12, pulse_width=1.0)
        b.add_resistor("Rp", "p", "gnd", 1e6)
        b.add_resistor("Rn", "n", "gnd", 3e6)
        return b
    err = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for split in (False, True):
            r = p.simulate(build(), t_end=4e-6, dt=1e-6, engine="pwl", discontinuity_restart=True,
                           enable_substep_state_correction=split)
            k = int(np.argmin(np.abs(np.asarray(r.times) - 2e-6)))
            vc = 100.0 * np.exp(-2e-6 / (2e-3 * 4e6))
            err.append(abs(r.v("p")[k] - (vc + 10.0) / 4.0))
    assert err[1] <= 2 * err[0], err


def _trbdf2_island(case, probe):
    if case == "coupled":
        b = _coupled_inside_island()
        if probe:
            b.add_current_source("I0", "p", "n", 0.0)
        return b
    off, variant = {"3ps": (3e-12, "plain"), "0.5us": (0.5e-6, "plain"), "L": (3e-12, "L")}[case]
    return _floating_island(off, variant, probe)


@pytest.mark.parametrize("tight", [False, True], ids=["default", "tight"])
@pytest.mark.parametrize("case", ["3ps", "0.5us", "L", "coupled"])
def test_trbdf2_keeps_a_floating_islands_common_mode_on_every_row(case, tight):
    """The variable-step engine lost the island's common mode in every solve (its C/(gamma*h)
    stamps dwarf the 2e-6 S hold): every row ~2.1 mV off at h = 4 ns, the 2.8 fs edge step's
    row 78 V, the final 3 ps step's 2.0 V, an inductor inside the island 50 V. It now applies
    the fixed engine's shift (same rule, step/island_cm.hpp) to every stored row. Exact
    common mode: 0 (Rp = Rn, so the summed KCL reads v(p) + v(n) = 0 at every instant); the
    shift solves it to round-off (~eps*100 V), bound 1e-6 V (a miss: 2e-3..78 V). Every
    differential quantity is the uncorrected run's (the same circuit with a 0 A probe that makes
    it ineligible): same steps, v(p) - v(n), v(q) - v(n), the inductor and capacitor currents."""
    kw = dict(rtol=1e-6, atol=1e-9) if tight else {}
    runs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The twin's uncorrected common mode jumps (v(p) 36 V -> 50 V at the 2 us
        # edge), which the stage-point interpolation test (3.2) retakes smaller:
        # the pair is compared at interp_tol=0, the defaults' run on its own.
        rd = p.simulate(_trbdf2_island(case, False), t_end=4e-6, engine="trbdf2", **kw)
        for probe in (False, True):
            runs.append(p.simulate(_trbdf2_island(case, probe), t_end=4e-6, engine="trbdf2",
                                   record_currents=["Ci"], interp_tol=0.0, **kw))
    r, r0 = runs
    for x in (r, rd):
        cm = np.abs(np.asarray(x.v("p")) + np.asarray(x.v("n"))) / 2
        assert cm.max() <= 1e-6, (cm.max(), x.times[int(np.argmax(cm))])
    assert np.array_equal(np.asarray(r.times), np.asarray(r0.times))
    pairs = [np.asarray(x.v("p")) - np.asarray(x.v("n")) for x in runs]
    pairs += [np.asarray(x.i("Ci")) for x in runs]
    if case in ("L", "coupled"):
        pairs += [np.asarray(x.v("q")) - np.asarray(x.v("n")) for x in runs]
        pairs += [np.asarray(x.i("Li" if case == "L" else "L2")) for x in runs]
    for a, b in zip(pairs[::2], pairs[1::2]):
        assert np.max(np.abs(a - b)) <= 1e-9 * max(1.0, np.max(np.abs(b)))


@pytest.mark.parametrize("case", ["two", "beside"])
def test_trbdf2_islands_the_rule_refuses_take_the_cut_set_correction(case):
    """The islands the island rule refuses (two capacitor islands joined by an inductor, an
    island tied to a node an inductor holds to ground) are left to the floating-group rule
    (step/weak_group_cm.hpp, wave 23), which shifts their probe-sized solves onto the cut-set
    KCL; a 0 A current source (`probe`) turns that rule off, giving the uncorrected run.
    Oracle, exact at every row: two: i(Lx) = v(r)/Rr + v(s)/Rs; beside: v(p) + v(n) = v(m)
    (Rp = Rn). Measured raw -> corrected max breach: beside 36.6 -> 1.3 V (the rest from steps
    longer than probe size, which are not shifted). "two" is refused by that rule too (an
    inductor between two floating blocks: shifted, it lost 5 mV of Ci on 10 of 61 ulp draws),
    so its run equals the raw one."""
    def build(probe):
        return _two_islands(probe) if case == "two" else _island_beside_an_inductor(probe)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for probe in (False, True):
            r = p.simulate(build(probe), t_end=4e-6, engine="trbdf2")
            v = lambda n, r=r: np.asarray(r.v(n))  # noqa: E731
            if case == "beside":
                k = np.abs(v("p") + v("n") - v("m"))
            else:
                k = np.abs(np.asarray(r.i("Lx")) - v("r") / 2e5 - v("s") / 5e6) * 2e5
            out.append((k.max(), v("p")[-1] - v("n")[-1]))
    (k_c, d_c), (k_r, d_r) = out
    # beside: corrected <= 2.52 V over 61 ulp draws (raw up to 36.6 V on the nominal
    # values); bound 5 V. "two" is refused, nothing to grade but the capacitor.
    if case == "beside":
        assert k_c < 5.0, (k_c, k_r)
    # the two runs take different steps ("two": 1020 vs 1030 rows); the final capacitor
    # voltage differed by up to 5e-4 V of 100 V over 61 ulp draws: bound 1e-5 relative
    assert abs(d_c - d_r) <= 1e-5 * abs(d_r)


def test_trbdf2_shifts_the_right_limit_rows_of_a_floating_island():
    """Review: on a run with a stateful kind (a saturable buck inductor elsewhere) a gate edge
    stores a right-limit row from a short re-solve that was not shifted, and shifting the probe
    it starts from in place moved that re-solve (q - n 2.8 V off). Island: 1 mF charged to 80 V
    between p and n, a 10 V source m -> p and a 100 uH inductor n -> q -> 2 kOhm -> p inside it,
    held by 220 kOhm (m) and 4.7 MOhm (n). Its summed KCL is exact: v(m)/Rm + v(n)/Rn = 0 on
    every solved row; 1.9e-4 A on the right-limit rows uncorrected (39 V off), 4e-20 A now. Bound
    1e-9 A (0.2 mV on Rm)."""
    b = p.CircuitBuilder()
    b.add_capacitor("Ci", "p", "n", 1e-3, 80.0)
    b.add_voltage_source("Vi", "m", "p", 10.0)
    b.add_inductor("Li", "n", "q", 1e-4)
    b.add_resistor("Rq", "q", "p", 2e3)
    b.add_resistor("Rm", "m", "gnd", 2.2e5)
    b.add_resistor("Rn", "n", "gnd", 4.7e6)
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, 0.0)
    b.add_saturable_inductor("L", "sw", "vout", 1e-4, 0.3, 2e-5)
    b.add_capacitor("C", "vout", "gnd", 4.7e-5)
    b.add_resistor("R", "vout", "gnd", 50.0)
    fn = p.make_pwm_switch_fn(1e5, 0.3, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    km, kn = b.node_id_of("m"), b.node_id_of("n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=40e-6, engine="trbdf2", switch_fn=fn,
                       recorders=[p.Recorder("rv", ["v(m)", "v(n)"], keep="every", event_rows=True)])
    S = np.asarray(r.states)
    R = np.asarray(r.right_limit_states, dtype=float).reshape(-1, S.shape[1])
    ev = r.events   # second review: the event rows' right side (hooks) read 1.5e-4 A
    assert len(R) > 0 and len(ev.t) > 0
    for X in (S[1:], R, np.asarray(ev.left_states), np.asarray(ev.right_states)):   # row 0: the IC as given
        kcl = np.abs(X[:, km] / 2.2e5 + X[:, kn] / 4.7e6)
        assert kcl.max() <= 1e-9, kcl.max()


def _refused_island(case):
    """A floating capacitor island the common-mode correction finds and refuses, per class."""
    if case == "two":
        return _two_islands(False), {}
    if case == "beside":
        return _island_beside_an_inductor(False), {}
    b = _floating_island(3e-12, "L" if case == "q" else "plain")
    if case == "q":
        b.add_resistor("Rg", "q", "gnd", 1e6)
    elif case == "isrc":
        b.add_current_source("I0", "p", "n", 0.0)
    elif case == "vccs":   # on the island (0 S): a controlled current into it
        b.add_vccs("G1", "w", "gnd", "p", "n", 0.0)
    elif case == "vcvs_on":   # its output on the island (final review: 52 V off, silent)
        b.add_vcvs("E2", "w", "gnd", "p", "x", 0.1)
        b.add_resistor("Rx", "x", "n", 1e3)
    elif case == "vcvs":   # elsewhere in the run: it reads a node besides its own terminals
        b.add_vcvs("E1", "w", "gnd", "e", "gnd", 1.0)
        b.add_resistor("Re", "e", "gnd", 1e3)
    elif case == "b_extra_fn":
        n = b.pool.state_size(b.graph)
        return b, {"b_extra_fn": lambda _t, n=n: [0.0] * n}
    return b, {}


_REASON = {"two": "joins it to another floating capacitor island", "beside": "'Lm' joins it to ground",
           "q": "'Rg' leaves it from a node held only through an inductor",
           "isrc": "'I0' (a current source", "vccs": "'G1' (a current source",
           "vcvs_on": "'E2' (a current source", "vcvs": "'E1' in the run reads a node besides",
           "b_extra_fn": "the run has a b_extra_fn"}


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("case", list(_REASON))
def test_a_floating_island_the_correction_refuses_is_named_in_a_warning(case, engine):
    """An island the rule finds but does not correct keeps the lost common mode (trbdf2: 105 V,
    24.4 V, 66 V off on `two`, `beside`, `q`; pwl's 3 ps cut sample 0.64-3.8 V) and used to be
    silent. The run now warns once per island at setup, naming its nodes and the reason."""
    b, kw = _refused_island(case)
    corrected = case == "q" and engine == "trbdf2"   # its winding is a link there (island_cm dt_f)
    if engine == "pwl":
        kw.update(dt=1e-6, discontinuity_restart=True, enable_substep_state_correction=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.simulate(b, t_end=4e-6, engine=engine, **kw)
    msgs = [str(x.message) for x in w if "floating capacitor island" in str(x.message)]
    if corrected:
        assert not msgs, msgs
        return
    assert msgs and all("is not corrected" in m for m in msgs), msgs
    assert any(_REASON[case] in m and "node(s) p, n" in m for m in msgs), msgs
    assert len(msgs) == (2 if case == "two" else 1), msgs


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("case", ["eligible", "grounded", "bridge"])
def test_no_floating_island_warning_without_a_refused_island(case, engine):
    """Silent on an island the rule corrects, on a grounded circuit (the 2 mF to ground), and on a
    floating diode bridge (its own path, not this note)."""
    if case == "bridge":
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("Vac", "s", "b", v_dc=0.0, v_amplitude=325.0, frequency=50.0, phase=0.0)
        b.add_resistor("Rs", "s", "a", 1e-3)
        p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="b", dc_pos="dp", dc_neg="dn")
        b.add_capacitor("C", "dp", "dn", 470e-6)
        b.add_resistor("RL", "dp", "dn", 1000.0)
        b.add_resistor("Rt", "dn", "gnd", 1e6)
        t_end = 2e-3
    else:
        b = _floating_island(3e-12)
        if case == "grounded":
            b = p.CircuitBuilder()
            b.add_capacitor("Ci", "p", "gnd", 2e-3, 100.0)
            b.add_resistor("Rp", "p", "gnd", 1e6)
        t_end = 4e-6
    kw = dict(dt=1e-6, discontinuity_restart=True, enable_substep_state_correction=True) if engine == "pwl" else {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end=t_end, engine=engine, **kw)
    assert not [x for x in w if "floating capacitor island" in str(x.message)]
    assert list(r.floating_island_notes) == []
