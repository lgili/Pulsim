"""The restart's stage-2 fallback also catches a stage-2 turn-on that undoes stage 1.

At a transformer converter's switch-off (flyback, forward; coupling 0.95, g_off = 1e-6)
the magnetising flux has nowhere to go: the exact solution drains it through g_off in
~1 ns and the rectifier turns off 58 ps (flyback) / 32 ps (forward) after the gate. The
restart's stage 1 (backward Euler) does the same; its SDIRK stage 2, from the pseudo
previous state x0* = x0 + ((1-γ)/γ)(x1 - x0), has R(z) < 0 for this stiff mode, flips
the sign of the residual flux and forward-biases the rectifier again. Kept, the
secondary trapped 0.04 A (flyback, dt), 0.03 A (dt/4), 0.12 A (dt/16) at every
switch-off, a fixed fraction of the period's energy: the `exact` error of V(out) was
0.11 at dt, 0.10 at dt/4, 0.067 at dt/16 (forward 0.092 / 0.085). Now such a stage 2
is re-tried as backward Euler like a stage-2 turn-off: 2.6e-6 (flyback), 5e-6 (forward).

Truth: the 50-digit exact engine (benchmarks/tools/exact_truth.py on the
exact-truth branch), conductance form, sampled with mpmath.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CIRCUITS = ROOT / "benchmarks" / "circuits" / "switching" / "isolated"
RULE = dict(discontinuity_restart=True)
SPLIT = dict(discontinuity_restart=True, enable_substep_state_correction=True)

# exact truth at t = 100 us (V(out) is a capacitor voltage: continuous at the gate edge there)
FLYBACK_VOUT_100US = 6.13112757797267
FORWARD_VOUT_100US = 4.11310611813393
FORWARD_ILO_100US = 5.13702824155989
# flyback, 100 ns after the first switch-off: the rectifier is off, the secondary
# carries its g_off leakage only (exact: +1.56e-6 A; before the fix -0.0401 A)
FLYBACK_IS_8_1US = 1.56023291009852e-6


def _case(monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "tools"))
    pytest.importorskip("yaml")
    import v1_reader

    case = v1_reader.load(CIRCUITS / f"{name}.yaml")
    case.t_end = 1e-4
    return case


def _run(case, div, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # the g_off spike warning at the switch-off
        return case.run("pwl", dt=case.dt / div, **kw)


@pytest.mark.parametrize("kw", [RULE, SPLIT], ids=["restart", "split"])
def test_flyback_releases_its_secondary_at_every_switch_off(monkeypatch, kw):
    case = _case(monkeypatch, "flyback_converter")
    for div in (1, 2):
        r = _run(case, div, kw)
        t = np.asarray(r.times)
        k = int(np.argmin(np.abs(t - 8.1e-6)))
        # measured +1.5602e-6 A at dt and dt/2 (F-R-4); with the one-mode
        # projection +1.05e-5 / +9.0e-7 A; before the BE re-take -0.040 / -0.033 A
        assert abs(r.i("T1.s")[k] - FLYBACK_IS_8_1US) < 1e-8
        # measured -3.4e-5 / -1.8e-5 V; before +0.146 / +0.134 V (not converging)
        assert r.v("out")[-1] == pytest.approx(FLYBACK_VOUT_100US, abs=5e-4)
        # F-R-4: the edge's projection now takes the magnetizing mode too, so
        # stage 2 has no residual to flip (5 BE re-takes with the one-mode fit);
        # the re-take itself stays covered by test_restart_review_fixes
        assert r.counters["stage2_be_kept"] == 0


@pytest.mark.parametrize("kw", [RULE, SPLIT], ids=["restart", "split"])
def test_forward_converter_agrees_with_the_exact_truth_as_dt_halves(monkeypatch, kw):
    case = _case(monkeypatch, "forward_converter")
    errs = []
    for div in (1, 2):
        r = _run(case, div, kw)
        errs.append(abs(r.v("out")[-1] - FORWARD_VOUT_100US))
        # measured +3e-6 / +1e-6 A (F-R-4; +2.1e-5 / +1.4e-4 A with the one-mode
        # projection); before +0.160 / +0.149 A
        assert r.i("L_o")[-1] == pytest.approx(FORWARD_ILO_100US, abs=2e-3)
    # measured 2.2e-7 / 7.6e-7 V rule, 2.3e-6 / 8.5e-7 V split (F-R-4; 7.1e-6 /
    # 9.0e-5 V with the one-mode projection); before the
    # BE re-take 0.157 / 0.151 V (not converging)
    assert max(errs) < 1e-3, errs


@pytest.mark.parametrize("kw", [RULE, SPLIT], ids=["restart", "split"])
def test_forward_switch_off_projects_both_winding_modes_and_rectifier_conducts(monkeypatch, kw):
    """F-R-4: at the switch-off both windings see only g_off, so the fast subspace
    has two modes (leakage, τ ≈ 10 ps; magnetizing, τ = L(1 + k)·g_off ≈ 0.39 ns).
    The edge's projection fitted one (its growth test stopped at the leakage floor
    g_leak·(1 + v_max), 19.5 mA at stage 1's 6.5 kV), left 5 % of the magnetizing
    mode in x0+ and D_rect was held off for a whole step (first order in dt). On
    the OFF mode's slow manifold the primary carries g_off·V_in, the secondary ~0
    and D_rect is forward-biased (the truth re-conducts 6.1 ns after the edge)."""
    case = _case(monkeypatch, "forward_converter")
    case.t_end = 8.25e-6
    r = _run(case, 1, kw)
    t = np.asarray(r.times)
    k0 = int(np.searchsorted(t, 8e-6 - 1e-15))   # the edge's left sample
    i1, i2 = r.i("T1.p")[k0], r.i("T1.s")[k0]
    recs = [x for x in r.reinit_records if 7.99e-6 < x.t < 8.25e-6]
    assert len(recs) == 1 and recs[0].t == pytest.approx(8e-6, abs=1e-15)
    assert recs[0].kind == "cut_set" and sorted(recs[0].states) == ["T1.p", "T1.s"]
    # dW = ½·JᵀLJ, J = x0+ − x0 with x0+ = (g_off·V_in, 0): measured rel 1.1e-8;
    # with the one-mode fit about 1 % off
    lm, mm = 200e-6, 0.95 * 200e-6
    j1, j2 = 1e-6 * 24.0 - i1, -i2
    assert recs[0].dW == pytest.approx(0.5 * lm * (j1 * j1 + j2 * j2) + mm * j1 * j2, rel=1e-6)
    k = int(np.argmin(np.abs(t - 8.1e-6)))
    # (SW, D_rect, D_fw), the netlist's order: D_rect conducts from the edge's
    # step on (with the one-mode fit [0, 0, 1] until the next step)
    assert [bool(b) for b in r.switch_states[k]] == [False, True, True]
    # the secondary carries no trapped flux: dt/100 gives -6.71e-6 A (measured
    # -6.87e-6 A here; with the one-mode fit D_rect was off; trapped it was ~16 mA)
    assert abs(r.i("T1.s")[k] - -6.71e-6) < 1e-6
    assert r.counters["stage2_be_kept"] == 0


# half_bridge_transformer_dc (rule alone, dt 100 ns): I(T1.s) at the end of the steps
# in which a rectifier diode turns off; reference: pwl + restart at dt/100
HALF_BRIDGE_IS_EDGES = ((492.4e-6, 3.4911e-5), (631.3e-6, 3.6752e-5))


def test_half_bridge_turn_off_cut_keeps_its_located_crossing(monkeypatch):
    """A rectifier turn-off inside a restart step is located and the step cut there;
    the first piece ends AT the crossing (v_D = 0), so its stage 2 may iterate on
    that round-off: a flip, or a flip and back. The cycle was left as solved, read
    as an unsettled piece, and the uncut step stood: the secondary kept 15 % / 35 %
    of its off-state settling at these two edges (+3.3e-6 V on V(out) each, first
    order in dt), which edge depended on a 1e-9 V difference in the previous
    switch edge's projection. Kept, the step's error is its first-order part:
    +1.2e-7 / +1.9e-7 A (0.3 % / 0.5 %); the bound 2 % lies between."""
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "tools"))
    pytest.importorskip("yaml")
    import v1_reader

    case = v1_reader.load(ROOT / "benchmarks" / "circuits" / "magnetics" / "half_bridge_transformer_dc.yaml")
    case.t_end = 0.64e-3
    r = _run(case, 1, RULE)
    t = np.asarray(r.times)
    i_s = np.asarray(r.i("T1.s"))
    for te, ref in HALF_BRIDGE_IS_EDGES:
        k = int(np.searchsorted(t, te + 1e-12)) - 1   # the step end's last sample
        assert t[k] == pytest.approx(te, abs=1e-12)
        assert abs(i_s[k] - ref) < 0.02 * ref, (te, i_s[k])
    assert r.counters["restart_piece1_flips_kept"] == 0   # every iteration: the crossing's round-off


def _two_diodes(offset, kw=dict(RULE, enable_substep_state_correction=False), form="conductance"):
    """D1 freewheels a 6.9 mA inductor current that ramps to zero 0.8 dt after the gate
    edge at 5 us (the located cut); D2, an independent loop on a 2.5 MHz sine, conducts
    while V2 > 0. With offset 0.3 V the sine dips below zero at piece 1's end but not at
    the uncut step's stage times: a real flip of D2 inside piece 1 (scanned, rule alone)."""
    import pulsim as p

    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    # form 'ideal': branch form with R_on = 0
    g_on, fk = (None, "branch") if form == "ideal" else (1e3, form)
    b.add_switch("S", "in", "a", g_on, 1e-9, form=fk)
    b.add_diode("D1", "gnd", "a", g_on, 1e-9, form=fk)
    b.add_inductor("L", "a", "m", 1e-3)
    b.add_voltage_source("Vo", "m", "gnd", 8.62)   # ramp down (10-8.62)/8.62 x 5 us = 0.8 us
    b.add_sine_voltage_source("V2", "s", "gnd", offset, 1.0, 2.5e6, 0.79)
    b.add_resistor("R2", "s", "k", 10.0)
    b.add_diode("D2", "k", "gnd", g_on, 1e-9, form=fk)
    n, k = b.graph.num_switches, b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t < 5e-6)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # the rule alone by default, named: the release default adds the split, which
        # locates D2's own turn-offs as cuts too (7 cuts with it, both device forms; 1
        # without, as stated)
        return p.simulate(b, t_end=8e-6, dt=1e-6, engine="pwl", switch_fn=fn, **kw)


# settle and 'auto' named; the rule alone names the split off (the release default adds it)
@pytest.mark.parametrize("mode", [{"mode_selection": "legacy"}, {"mode_selection": "auto"}], ids=["settle", "auto"])
def test_a_second_diode_flipping_inside_the_first_piece_is_not_forced(mode):
    """Piece 1's stage 2 is forced back to stage 1's mode only when every diode it moved
    is one the locator found crossing at the cut. D2's flip inside piece 1 is real: it
    is taken as in any other stage 2 (counted), and D1's located cut still stands. The
    control (offset 2 V: D2 never flips) forces nothing."""
    # under 'auto' the LCP decides the piece's stage 2 (no settle solve to track):
    # the same decision from its input and output masks
    r = _two_diodes(0.3, {**RULE, "enable_substep_state_correction": False, **mode})
    assert r.counters["n_restart_cuts"] == 1
    assert r.counters["restart_piece1_flips_kept"] == 1
    c = _two_diodes(2.0, {**RULE, "enable_substep_state_correction": False, **mode}).counters
    assert c["n_restart_cuts"] == 1 and c["restart_piece1_flips_kept"] == 0
    # the split: the cut flips the located bits only (the locator's record); D2's
    # flip kept in piece 1 survives the cut, so the right limit at the cut is the
    # located turn-off's alone (solved as a continuity point, no fallback), and
    # D1 (not D2) is the diode taken at its crossing (no crossing left unmoved).
    # Before, D2 was reset at the cut: piece B re-decided it, the row was counted
    # as a fallback (1).
    s = _two_diodes(0.3, {**SPLIT, **mode})
    assert s.counters["restart_piece1_flips_kept"] == 1
    assert s.n_right_limit_fallbacks == 0
    assert s.counters["restart_crossings_unmoved"] == 0


@pytest.mark.parametrize("form", ["conductance", "branch", "ideal"])
@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_a_cut_turn_off_is_moved_on_its_own_pieces_slope(form, mode):
    """The restart cut's located D1 turn-off (5.8005 us, 0.8 us after the gate edge that
    turned D1 on) is moved onto its crossing with the slope of piece 1's OWN mode: the
    secant's second point is piece 1's stage-1 state (D1 ON), not the piece's start (the
    pre-edge solve, D1 OFF: its ON signal g_off·(-10 V) gave 0.012 A/s for the inductor's
    -8.6e3 A/s, tau 4.6e-8 s > snap·dt = 1e-12 s, so the settle's branch-form turn-off was
    left unmoved and its right-limit row read v(a) = 0.270 V). Where piece 1 already solved
    D1 OFF (the LCP, the conductance settle) there is no leftover: nothing moves."""
    import pulsim as p

    s = _two_diodes(0.3, {**SPLIT, "mode_selection": mode}, form=form)
    assert s.counters["restart_crossings_unmoved"] == 0   # tau 6.3e-14 s vs 1e-12 s: 16x inside
    assert s.n_right_limit_fallbacks == 0
    v = p.with_event_limits(s)
    t = np.asarray(v.times)
    k = np.flatnonzero((t[1:] == np.nextafter(t[:-1], np.inf)) & (np.abs(t[:-1] - 5.8005e-6) < 1e-9))
    assert len(k) == 1
    # exact: D1 turns off at i_D = 0 and node a is then held by L and the two 1e-9 S leaks
    # (tau = L*2e-9 = 2e-12 s): the right limit is that mode's slow manifold, v_L = 0, so
    # v(a) = v(m) = 8.62 V (the exact engine's row: 8.62 V, i(L) = -7.24e-9 A). Bound 1e-6
    # of the 10 V span; the defect read 0.270 V off the held-current value (then 0 V)
    assert abs(np.asarray(v.v("a"))[k[0] + 1] - 8.62) <= 1e-5
