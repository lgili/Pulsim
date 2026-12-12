"""Release findings, group F, fourth session: the output rule's promise.

The rule promises that linear interpolation between stored samples stays within
``output_rtol·range`` (floored at ``atol``) of the exact trajectory. The stored samples
are the RECOVERED vector (node voltages, branch currents), not only the state: a node
behind a high impedance reads a state's chord error times that impedance.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p
from pulsim._result_views import with_right_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "benchmarks" / "tools"))
import metrics  # noqa: E402
import v1_reader  # noqa: E402

LL06 = "circuits/switching/buck/ll06_buck_vcswitch.yaml"


def _no_dt(case, **kw):
    b, sw, _ = case.build()
    args = dict(engine="exact", t_start=case.t_start, **kw)
    if sw is not None:
        args["switch_fn"] = sw
    if not case.uic:
        args["initial_state"] = case._dc_start(b, sw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, case.t_end, **args)


def _ratio(r, flow, col, rtol):
    """The rule's worst chord against the exact flow (the same run at a smaller
    output_rtol, same events), events and the step leaving them excluded."""
    rr, ff = with_right_limits(r), with_right_limits(flow)
    excl = [(e, np.nextafter(e, np.inf)) for e in np.asarray(r.event_times, dtype=float)]
    return metrics.rule_ratio_flow(np.asarray(rr.times), np.asarray(v1_reader.observable(rr, col)),
                                   np.asarray(ff.times), np.asarray(v1_reader.observable(ff, col)),
                                   rtol=rtol, atol=1e-9, exclude=excl)


def test_f4_a_high_impedance_node_is_held_to_its_own_tolerance():
    """ll06: with switch and diode both off V(sw) = (48·g_s − I(L1))/(g_s + g_d), 5 kΩ: the
    rule held I(L1) to 0.82 of its tolerance and V(sw) read 596 × its own (32.76 V against
    33.05 V across a 5.5 ns chord). Now every stored column is within the promise."""
    case = v1_reader.load(ROOT / "benchmarks" / LL06)
    r = _no_dt(case, output_rtol=1e-5)
    flow = _no_dt(case, output_rtol=5e-7)
    assert np.array_equal(np.asarray(r.event_times), np.asarray(flow.event_times))
    assert flow.diagnostics["output_grid"]["n_output_capped"] == 0
    for col in ("V(sw)", "V(n_l)", "V(out)", "I(L1)"):
        assert _ratio(r, flow, col, 1e-5) <= 1.0, col


def test_f4_rule_ratio_flow_reads_each_chord_as_one_smooth_piece():
    """metrics.rule_ratio_flow: the flow at a chord's midpoint comes from the dense samples
    inside that chord and its two ends only (a source corner or a jump next to it never
    enters the stencil: the global reading put 5e6 on a 1 ns pulse edge)."""
    t = np.linspace(0.0, 1.0, 11)
    y = np.exp(-3 * t)
    td = np.linspace(0.0, 1.0, 1001)
    r = metrics.rule_ratio_flow(t, y, td, np.exp(-3 * td), rtol=1.0, atol=0.0)
    worst = np.max(np.abs(0.5 * (y[:-1] + y[1:]) - np.exp(-3 * 0.5 * (t[:-1] + t[1:]))))
    assert abs(r * (1.0 - np.exp(-3.0)) - worst) < 1e-9


def test_f4_rule_ratio_flow_never_extrapolates_one_short_dense_piece():
    """One dense sample 1.8 ns into a 985 ns chord (ll09 after its 24 us edge): the quadratic
    through it and the chord's ends extrapolated the fast piece's curvature over the long one
    (5.8x on a chord within 0.02 of its tolerance); the dense run's own chord is read instead."""
    t = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])            # a straight flow ...
    td = np.array([0.0, 1.8e-3, 1.0])   # ... whose dense sample sits a little above it
    yd = np.array([0.0, 1.8e-3 + 1e-6, 1.0])
    r = metrics.rule_ratio_flow(t, y, td, yd, rtol=1e-3, atol=0.0)
    assert r < 1e-3


CLAMP = "circuits/diodes/diode_clamp_overvoltage.yaml"


def test_f8_a_source_corner_is_always_a_stored_sample():
    """D-1 (session 7): the no-edge gate poll landed at 2.5199999999999966e-3, 3.4e-18 s short
    of the pulse's fall corner at 2.52e-3: at_corner was false, the landing counted as
    transparent and the rule deferred it, so the stored line 1.02 ms -> 2.533 ms ran straight
    across the corner (9.64x its tolerance at 2.5162 ms). A corner is a kink of the output:
    it is stored whatever lands on its instant, and the referee reads every line."""
    import output_rule_referee as F
    case = v1_reader.load(ROOT / "benchmarks" / CLAMP)
    r = _no_dt(case, output_rtol=1e-5)
    t = np.asarray(r.times)
    for c in (1e-3, 1.02e-3, 2.52e-3, 2.54e-3):
        assert np.min(np.abs(t - c)) <= 1e-12, c
    rec = F.check(CLAMP)
    assert rec["comparable"], rec
    assert rec["ratio"] <= 1.0, rec


def test_rule_resolves_a_sub_ps_mode_instead_of_clamping_its_step():
    """Session 13: after the commutation at 3.7658 us a 0.4 ps mode drives x[14] 0 -> 2.1 V. The
    rule's step was floored at 64 eps max(1, |t|) = 1.42e-14 s: 78 lines at that floor, the
    referee's reading 1.29 x the bound (and ~15 x on the first lines, chord ~ dx (L / tau) / 8).
    The floor is now 128 ulps of t; no line sits at the old floor and the referee reads the
    unit at or below the bound.

    Which reading decides is platform dependent: on macOS arm64 the rule-off reference has the
    cell's events and the unit passes on it; on Linux x86-64 the reference's events differ
    (38 vs 41, CI of f05ae370) and the unit is decided on the dense run of its own flow
    (lower 0.9963, upper 0.9967 there), which the tool reports as 'inside_band' while some
    short lines hold fewer than 3 dense points. Either way no reading may exceed the bound."""
    import next_defaults as nd
    import output_rule_referee as F
    unit = "circuits/switching/isolated/llc_half_bridge_zvs.yaml"
    rt = nd.profile_kwargs("dsed")["output_rtol"]          # the rtol the referee's cell runs at
    r = _no_dt(v1_reader.load(ROOT / "benchmarks" / unit), output_rtol=rt)
    L = np.diff(np.asarray(r.times))
    old = 64 * np.finfo(float).eps
    assert not np.any(np.abs(L - old) <= 1e-3 * old)
    rec = F.check(unit)
    assert rec["comparable"] and rec["verdict"] in ("pass", "inside_band"), rec
    readings = [rec.get(k) for k in ("ratio", "ratio_dense_lower", "ratio_dense_upper")]
    readings = [v for v in readings if v is not None]
    assert readings and max(readings) <= 1.0, rec


def test_f8_the_referee_fails_a_line_it_cannot_read():
    """The referee reads every stored line at reference instants inside it: a line with no
    instant inside, or a NaN, is a harness failure (session 6: the dense flow shared the
    clamp's 11 samples and read 0 inside the violating line)."""
    import output_rule_referee as F
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 1.0])
    with pytest.raises(F.RefereeError, match="without a reference instant"):
        F.lines_ratio(t, y, np.array([0.5]), np.array([0.5]), 1e-3)
    with pytest.raises(F.RefereeError, match="NaN"):
        F.lines_ratio(t, np.array([0.0, np.nan, 1.0]), np.array([0.5, 1.5]), np.array([0.5, 1.0]), 1e-3)
    r, at = F.lines_ratio(t, y, np.array([0.5, 1.5]), np.array([0.5, 1.0 + 2e-3]), 1e-3)
    assert r == pytest.approx(2.0) and at == 1.5
    # session 9: a settle window is per projected event; reading nothing is not a pass
    w = np.array([[1.0, 1.6]])
    r, at = F.lines_ratio(t, y, np.array([0.5, 1.5]), np.array([0.5, 1.0 + 2e-3]), 1e-3,
                          events=np.array([1.0]), windows=w)
    assert r == pytest.approx(0.0) and at == 0.5     # the instant inside the window is read apart
    with pytest.raises(F.RefereeError, match="no reference instant read"):
        F.lines_ratio(t, y, np.array([1.5]), np.array([1.0]), 1e-3, events=np.array([0.0, 1.0]),
                      windows=np.array([[0.0, 1.0], [1.0, 2.0]]))


def test_the_referee_reads_the_chord_beside_the_raw_line():
    """cl_buck_pi read 1.082 x on a 0.09 V/ps ramp where the flow's chord, from the stored
    samples themselves, is 0.989 x: the rule-off reference is another run, ~1e-16 s apart, and
    line - reference adds that offset times the slope. The chord of the reference between the
    line's instants does not see it (y = t^2 against a shifted reference: 1/4 whatever the
    shift), but it is blind to the stored values, so a pass needs both readings."""
    import output_rule_referee as F
    t = np.array([0.0, 1.0])
    tg = np.linspace(0.0, 1.0, 101)[1:-1]
    acc = F._Lines(t)
    acc.add(t, t**2, tg, (tg + 1e-3) ** 2, 0.1)
    r, at = acc.result()
    assert r == pytest.approx(2.48999, rel=1e-6) and at == 0.5     # raw: moved by the offset
    assert acc.cu == pytest.approx(2.5, rel=1e-9) and acc.elo == pytest.approx(2.5, rel=1e-9)
    assert acc.mm == pytest.approx(0.02001, rel=1e-6) and acc.n_raw == 0
    # stored samples 3 tol off a linear flow: the chord reads 0, the raw line 3 -> not a pass
    acc = F._Lines(t)
    acc.add(t, 2 * t + 1 + 0.3, tg, 2 * tg + 1, 0.1)
    r, _ = acc.result()
    assert r == pytest.approx(3.0) and acc.cu < 1e-9 and acc.mm == pytest.approx(3.0)
    assert F._verdict(r, acc.cu, acc.elo) == "inside_band"
    assert F._verdict(0.99, 0.98, 0.97) == "pass"
    assert F._verdict(1.08, 0.99, 0.99) == "inside_band"
    assert F._verdict(1.2, 1.1, 1.05) == "fail"
    assert F._verdict(1.2, None, 1.2) == "fail" and F._verdict(0.9, None, 0.9) == "pass"
    # an exponential: the chord's band brackets the flow's chord at the read instants
    lam, d = 3.0, 1e-3
    acc = F._Lines(t)
    acc.add(t, np.exp(lam * t), tg, np.exp(lam * (tg + d)), 1.0)
    true = np.abs(np.exp(lam * (tg + d)) - (np.exp(lam * d) + (np.exp(lam * (1 + d)) - np.exp(lam * d)) * tg)).max()
    acc.result()
    assert acc.elo <= true <= acc.cu and acc.cu - acc.elo < 1e-3, (acc.elo, true, acc.cu)


def test_f8_ten_bridges_rows_at_rounding_do_not_cut_the_samples():
    """D-2 (session 7): ten paralleled bridges capped EVERY interval (409 600 samples in
    0.1 ms): a 1.5e11 /s mode carrying the state's own rounding (1e-13 in modal units) on a
    node behind 1/g_off read 7.6e-5 V against a 4e-9 tolerance, above the old floor
    Σ|P||z| (3.4e-13, P after its cancellation). The floor is now ε·Σ|terms| of the recovery
    (|O||V||z|); the rows it certifies are counted, never silent."""
    from test_exact_route import _paralleled_bridges
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_paralleled_bridges(10), t_end=1e-4, engine="exact", output_rtol=1e-5)
    og = r.diagnostics["output_grid"]
    assert og["n_output_capped"] == 0 and og["output_budget_t"] is None
    assert len(r.times) < 3000          # 926 at session 7
    assert og["n_output_floored"] > 0
    assert og["output_floor_max"] > 0.0
    fc = np.asarray(og["output_floor_by_column"])
    assert fc.shape == (np.asarray(r.states).shape[1],)
    assert fc.max() == og["output_floor_max"]


def test_f8_a_balanced_neutral_does_not_spend_the_budget():
    """D-3 (session 7): three_phase_balanced_rl_load spent the whole 2e6-sample budget by
    4.53 ms (8 038 samples before 075feac9's per-row floor; 5 153 rule-free)."""
    case = v1_reader.load(ROOT / "benchmarks" / "circuits/three_phase/three_phase_balanced_rl_load.yaml")
    r = _no_dt(case, output_rtol=1e-5)
    og = r.diagnostics["output_grid"]
    assert og["output_budget_t"] is None and og["n_output_capped"] == 0
    assert len(r.times) < 12_000        # 5 290 at session 7


def test_fx7_a_jump_of_an_output_is_stored_on_both_sides():
    """F-X-7 (release): with the rule on, the bus v(p) - v(n) of the three-phase overlap
    bridge (branch form) read by plain interpolation of ``res.times`` at 4001 instants was
    34.18 V off of a 173 V range at t = 0.12 ms (39.56 V on the release tip), 22.36 V with
    output_rtol 1e-7, 0.0107 V with the rule off (truth: pwl + restart + split at dt 1e-7,
    itself good to ~6e-3 V). Cause: the sample stored at an event is its LEFT limit; the
    bus jumps 132.6 -> 173.1 V at the commutation and the rule's next sample was 4 us away
    (rule off, a fast sample 1e-10 s after the event hid the ramp). Read two-sided
    (``with_right_limits``) the same run was 0.0107 V: the chord bound held, the stored
    trace did not show the jump. Under the rule the solution 2 ps after such an event is
    now a stored sample."""
    from tests.oracles import lcp_pulsim_bridge as B

    def run(**kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return p.simulate(B.FAMILIES["bridge3_overlap"].builder(0.0, form="branch"), t_end=0.02, **kw)

    def bus(x):
        return np.asarray(x.v("p")) - np.asarray(x.v("n"))
    q = run(engine="pwl", dt=1e-7, discontinuity_restart=True, enable_substep_state_correction=True)
    off = run(engine="exact")
    tg = np.linspace(0.0, 0.02, 4001)
    bq = np.interp(tg, q.times, bus(q))
    assert np.abs(np.interp(tg, off.times, bus(off)) - bq).max() <= 3e-2          # 0.0107
    t_off, ev = np.asarray(off.times), np.asarray(off.event_times)
    # not next to a jump (the rule moves an event by picoseconds: 2.2e-12 s at 15 ms)
    away = np.abs(t_off[:, None] - ev[None, :]).min(axis=1) > 1e-9
    for rt in (1e-5, 1e-7):
        r = run(engine="exact", output_rtol=rt)
        np.testing.assert_allclose(r.event_times, ev, rtol=0, atol=1e-10)
        # every commutation: a sample at the event and one 2 ps later
        t = np.asarray(r.times)
        k = np.searchsorted(t, np.asarray(r.event_times))
        assert np.all(t[k] == r.event_times) and np.all(t[k + 1] - t[k] < 1e-11)
        assert np.abs(np.interp(tg, t, bus(r)) - bq).max() <= 3e-2             # was 34.18 / 22.36
        # the promise, per stored column, against the engine's own exact samples (the rule-off
        # run's instants): worst 0.9971 of a tolerance at 1e-5, 0.44 at 1e-7. (The bus is a
        # difference of two columns: its bound is the sum of theirs.)
        og = r.diagnostics["output_grid"]
        assert not og["n_output_capped"] and not og["n_output_unbounded"] and og["output_budget_t"] is None
        X, Xo = np.asarray(r.states), np.asarray(off.states)
        for j in range(X.shape[1]):
            rng = max(float(np.ptp(Xo[:, j])), 1e-3 * float(np.abs(Xo[:, j]).max()))
            tol = max(rt * rng, 1e-9, float(og["output_floor_by_column"][j]))
            e = np.abs(np.interp(t_off[away], t, X[:, j]) - Xo[away, j])
            assert e.max() <= 1.001 * tol, (rt, j, e.max(), tol)


@pytest.mark.parametrize("form", ["branch", "conductance"])
def test_fx7_line_currents_and_bus_are_within_the_promise_on_the_event_limit_view(form):
    """F-X-7's parked bridge test under the rule (output_rtol 1e-5, the next-defaults value),
    judged on what the rule promises. Its 2e-5 A on the line currents is the rule-off run's
    band (3.8e-6 A from the truth); the rule adds up to output_rtol * range (2e-4 A on a
    20 A peak-to-peak current): read 8.29e-5 A (branch) / 1.65e-4 A (conductance). The bus is a
    difference of two stored columns, bounded by the sum of their two bounds (2e-3 V) on top of
    the rule-off run's 8.5e-3 V from the truth (pwl itself moves 6.3e-3 V from dt 2e-7): 1e-2 V.
    Read: 8.5e-3 V.
    The run's full range is used: the promise's range so far is never larger."""
    from tests.oracles import lcp_pulsim_bridge as B

    def run(**kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return p.simulate(B.FAMILIES["bridge3_overlap"].builder(0.0, form=form), t_end=0.02, **kw)
    rt = 1e-5
    q = run(engine="pwl", dt=1e-7, discontinuity_restart=True, enable_substep_state_correction=True)
    r = run(engine="exact", output_rtol=rt)
    og = r.diagnostics["output_grid"]
    assert not og["n_output_capped"] and not og["n_output_unbounded"] and og["output_budget_t"] is None
    v = p.with_event_limits(r)
    tg = np.linspace(0.0, 0.02, 4001)

    def at(x, y):
        return np.interp(tg, x.times, np.asarray(y))
    vp, vn = np.asarray(v.v("p")), np.asarray(v.v("n"))
    bus_tol = 1e-2 + rt * (np.ptp(vp) + np.ptp(vn))
    assert np.abs(at(v, vp - vn) - at(q, np.asarray(q.v("p")) - np.asarray(q.v("n")))).max() <= bus_tol
    for ph in "abc":
        iv = np.asarray(v.i("L" + ph))
        e = np.abs(at(v, iv) - at(q, q.i("L" + ph))).max()
        assert e <= 2e-5 + rt * np.ptp(iv), (ph, e)


@pytest.mark.parametrize("form", ["branch", "conductance"])
def test_fx7_boost_dcm_recovery_voltage_under_the_rule(form):
    """F-X-7's parked boost test: under the rule V_R at a DCM turn-off read 27.87 V where
    V_out - V_in is 33.50 V. The test called the private ``_diode_turn_offs`` without
    ``interpolable``, the flag ``device_loss_summary`` sets when the rule held (the step line
    from the right limit is then within the rule): with it every turn-off reads 33.49 V."""
    from pulsim import _diode_state
    from pulsim.losses import _diode_turn_offs, _rule_held
    from tests.test_diode_state_reconstruction import _boost

    b, pwm, _ = _boost(500.0, 0.0, form)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 3e-3, switch_fn=pwm, engine="exact", output_rtol=1e-5)
    held = _rule_held(r.diagnostics["output_grid"])
    assert held
    bid = next(c["branch_id"] for c in b.components() if c["name"] == "D1")
    tr = _diode_state.diode_state_traces(b, r, switch_fn=pwm)[bid]
    t = np.asarray(r.times)
    offs = [o for o in _diode_turn_offs(tr, t, interpolable=held) if o["t"] > 2e-3]
    assert len(offs) >= 90
    v_out = np.asarray(r.v("out"))
    for o in offs:
        assert o["V_R"] == pytest.approx(float(np.interp(o["t"], t, v_out)) - 12.0, rel=0.01), o


def test_f9_a_stateless_circuit_runs_under_the_rule():
    """The projection record's time scale on a circuit with no state (a sine into a
    resistor and two diodes) segfaulted in an eigensolve of the empty A."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "in", "gnd", v_dc=0.0, v_amplitude=5.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("R1", "in", "out", 100.0)
    b.add_diode("Dp", "out", "gnd", 200.0, 1e-6)
    b.add_diode("Dn", "gnd", "out", 200.0, 1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.02, engine="exact", output_rtol=1e-5)
    r_on = 1 / 200.0   # the conducting diode against R1: the clip is the divider at the peak
    assert np.abs(np.asarray(r.v("out"))).max() == pytest.approx(5.0 * r_on / (100.0 + r_on), rel=0.05)


def test_f9_every_projection_of_the_parasitic_cluster_is_recorded():
    """Session 9 (the projection record): under the rule each event's projection of the
    parasitic cluster is recorded in diagnostics['output_grid'] -- the count, per stored
    column the largest projected amplitude, the records. diode_half_wave_rl_load: at the
    turn-off 10.0999172 ms the mpmath truth (benchmarks/tools/exact_truth.py,
    .scratch/f10/hw_truth.py) reads V(out) = -0.3138475 V just after the event, settling to
    -6.28e-6 V through a ~1 ns mode: amplitude 0.313841 V. The rule-off run carries no record."""
    case = v1_reader.load(ROOT / "benchmarks" / "circuits/diodes/diode_half_wave_rl_load.yaml")
    r = _no_dt(case, output_rtol=1e-5)
    og = r.diagnostics["output_grid"]
    recs = [q for q in og["projections"] if abs(q["t"] - 10.0999172e-3) < 1e-9]
    assert og["n_projections"] >= len(og["projections"]) >= 1 and len(recs) == 1, og["projections"][:6]
    q = recs[0]
    st, vout = np.asarray(r.states), np.asarray(v1_reader.observable(r, "V(out)"))
    j = [k for k in range(st.shape[1]) if np.array_equal(st[:, k], vout)]
    assert len(j) == 1
    pm = np.asarray(og["projection_max_by_column"])
    assert pm[j[0]] == pytest.approx(0.313841, rel=2e-4)  # V(out)'s projected amplitude
    assert q["amplitude"] == pytest.approx(pm.max()) and q["amplitude"] >= pm[j[0]]
    # the OFF mode's one state: L1 / (R1 + 1/g_off), read from the sine-augmented mode's eigenvalues
    assert q["tau"] == pytest.approx(1e-3 / (10.0 + 1e6), rel=1e-9)
    off = _no_dt(case, output_rtol=0)   # release: the rule is the default; 0 = off
    assert "output_grid" not in (off.diagnostics or {})


def test_fy3_a_window_max_inside_one_exact_step_is_the_trajectory_peak():
    """F-Y-3: the in-loop recorder on the exact engine read a window's min / max at the
    step ends only (19.836 V against 19.898 V on the release's buck). Under the rule the
    closed form gives the interior extremes. Series RLC from rest, step 10 V, 1 us exact
    steps (dt_max / 10, no gate): v_C peaks at t_p = pi/w_d with 10 (1 + exp(-zeta pi / sqrt(1 - zeta^2)))."""
    import math
    R, L, C, V = 2.0, 1e-3, 1e-6, 10.0
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", V)
    b.add_resistor("R", "in", "a", R)
    b.add_inductor("L", "a", "c", L)
    b.add_capacitor("C", "c", "gnd", C)
    w0 = 1 / math.sqrt(L * C)
    z = R / 2 * math.sqrt(C / L)
    wd = w0 * math.sqrt(1 - z * z)
    tp = math.pi / wd
    peak = V * (1 + math.exp(-z * math.pi / math.sqrt(1 - z * z)))
    vmin2 = V * (1 - math.exp(-2 * z * math.pi / math.sqrt(1 - z * z)))   # the trough at 2 t_p
    t_end = 2.5 * tp
    rec = [p.Recorder("r", ["v(c)"], windows=[(0.0, t_end)])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        on = p.simulate(b, t_end, engine="exact", output_rtol=1e-5, recorders=rec)
        off = p.simulate(b, t_end, engine="exact", recorders=rec, output_rtol=0)   # release: 0 = off
    w = {k: float(np.asarray(v)[0]) for k, v in on.recorded["r"].windows["v(c)"].items()}
    assert w["max"] == pytest.approx(peak, rel=1e-9)       # the step ends miss it by ~1e-3 V
    assert w["t_max"] == pytest.approx(tp, rel=1e-6)
    assert w["min"] == pytest.approx(0.0, abs=1e-9)        # from rest: the start
    cf = on.recorder_feed["closed_form"]
    assert cf["n_extrema_closed"] >= 1 and cf["n_extrema_ends"] == 0, cf
    # the rule off counts nothing; its maximum never exceeds the trajectory's peak. Without
    # dt a diode-free run takes each step's exact extremum, so it can EQUAL the peak: the
    # bound carries 1e-12 relative for libm (it read 1 ulp above on Linux and Windows).
    wo = {k: float(np.asarray(v)[0]) for k, v in off.recorded["r"].windows["v(c)"].items()}
    assert "n_extrema_closed" not in off.recorder_feed["closed_form"]
    assert wo["max"] <= peak * (1 + 1e-12) and vmin2 > 0


def test_f_r_1_the_referee_keeps_one_window_not_the_chain(monkeypatch):
    """F-R-1 (rehearsal on cbdce080): the referee kept every window of its rule-off reference
    (+25 MB per 30 us window; lc_low_pass_sine 8.1 GB, the machine froze). It now reads each
    window once the next is known and releases it: the traced peak stays a few windows
    whatever their number (diode_half_wave_rl_load, 13 windows of <= 21 MB: 300 MB before,
    104 MB after). tracemalloc sees numpy's buffers on every platform (no ``resource``).
    F-R-6 (update-3.0-follow-ups 9.11): the peak had come back to 178.8 MB against 8 x 20.8 MB
    (sum of the windows 181 MB). It was not the chain: each window's seam copies and alignment
    arrays stayed alive through the read of the window before it. Released before that read,
    the peak is 149.2 MB (macOS, 2026-12-11)."""
    import tracemalloc

    import next_defaults_rehearsal as R
    import output_rule_referee as F

    import differential_runner as dr
    unit = "circuits/diodes/diode_half_wave_rl_load.yaml"
    warnings.simplefilter("ignore")
    case = v1_reader.load(R.ROOT / unit)
    cols = dr.observables_of(case)
    kind, res, _, _, info = R.run_cell(case, R.RULE_CELL)
    assert kind == "ran"
    sizes, orig = [], p.simulate

    def spy(*a, **k):
        g = orig(*a, **k)
        sizes.append(np.asarray(g.states).nbytes + np.asarray(g.times).nbytes)
        return g
    monkeypatch.setattr(p, "simulate", spy)
    tracemalloc.start()
    try:
        fr = F.referee(case, res, info, cols, R._rule_rtol(res), R.RULE_CELL)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert fr["comparable"] and fr["n_windows"] == len(sizes) >= 10, fr
    # the verdict on this line with every stored column read (the reference built under the
    # cell's builder form; 0.96737 was read with the columns hidden). Measured on CI at 7616cf79:
    # macOS 0.9955495667041186, Linux 0.9955495496565577, Windows 0.9955495498565944 (spread
    # 1.7e-8 relative: the reference windows' last bits); rel 1e-7 holds all three with margin 6
    assert fr["ratio"] == pytest.approx(0.9955495667041186, rel=1e-7)
    assert fr["ratio"] < 1.0
    assert peak < 8 * max(sizes), (peak, max(sizes), sum(sizes))


def test_f_r_2_a_window_runs_straight_through_an_event_and_its_transient():
    """F-R-2 (cl_buck_pi 4e4 x): the window plan skipped the sub-ps lines after a DCM turn-off
    when picking the dt and ended a window ON the event, so the coarse rule-off reference stored
    the settled switch node (5.02 V) where the rule run resolves its ~20 ps ramp. The fine lines
    now set the dt of a window that starts LEAD instants before the event (inside the smooth
    line before it) and runs TAIL x its span past the last fine line; memory stays bounded."""
    import output_rule_referee as F
    te = 1e-3
    fast = te + 2e-12 + 0.27e-12 * np.arange(1, 900)
    t = np.unique(np.r_[np.linspace(0, te, 11), te + 4e-19, te + 2e-12, fast,
                        np.linspace(te + 3e-10, 2e-3, 11)[1:]])
    w = F._windows(t, float(t[-1]), np.array([te]))
    ends, dts = np.array([e for e, _ in w]), np.array([d for _, d in w])
    k = int(np.searchsorted(ends, te))            # the window holding the event
    assert te - 1e-9 < ends[k - 1] < te - 1e-11    # starts in the smooth line before, not on te
    assert dts[k] <= 0.27e-12 / F.K * (1 + 1e-9)   # the fine lines set its dt
    assert ends[k] >= fast[-1] + 0.99 * F.TAIL * (fast[-1] - te)   # past the fast transient
    assert (ends[k] - ends[k - 1]) / dts[k] <= (1 + F.TAIL) * F.WINDOW_POINTS
    assert dts[k + 1] > 1e3 * dts[k]                # coarse again away from the event


def test_f_r_2_the_closed_loop_buck_is_judged_on_every_column_against_a_fine_reference():
    """F-R-2: cl_buck_pi's referee read 0.50 (11 reference columns against the cell's 13: no
    stored column read), then 4.4e4 x (a coarse reference holding the DCM switch node settled).
    Every stored column is now read; the post-event transient is judged against a fine reference
    run straight through the event, translated onto the cell's event instants (an uninterrupted
    fine rule-off run reads 0.98 at the worst event). The cell's first line after an event is
    reported apart: it read ~59 x the promise on the switch node at a fixed 2 ps; the rule now
    places it (<= 2 ps), so a cut first line is sub-ps and counted in ``n_lines_at_event``."""
    import tracemalloc

    import next_defaults as nd
    import output_rule_referee as F

    unit = "circuits/closed_loop/cl_buck_pi.yaml"
    warnings.simplefilter("ignore")
    tracemalloc.start()
    try:
        fr = F.check(unit)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert fr["comparable"], fr
    # 11 under the decided defaults (conductance form); the branch form adds I(S1), I(D1): 13
    assert fr["n_columns"] == (13 if nd.BUILDER else 11) and fr["ratio_stored_columns"] is not None
    assert 0.8 < fr["ratio"] < 1.3, fr["ratio"]                 # measured 1.0818 (not 4.4e4)
    pf = fr["not_in_ratio"]["post_event_first_line"]
    # 1491 events: the 2 ps lines the rule left uncut are read apart (999 measured, 1.5e-5),
    # the cut ones are sub-ps lines counted at the event (1804 measured): every event counted
    assert 0 < pf["n"] < 1491 and pf["ratio"] < 1.3, pf
    assert fr["not_in_ratio"]["n_lines_at_event"] >= 1491 - pf["n"]
    assert peak < 600e6, peak                                   # one window in memory (~276 MB RSS)
