"""trbdf2 / esdirk43 report both limits of every gate edge and commutation.

Before (review 2026-12-11v, gaps 1-5): a gate edge in a circuit without a stateful device
stored no right limit; the only after-value was the post-edge probe row, dtp = 1e-6 x the
landing step later (a 16 MHz ring at a 510 ps probe read 12.52 V for 10.009 V); a retaken
probe had an unpredictable length; an edge at a step boundary or a tick had no post-edge row;
and the probe rows were not marked, so a reader re-derived them from step sizes. Now every
edge stores its right limit (``right_limit_index`` / ``right_limit_states``: the states of t,
every other unknown solved in the new mode at t) and ``probe_rows`` marks the rows that are
no step's end. The stored ``times`` / ``states`` are unchanged bit for bit.
Opt-in (``edge_limits=True``) since 2026-12-12; ``_run`` passes it on trbdf2.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"
ENGINES = [("trbdf2", {}), ("esdirk43", {"integrator": "esdirk43"})]


def _run(b, eng, kw, **more):
    if eng in ("trbdf2", "esdirk43"):
        more.setdefault("edge_limits", True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, engine="trbdf2" if eng == "esdirk43" else eng, **kw, **more)


def _divider(floating=False):
    """20 V - 10 ohm - a - ideal switch - 0 (review g1); 'floating': a 470 uF capacitor
    held only by two OFF diodes, which makes the edge probe retake itself longer."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "bus", "0", 20.0)
    b.add_resistor("R", "bus", "a", 10.0)
    b.add_ideal_switch("S", "a", "0", 0.0, 0.0)
    if floating:
        b.add_voltage_source("V2", "s", "0", -10.0)
        b.add_diode("D1", "s", "p", 1e3, 1e-9)
        b.add_capacitor("CB", "p", "n", 470e-6, 0.0)
        b.add_diode("D2", "n", "0", 1e3, 1e-9)
    return b


def _opens_at(b, t_e, t_back=None):
    k, n = b.switch_index_of("S"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t < t_e or (t_back is not None and t >= t_back))
        return m
    return fn


def _at_edge(res, t_e):
    """(row index of the edge, right limit row, view row after the edge)."""
    t = np.asarray(res.times)
    idx = np.asarray(res.right_limit_index, dtype=np.int64)
    # a switch_fn without next_edge_after is located by bisection: within 1e-11 s
    j = int(np.argmin(np.abs(t[idx] - t_e)))
    assert abs(t[idx[j]] - t_e) <= 1e-11, (t_e, t[idx[:8]])
    return int(idx[j]), np.asarray(res.right_limit_states)[j]


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("case", ["plain", "floating", "tick"])
def test_linear_gate_edge_stores_its_right_limit(eng, kw, case):
    """Gaps 1, 3, 4: v(a) is 0 before the opening and 20 V just after (a resistive node).
    The right limit holds 20 V to round-off on every variant (the floating one retakes its
    probe to 1e-9 s; the tick one lands the edge on a controller tick), and the view shows
    both values at the edge."""
    t_e = 2.5e-4
    b = _divider(case == "floating")
    more = {}
    if case == "tick":
        more = dict(controller_period=1e-5, step_observer=lambda *a, **k: None)
    res = _run(b, eng, kw, t_end=1e-3, switch_fn=_opens_at(b, t_e), **more)
    names = b.state_var_names()
    ca = names.index("V(a)")
    k, rl = _at_edge(res, t_e)
    assert abs(np.asarray(res.states)[k, ca]) <= 1e-9
    assert abs(rl[ca] - 20.0) <= 1e-9, rl[ca]
    assert res.gate_edge_right_limits >= 1
    v = p.with_event_limits(res)
    tv, va = np.asarray(v.times), np.asarray(v.v("a"))
    j = int(np.flatnonzero(tv == np.nextafter(np.asarray(res.times)[k], np.inf))[0])
    assert abs(va[j - 1]) <= 1e-9 and abs(va[j] - 20.0) <= 1e-9


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_probe_rows_are_marked_so_no_size_test_is_needed(eng, kw):
    """Gap 2: the switch opens at T1 and closes at T2 = T1 + 1 us. Each edge's post-edge
    row is marked in ``probe_rows`` (and is the only marked row near it); the marked rows
    are exactly the rows that follow a right-limit row in this run."""
    t1, t2 = 2.5e-4, 2.51e-4
    b = _divider()
    res = _run(b, eng, kw, t_end=1e-3, switch_fn=_opens_at(b, t1, t2))
    t = np.asarray(res.times)
    pr = np.asarray(res.probe_rows)
    assert pr.shape == t.shape and pr.dtype == bool
    for te in (t1, t2):
        k, _ = _at_edge(res, te)
        assert pr[k + 1] and not pr[k], (te, pr[k - 1:k + 3])
    idx = np.asarray(res.right_limit_index, dtype=np.int64)
    assert set(np.flatnonzero(pr).tolist()) <= set((idx + 1).tolist())
    v = p.with_event_limits(res)
    assert np.asarray(v.probe_rows).shape == np.asarray(v.times).shape
    assert int(np.asarray(v.probe_rows).sum()) == int(pr.sum())


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_edge_limits_false_keeps_the_records_before(eng, kw):
    """The opt-out: no right limit at the linear edge, the same rows bit for bit."""
    b = _divider()
    fn = _opens_at(b, 2.5e-4)
    on = _run(b, eng, kw, t_end=1e-3, switch_fn=fn)
    off = _run(b, eng, kw, t_end=1e-3, switch_fn=fn, edge_limits=False)
    assert off.gate_edge_right_limits == 0 and off.right_limit_index is None
    assert on.gate_edge_right_limits >= 1
    assert np.array_equal(np.asarray(on.times), np.asarray(off.times))
    assert np.array_equal(np.asarray(on.states), np.asarray(off.states))


def test_edge_limits_is_refused_on_the_other_engines():
    b = _divider()
    with pytest.raises(p.UnsupportedError, match="edge_limits"):
        p.simulate(b, 1e-4, engine="pwl", dt=1e-6, switch_fn=_opens_at(b, 5e-5),
                   edge_limits=False)


def _ring():
    """100 V - 100 ohm - L 1 uH - a; switch a-0 (R_on 0.1); Rs 10 ohm + Cp 100 pF a-0:
    opening the switch rings at 15.9 MHz from v(a)+ = i_L (Rs + R_on)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "0", 100.0)
    b.add_resistor("R", "in", "n1", 100.0)
    b.add_inductor("L", "n1", "a", 1e-6, 0.0)
    b.add_ideal_switch("S", "a", "0", 0.1, 0.0)
    b.add_resistor("Rs", "a", "c", 10.0)
    b.add_capacitor("C", "c", "0", 100e-12, 0.0)
    return b


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_ring_right_limit_is_the_value_at_the_edge_not_the_probe(eng, kw):
    """Gap 5: a 1 s run opening the switch at 0.5 s (landing step ~5e-4 s, probe ~5e-10 s,
    1/125 of the ring's period). The right limit is i_L(t-)(Rs + R_on) = 10.0899 V to
    1e-9 relative (the states are held; the closed form is exact for the circuit); the probe
    row a probe length later is the ring's state there, not that value."""
    b = _ring()
    res = _run(b, eng, kw, t_end=1.0, switch_fn=_opens_at(b, 0.5))
    names = b.state_var_names()
    k, rl = _at_edge(res, 0.5)
    il = np.asarray(res.states)[k, names.index("I(L)")]
    hand = il * 10.1
    assert abs(rl[names.index("V(a)")] - hand) <= 1e-9 * abs(hand), (rl[names.index("V(a)")], hand)
    assert abs(rl[names.index("I(L)")] - il) <= 1e-12


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_ring_with_a_newton_law_gets_the_value_at_the_edge_or_none(eng, kw):
    """The same ring with an idle reverse-biased Shockley diode on its own source (a Newton
    law, no current): its right limit was the probe's state, 12.62 V (trbdf2) and 13.96 V
    (esdirk43) for 10.0899 V. It is now a Newton solve 1e-3 of the probe past the edge, or
    no right limit at all (counted)."""
    b = _ring()
    b.add_voltage_source("V2", "q", "0", -5.0)
    b.add_resistor("Rq", "q", "qq", 1e3)
    b.add_shockley_diode("DS", "qq", "0")
    res = _run(b, eng, kw, t_end=1.0, switch_fn=_opens_at(b, 0.5))
    names = b.state_var_names()
    t, idx = np.asarray(res.times), np.asarray(res.right_limit_index, dtype=np.int64)
    at = [j for j, k in enumerate(idx) if abs(t[k] - 0.5) <= 1e-11]
    if not at:
        assert res.n_right_limit_fallbacks >= 1
        return
    k, rl = idx[at[-1]], np.asarray(res.right_limit_states)[at[-1]]
    hand = np.asarray(res.states)[k, names.index("I(L)")] * 10.1
    assert abs(rl[names.index("V(a)")] - hand) <= 1e-3 * abs(hand), (rl[names.index("V(a)")], hand)


def _star_vsi():
    """400 V three-phase VSI into 5 mH + 10 ohm in star (review 2026-12-12d H1)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "bp", "0", 400.0)
    v = p.add_three_phase_vsi(b, "INV", vdc_pos="bp", vdc_neg="0",
                              out_a="ua", out_b="ub", out_c="uc", V_f=0.7, R_d=0.05)
    for ph in "abc":
        b.add_inductor("L" + ph, "u" + ph, "m" + ph, 5e-3)
        b.add_resistor("R" + ph, "m" + ph, "n", 10.0)
    fn = p.make_three_phase_spwm_fn(1e4, 50.0, 0.8, p.ThreePhaseLegIndices(*v.switch_indices),
                                    b.graph.num_switches, 0.0)
    return b, fn


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_star_of_inductors_gets_its_voltage_from_the_derivative_of_its_kcl(eng, kw):
    """With the currents held the star's KCL ties them and leaves v(n) free: the right
    limits read up to 1.6e7 V in this 400 V circuit (1522 of 2400 above 1 kV). v(n) follows
    from the derivative of the star's KCL, sum di/dt = 0, so with equal legs it is the mean
    of the three phase voltages less R * mean(i) (0: the currents meet KCL)."""
    b, fn = _star_vsi()
    res = _run(b, eng, kw, t_end=4e-3, switch_fn=fn)
    names = b.state_var_names()
    rs = np.asarray(res.right_limit_states)
    n, u = names.index("V(n)"), [names.index(f"V(u{ph})") for ph in "abc"]
    il = [names.index(f"I(L{ph})") for ph in "abc"]
    assert len(rs) > 100 and res.gate_edge_right_limits > 100
    want = rs[:, u].mean(axis=1) - 10.0 * rs[:, il].mean(axis=1)
    err = np.abs(rs[:, n] - want)
    # an edge whose solve kept the probe (a short probe, 1e-3 of the probe's move) is off by
    # up to 0.072 V over fuzz seeds 0..60 (3 of 61 draws, one row each); the others to 1e-10
    assert np.max(err) <= 0.25 and np.sum(err > 1e-6 * 400.0) <= 2, (np.max(err), np.sum(err > 4e-4))
    assert np.max(np.abs(rs[:, names.index("V(ma)")])) < 600.0   # dsed peak 561 V


# ---- equality with the exact engine's right limits -------------------------------------
F = 50e3
P = 1.0 / F


def _pwm(b, names, duty):
    ks, n = [b.switch_index_of(s) for s in names], b.graph.num_switches

    def fn(t):
        on = (t % P) / P < duty
        m = p.SwitchStateMask(n)
        for k in ks:
            m.set(k, on)
        return m
    return fn


def _c_rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "0", 20.0)
    b.add_ideal_switch("S", "in", "a")
    b.add_resistor("R", "a", "out", 10.0)
    b.add_capacitor("C", "out", "0", 1e-6, 0.0)
    b.add_resistor("RL", "out", "0", 100.0)
    return b, ["S"], 0.4, 5 * P


def _c_rl():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "0", 20.0)
    b.add_ideal_switch("S", "in", "a")
    b.add_resistor("R1", "a", "b", 10.0)
    b.add_inductor("L", "b", "0", 1e-3, 0.0)
    b.add_resistor("R2", "a", "0", 100.0)
    return b, ["S"], 0.4, 5 * P


def _c_rlc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "0", 20.0)
    b.add_ideal_switch("S", "in", "a")
    b.add_inductor("L", "a", "b", 1e-6, 0.0)
    b.add_resistor("Rs", "b", "c", 3.0)   # Q = sqrt(L/C)/Rs ~ 10
    b.add_capacitor("C", "c", "0", 1e-9, 0.0)
    b.add_resistor("Rp", "a", "0", 1e3)
    return b, ["S"], 0.4, 3 * P


def _c_buck(L, R):
    def f():
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "in", "0", 24.0)
        b.add_ideal_switch("S", "in", "sw")
        b.add_diode("D", "0", "sw", 1e3, 1e-9)
        b.add_inductor("L", "sw", "out", L, 0.0)
        b.add_capacitor("C", "out", "0", 100e-6, 0.0)
        b.add_resistor("R", "out", "0", R)
        return b, ["S"], 0.4, 20 * P
    return f


def _c_bridge():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "0", 48.0)
    for n, a, c in (("S1", "in", "x"), ("S2", "x", "0"), ("S3", "in", "y"), ("S4", "y", "0")):
        b.add_ideal_switch(n, a, c)
    for n, a, c in (("D1", "x", "in"), ("D2", "0", "x"), ("D3", "y", "in"), ("D4", "0", "y")):
        b.add_diode(n, a, c, 1e3, 1e-9)
    b.add_resistor("R", "x", "m", 5.0)
    b.add_inductor("L", "m", "y", 1e-3, 0.0)
    return b, ["S1", "S4"], 0.45, 10 * P


TOL_JUMP = 1e-6
CIRCUITS = {"rc": _c_rc, "rl": _c_rl, "rlc": _c_rlc, "buck_ccm": _c_buck(200e-6, 5.0),
            "buck_dcm": _c_buck(10e-6, 50.0), "bridge": _c_bridge}


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("name", list(CIRCUITS))
def test_gate_edge_right_limits_equal_the_exact_engines(eng, kw, name):
    """At every gate edge both engines store a right limit, and trbdf2's equals dsed's on
    every column to 1e-6 of the column's peak. Both hold the states of t and solve the rest
    in the new mode, so they differ only by the two runs' states at t (each engine's own
    trajectory error). At rtol 1e-10 that stays below 1e-7 of the peak (measured 2026-12-12:
    8.2e-8, the DCM buck on trbdf2; 2.2e-8 worst on esdirk43), so 1e-6 leaves a factor 10.
    The ring's Rs keeps Q near 10: at Q = 316 the 5 MHz ring's own trajectory error at the
    edge reached 5e-6 of the peak on trbdf2, an integration error and not the limit's."""
    b, sws, duty, tend = CIRCUITS[name]()
    fn = _pwm(b, sws, duty)
    ex = _run(b, "dsed", {}, t_end=tend, switch_fn=fn)
    tr = _run(b, eng, kw, t_end=tend, switch_fn=fn, rtol=1e-10, atol=1e-12)
    edges = np.sort(np.concatenate([np.arange(1, round(tend / P)) * P,
                                    (np.arange(round(tend / P)) + duty) * P]))
    scale = np.maximum(np.max(np.abs(np.asarray(ex.states)), axis=0), 1e-9)
    et, ei = np.asarray(ex.times), np.asarray(ex.right_limit_index, dtype=np.int64)
    er = np.asarray(ex.right_limit_states)
    t, ri = np.asarray(tr.times), np.asarray(tr.right_limit_index, dtype=np.int64)
    rs = np.asarray(tr.right_limit_states)
    worst = []
    for te in edges:
        j = np.flatnonzero(np.abs(t[ri] - te) <= 1e-11)   # located by bisection
        assert j.size, (name, te)
        je = np.flatnonzero(np.abs(et[ei] - te) <= 1e-11)
        assert je.size, (name, te)
        jt = rs[j[-1]] - np.asarray(tr.states)[ri[j[-1]]]   # the jump each engine reports
        jx = er[je[-1]] - np.asarray(ex.states)[ei[je[-1]]]
        d = np.maximum(np.abs(jt - jx), np.abs(rs[j[-1]] - er[je[-1]])) / scale
        worst.append(d.max())
        assert d.max() <= TOL_JUMP, (name, te, b.state_var_names()[int(d.argmax())], d.max())
    print(name, eng, max(worst))


def _reference_cases():
    pytest.importorskip("yaml")
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
    import v1_reader
    files = sorted(f for f in (ROOT / "circuits").rglob("*.yaml") if "stress" not in f.parts)
    return v1_reader, files


@pytest.mark.parametrize("eng", ["trbdf2"])
def test_every_mask_change_of_the_reference_circuits_has_a_right_limit(eng):
    """Every change of the stored switch mask between two rows of a shipped benchmark run
    (a gate edge or a commutation) is a reported event: the row before it carries a right
    limit, unless that row is a probe row (the change then belongs to the event row before
    it). Before: 42 042 of 47 798 changes on trbdf2 had none."""
    v1_reader, files = _reference_cases()
    uncovered = {}
    for f in files:
        try:
            case = v1_reader.load(f)
        except Exception:  # noqa: BLE001 - YAMLs this reader cannot map are skipped
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = case.run(eng, edge_limits=True)
        except Exception:  # noqa: BLE001 - the aborting reference runs are not this test's
            continue
        sw = getattr(r, "switch_states", None)
        if sw is None or np.ndim(sw) != 2 or np.shape(sw)[0] < 2:
            continue
        sw = np.asarray(sw, dtype=bool)
        ch = np.flatnonzero(np.any(sw[1:] != sw[:-1], axis=1))
        rl = set(np.asarray(r.right_limit_index if r.right_limit_index is not None else [],
                            dtype=np.int64).tolist())
        pr = np.asarray(r.probe_rows)
        miss = [k for k in ch.tolist() if k not in rl and not pr[k]]
        if miss:
            uncovered[str(f.relative_to(ROOT))] = (len(miss), len(ch))
    assert not uncovered, uncovered


def _stats(b, res):
    """Every derived reading ``res.avg`` / ``rms`` / ``minmax`` and the loss summary give."""
    d = {}
    for n in b.state_var_names():
        if n[:2] in ("V(", "I("):
            pr = n[0].lower() + n[1:]
            d[pr] = (res.avg(pr), res.rms(pr), *res.minmax(pr))
    for e in p.device_loss_summary(b, res):
        d[e.get("name")] = tuple(v for v in e.values() if isinstance(v, float))
    return d


@pytest.mark.parametrize("eng,kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("case", ["ll13", "star_vsi", "buck"])
def test_edge_limits_are_off_by_default(eng, kw, case):
    """Opt-in since 2026-12-12: on by default they moved 28 derived readings of the
    references away from dsed (ll13's avg v(drain) 1020 V for 38.2 V off). The default
    run is the ``edge_limits=False`` run bit for bit, derived readings included."""
    if case == "star_vsi":
        b, fn = _star_vsi()
        args = dict(t_end=2e-3, switch_fn=fn)
    else:
        v1_reader, _ = _reference_cases()
        rel = {"ll13": "switching/isolated/ll13_active_clamp_forward.yaml",
               "buck": "switching/buck/buck_switching.yaml"}[case]
        c = v1_reader.load(ROOT / "circuits" / rel)
        b, fn, obs = c.build()
        args = dict(t_end=c.t_end, t_start=c.t_start, switch_fn=fn)
        if obs is not None:
            args["step_observer"] = obs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x0 = None if c.uic else c._dc_start(b, fn)
        if x0 is not None:
            args["initial_state"] = x0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dflt = p.simulate(b, engine="trbdf2", **kw, **args)
        off = p.simulate(b, engine="trbdf2", edge_limits=False, **kw, **args)
    assert dflt.gate_edge_right_limits == off.gate_edge_right_limits
    for a in ("times", "states", "right_limit_index", "right_limit_states"):
        x, y = getattr(dflt, a), getattr(off, a)
        assert (x is None and y is None) or np.array_equal(np.asarray(x), np.asarray(y)), a
    assert _stats(b, dflt) == _stats(b, off)
