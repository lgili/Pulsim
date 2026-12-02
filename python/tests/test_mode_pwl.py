"""add-complementarity-mode-selection on the fixed engine (tasks 4.2, 4b.3, 6.3, 6.4).

'shadow' poses the LCP of each decision site's diode k-port beside the settle (numbers unchanged);
'lcp' lets it decide (the settle never runs: its rounds and mask cycles stay 0); the default guard
re-decides a settle that ends in a mode violating a diode's law. References: trbdf2 at rtol 1e-10
(the dsed lcp test list, test_mode_lcp.py) and the default run at the same dt where the settle is
right (DECISIONS F1-F3). The bridges compare p - n: their DC side floats.
"""
import warnings

import numpy as np
import pytest

import pulsim as p
from tests.oracles import lcp_pulsim_bridge as B

T = 1e-5
GON, GOFF = 1e3, 1e-9
RESTART = {"discontinuity_restart": True}
SPLIT = {"discontinuity_restart": True, "enable_substep_state_correction": True}
CONFIGS = [{}, RESTART, SPLIT]


# Measured under the event split (probes/pwl_shadow_survey.out, pwl+split, err_lcp against
# trbdf2 rtol 1e-10): DCM buck +9.06e-7, L family +8.2e-7 ... +1.02e-6, boost 50 / 500 Ohm
# -2.29e-6 / -7.32e-6, bridges V_f = 0 / 0.7 / three-phase +4.60e-7 / +4.33e-7 / +4.34e-10 V.
# Bounds: the measured value with headroom, not a rounding.
DCM_TOL, LD_TOL, B50_TOL, B500_TOL = 2e-6, 2e-6, 5e-6, 1.5e-5
BR0_TOL, BR07_TOL, BR3_TOL = 1e-6, 1e-6, 1e-9


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _buck(L=100e-6, vth=0.0, phase=0.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", GON, GOFF)
    b.add_diode("D1", "gnd", "sw", GON, GOFF, vth)
    b.add_inductor("L", "sw", "vout", L)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("R", "vout", "gnd", 50.0)
    return b, p.make_pwm_switch_fn(1 / T, 0.3, b.switch_index_of("S"), b.graph.num_switches, phase)


def _boost(R, vth=0.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 100e-6)
    b.add_switch("S", "sw", "gnd", GON, GOFF)
    b.add_diode("D1", "sw", "out", GON, GOFF, vth)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("R", "out", "gnd", R)
    return b, p.make_pwm_switch_fn(1 / T, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)


def _sim(b, t_end, dt, fn=None, guard=True, **kw):
    if fn is not None:
        kw["switch_fn"] = fn
    p._PWL_MODE_GUARD = guard
    try:
        return p.simulate(b, t_end=t_end, dt=dt, engine="pwl", **kw)
    finally:
        p._PWL_MODE_GUARD = True


def _end(r, node):
    if "-" in node:
        a, c = node.split("-")
        return float(np.asarray(r.v(a))[-1] - np.asarray(r.v(c))[-1])
    return float(np.asarray(r.v(node))[-1])


def _same(a, b):
    return (np.array_equal(np.asarray(a.times), np.asarray(b.times))
            and np.array_equal(np.asarray(a.states), np.asarray(b.states)))


@pytest.mark.parametrize("kw", CONFIGS, ids=["pwl", "restart", "split"])
def test_shadow_is_bit_identical_and_poses_an_lcp_at_every_site(kw):
    b, fn = _buck(phase=0.37 * T / 200)          # gate edges off the grid: the split runs
    r0 = _sim(b, 40 * T, T / 200, fn, guard=False, **kw)
    r1 = _sim(b, 40 * T, T / 200, fn, guard=False, mode_selection="shadow", **kw)
    assert _same(r0, r1)
    ms = r1.diagnostics["mode_shadow"]
    sites = ms["sites"]
    assert ms["events"] == sum(sites.values()) > 0
    if kw:
        assert sites["restart"] > 0                 # the restart stages are sites too
    if kw is SPLIT:
        assert sites["substep"] > 0
    assert ms["errors"] == 0
    if kw is RESTART:
        # The restart step cut at a located turn-off (n_restart_cuts) starts its rest
        # ON the crossing, where both modes hold (i_D = 0 = v_D): the LCP may take the
        # other one. Each such site is degenerate (both consistent, LCP violation at
        # round-off: 7 of them, <= 3.2e-11, measured); any other disagreement is not.
        assert r1.counters["n_restart_cuts"] > 0
        for d in ms["disagreements"]:
            assert d["settle_consistent"] == d["lcp_consistent"] == 1, d
            assert d["settle_violation"] == 0.0 and d["lcp_violation"] < 1e-9, d
    else:
        assert ms["disagreements"] == []             # DCM buck: the settle and the LCP agree


def _perturbed(fam, k):
    """The family's circuit with C and R moved by k units in the last place."""
    f = B.FAMILIES[fam]
    parts = []
    for kind, *a in f.parts:
        if kind in ("C", "R") and k:
            a = list(a)
            a[3] = float(np.nextafter(a[3], np.inf) if k > 0 else np.nextafter(a[3], -np.inf))
            for _ in range(abs(k) - 1):
                a[3] = float(np.nextafter(a[3], np.inf if k > 0 else -np.inf))
        parts.append((kind, *a))
    return B.Family(fam, parts, f.run).builder(0.0)


@pytest.mark.parametrize("mode", [None, "lcp"], ids=["default", "lcp"])
@pytest.mark.parametrize("fam", ["bridge1_vf0", "bridge1_vf07", "bridge3_cfilter"])
def test_rounding_fuzz_gives_one_mode_sequence(fam, mode):
    """20 last-bit perturbations of the circuit (C and R +-1..10 ulp) give one waveform and one
    diode mode sequence, up to ties: on the single-phase bridges a few samples (<= 6 of 4001, from
    t = 5.11 ms) label a diode differently while every diode carries the leak current only
    (< 1e-7 A measured: g_off * 100 V) -- the LCP and the settle both see a tie there (the survey's
    'both' disagreements). The waveform stays within rounding (2.7e-11 V measured)."""
    kw = {"mode_selection": mode} if mode else {}
    names = [d[1] for d in B.FAMILIES[fam].parts if d[0] == "D"]

    def run(k):
        r = _sim(_perturbed(fam, k), 0.04, 1e-5, **kw)
        return (np.asarray(r.switch_states).astype(np.int8),
                np.asarray(r.v("p")) - np.asarray(r.v("n")),
                np.max(np.abs([np.asarray(r.i(n)) for n in names]), axis=0))
    s0, w0, i0 = run(0)
    for k in [s * m for m in range(1, 11) for s in (1, -1)]:
        s, w, i = run(k)
        assert np.max(np.abs(w - w0)) <= 1e-9
        rows = np.where((s != s0).any(axis=1))[0]
        if fam == "bridge3_cfilter":
            assert rows.size == 0
        assert np.all(np.maximum(i[rows], i0[rows]) < 1e-6)


def _ulps(v, k):
    for _ in range(abs(k)):
        v = float(np.nextafter(v, np.inf if k > 0 else -np.inf))
    return v


@pytest.mark.parametrize("form", ["conductance", "branch"])
@pytest.mark.parametrize("mode", [{}, {"mode_selection": "auto"}], ids=["settle", "auto"])
@pytest.mark.parametrize("fam", ["bridge1_vf0", "bridge3_cfilter"])
def test_restart_rule_alone_last_bit_sweep_gives_one_bridge_voltage(fam, mode, form):
    """Under the restart rule alone a last-bit move of C, R or the source amplitude flipped two
    decisions at a located turn-off (the single-phase bridge moved 1.54e-5 V): piece 1's forcing
    counted its settle solves (2 or 3, itself decided by +-1e-14 V law voltages), and piece 2's
    backward-Euler re-take broke a second tie. The sweep must give one answer to round-off growth:
    one ulp of |p - n| per step over the run, n * eps * max|w| (8.9e-11 V; 2.5e-11 V measured).
    Under mode_selection='auto' the LCP turned off one diode of the pair or both at round-off and
    the cut located D2 alone or both (1.53e-5 V); now 2.3e-11 V, either device form. With
    branch-form diodes and the default selection the diode left ON at leak level holding the
    floating rail (+-1e-12 A) decided extra cuts, mask cycles and the re-take on its sign
    (4.55e-5 V, 5-8 cuts); it is now held inside the noise band (2.35e-11 V, 4 cuts)."""
    f = B.FAMILIES[fam]

    def run(kind, k):
        parts = [(kd, *a[:3], _ulps(a[3], k), *a[4:]) if kd == kind else (kd, *a) for kd, *a in f.parts]
        r = _sim(B.Family(f.name, parts, f.run).builder(0.0, form=form), 0.04, 1e-5, **RESTART, **mode)
        assert r.counters["restart_piece1_flips_kept"] == 0
        return np.asarray(r.v("p")) - np.asarray(r.v("n"))
    w0 = run(None, 0)
    bound = w0.size * np.finfo(float).eps * np.max(np.abs(w0))
    for kind in ("C", "R", "Vsin"):
        for k in (1, -1, 2, -2, 4, -4):
            assert np.max(np.abs(run(kind, k) - w0)) <= bound, (kind, k)


# ---- the dsed 'lcp' test list (task 6.2) on pwl; 6.4 hysteresis -----------------------------
def test_lcp_buck_at_rest_stays_at_zero():
    b, _ = _buck()
    r = _sim(b, 1e-6, 1e-8, lambda t: p.SwitchStateMask(b.graph.num_switches), mode_selection="lcp")
    assert abs(_end(r, "sw")) < 1e-9
    ms = r.diagnostics["mode_selection"]
    assert ms["lcp_count"] >= 1 and ms["settle_rounds_total"] == 0 and ms["mask_cycles"] == 0


def test_lcp_banded_dcm_buck_equals_the_default():
    """6.4: V_th = 1e-2 (a hysteresis band) — the LCP decides exactly as the settle."""
    b, fn = _buck(vth=1e-2)
    for kw in CONFIGS:
        r0 = _sim(b, 400 * T, T / 200, fn, **kw)
        r1 = _sim(b, 400 * T, T / 200, fn, mode_selection="lcp", **kw)
        assert np.max(np.abs(np.asarray(r0.states) - np.asarray(r1.states))) <= 1e-9
        assert r1.diagnostics["mode_selection"]["settle_rounds_total"] == 0


def test_lcp_hysteresis_half_wave_rectifier_on_pwl():
    """6.4: V_th = 0.5 V, V_f = 0: the LCP holds the diode OFF inside the band and releases it at
    V_th (25 releases in 0.04 s at dt = 1e-5); the run equals the default settle's."""
    def make():
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 50.0)
        b.add_diode("D", "in", "out", GON, GOFF, 0.5)
        b.add_resistor("R", "out", "gnd", 100.0)
        b.add_capacitor("C", "out", "gnd", 100e-6)
        return b
    r0 = p.simulate(make(), t_end=0.04, engine="pwl", dt=1e-5)
    r1 = p.simulate(make(), t_end=0.04, engine="pwl", dt=1e-5, mode_selection="lcp")
    ms = r1.diagnostics["mode_selection"]
    assert ms["hysteresis_released"] > 0 and ms["inconsistent"] == 0 and ms["errors"] == 0
    assert ms["settle_rounds_total"] == 0 and ms["mask_cycles"] == 0
    assert np.max(np.abs(np.asarray(r1.states) - np.asarray(r0.states))) <= 1e-9


# The dsed 'lcp' list (task 6.2) on pwl with the event split, at the converters' T/200 and the
# bridges' 10 us, against trbdf2 rtol 1e-10. On the converters 'lcp' is also bit-identical to the
# default run (the settle is right there: the survey found no disagreement).
def _l_buck(delta, sign):
    return lambda: _buck(L=100e-6 * (1 + sign * delta))


LCP_LIST = [
    ("dcm_buck", lambda: _buck(), 400 * T, T / 200, "vout", 9.100213085463578, DCM_TOL),
    ("boost_50", lambda: _boost(50.0), 400 * T, T / 200, "out", 23.80641899306707, B50_TOL),
    ("boost_500", lambda: _boost(500.0), 400 * T, T / 200, "out", 44.72166182694367, B500_TOL),
] + [(f"buck_L{'+' if s > 0 else '-'}{d:g}", _l_buck(d, s), 400 * T, T / 200, "vout", ref, LD_TOL)
     for (d, s), ref in {(1e-5, 1): 9.1001802163689, (1e-5, -1): 9.100245922918166,
                         (1e-4, 1): 9.099884756731521, (1e-4, -1): 9.10054142420285,
                         (1e-2, 1): 9.067580363866686, (1e-2, -1): 9.133251054852796}.items()]


@pytest.mark.parametrize("name,make,t_end,dt,node,ref,tol", LCP_LIST, ids=[c[0] for c in LCP_LIST])
def test_lcp_list_on_pwl(name, make, t_end, dt, node, ref, tol):
    b, fn = make()
    r0 = _sim(b, t_end, dt, fn, **SPLIT)
    r1 = _sim(b, t_end, dt, fn, mode_selection="lcp", **SPLIT)
    ms = r1.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] == 0 and ms["mask_cycles"] == 0 and ms["errors"] == 0
    assert ms["inconsistent"] == 0
    assert _same(r0, r1)
    assert abs(_end(r1, node) - ref) <= tol


BRIDGES = [("bridge1_vf0", "p-n", 95.17111663119155, BR0_TOL),
           ("bridge1_vf07", "p-n", 93.83805537707278, BR07_TOL),
           ("bridge3_cfilter", "p-n", 171.7878336075392, BR3_TOL)]


@pytest.mark.parametrize("fam,node,ref,tol", BRIDGES, ids=[c[0] for c in BRIDGES])
def test_lcp_bridges_on_pwl(fam, node, ref, tol):
    b = B.FAMILIES[fam].builder(0.0)
    r1 = _sim(b, 0.2, 1e-5, mode_selection="lcp", **SPLIT)
    ms = r1.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] == 0 and ms["mask_cycles"] == 0 and ms["errors"] == 0
    assert abs(_end(r1, node) - ref) <= tol


# ---- 4b.3: the default guard changes nothing where the settle is right -----------------------
@pytest.mark.parametrize("kw", CONFIGS, ids=["pwl", "restart", "split"])
def test_guard_leaves_consistent_runs_bit_identical(kw):
    b, fn = _buck()
    assert _same(_sim(b, 400 * T, T / 200, fn, guard=False, **kw),
                 _sim(b, 400 * T, T / 200, fn, **kw))
    b3 = B.FAMILIES["bridge3_cfilter"].builder(0.0)
    on = _sim(b3, 0.06, 1e-5, **kw)
    assert _same(_sim(B.FAMILIES["bridge3_cfilter"].builder(0.0), 0.06, 1e-5, guard=False, **kw), on)
    assert on.diagnostics["mode_guard"]["repairs"] == 0
    assert on.diagnostics["mode_guard"]["checks"] > 0          # the guard was evaluated


def test_guard_repairs_a_settle_left_in_a_wrong_mode():
    """The floating single-phase bridge (V_f = 0) ends two settles without a fixed point in a mode
    that violates D1's law (9.9e-7 V); the guard re-decides them. The waveform moves by 4.5e-13 V
    (the repaired steps carry ~0 current) and the end value is unchanged."""
    b = B.FAMILIES["bridge1_vf0"].builder(0.0)
    off = _sim(b, 0.2, 1e-5, guard=False)
    on = _sim(B.FAMILIES["bridge1_vf0"].builder(0.0), 0.2, 1e-5)
    g = on.diagnostics["mode_guard"]
    assert g["repairs"] >= 1 and len(list(off.event_iteration_breaches)) >= g["repairs"]
    assert all(v > 0 for v in g["repair_violations"])
    pn = lambda r: np.asarray(r.v("p")) - np.asarray(r.v("n"))  # noqa: E731
    assert np.max(np.abs(pn(on) - pn(off))) <= 1e-9


@pytest.mark.parametrize("kw", [{"discontinuity_restart": True}, SPLIT], ids=["restart", "split"])
def test_shadow_on_the_floating_bridge_compares_only_solved_settles(kw):
    """A restart stage entered with the previous stage's mask cycle never solves; the shadow skips
    it instead of judging an empty mode (review finding: it read past the mode vector)."""
    b = B.FAMILIES["bridge1_vf0"].builder(0.0)
    r0 = _sim(b, 0.2, 1e-5, guard=False, **kw)
    r1 = _sim(B.FAMILIES["bridge1_vf0"].builder(0.0), 0.2, 1e-5, guard=False,
              mode_selection="shadow", **kw)
    assert _same(r0, r1)
    dis = r1.diagnostics["mode_shadow"]["disagreements"]
    assert dis and all(len(d["settle_mode"]) == 4 for d in dis)


def test_lcp_with_frozen_modes_is_refused():
    b, fn = _buck()
    with pytest.raises(p.UnsupportedError) as e:
        _sim(b, 4 * T, T / 200, fn, mode_selection="lcp", max_event_iterations=0)
    assert e.value.engine == "pwl" and e.value.feature == "mode_selection"


def _floating_bridge_c():
    """A floating 325 V / 50 Hz bridge into 470 uF || 1 kOhm: the AC side {s, a, b} is an island
    bounded by the four OFF diodes between conduction windows."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "b", v_dc=0.0, v_amplitude=325.0, frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="b", dc_pos="p", dc_neg="gnd", V_th=0.0)
    b.add_capacitor("C", "p", "gnd", 470e-6)
    b.add_resistor("RL", "p", "gnd", 1000.0)
    return b


@pytest.mark.parametrize("dt", [1.25e-7, 6.25e-8])
def test_split_locates_a_lone_turn_on_on_a_floating_bridge_on_the_pair_sum(dt):
    """The split's first solve decides ONE of D1 / D3 ON (which one is the round-off of the
    island's common mode, ±1.7 mV at 325 V through Rs = 1 mOhm against g_off); its own voltage
    carries that round-off and its chord collapsed onto the step start, so the pair turned on one
    step late. locate_islands now refines it on the pair's sum (v_ab - v_p, the circuit's), as it
    does for the D2 / D4 pair that the first solve decides together.

    The half-wave symmetry makes each D1 / D3 window the mirror of the D2 / D4 window 10 ms
    before it, so their charge residuals (in - C dv - load, per 0.1 ms window) agree up to the
    locator's band. Each located turn-on is within 2 snap of its crossing (the chord's root
    within snap of the last trial, that root within snap of the crossing), so the two cuts differ
    by delta <= 4 snap = 4e-6 dt. A residual is a sum over the restart's pieces of (piece/2) x
    (the change of the current over it); moving the cut by delta moves each by at most
    delta * (dt * max|di/dt| + max|i|) (the slope over whole steps). Bound: that, doubled (CI
    rule: two resolutions): 1.0e-11 C (dt 1.25e-7), 5.0e-12 C (6.25e-8). Measured on 3812daf1:
    |diff| = 1.39e-8 C and 6.83e-9 C, > 1000 x the bound; with the fix <= 4e-15 C. A held-OFF row
    (an earlier attempt's cut left D1 at +1.68 mV in its pre-event solve) warns."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(_floating_bridge_c(), 0.06, engine="pwl", mode_selection="auto", dt=dt, **SPLIT)
        v = p.with_event_limits(r)
        t = np.asarray(v.times)
        i1, i2 = np.asarray(v.i("BR__D1")), np.asarray(v.i("BR__D2"))
        vp = np.asarray(v.v("p"))
    assert not [x for x in w if "held the diode" in str(x.message)]
    i_in = i1 + i2
    dq = 0.5 * (i_in[1:] + i_in[:-1]) * np.diff(t) - (
        0.5 * (vp[1:] + vp[:-1]) / 1000.0 * np.diff(t) + 470e-6 * np.diff(vp))
    win = np.floor(t[:-1] / 1e-4).astype(int)
    q = np.bincount(win, weights=dq)
    pk = float(np.abs(i_in).max())
    off = np.abs(i_in) <= 1e-7 * pk
    starts = sorted({int(k) for k in win[off[:-1] & ~off[1:]]} - {0})
    pair13 = [k for k in starts if i1[1:][win == k].max() > 1e-3 * pk]
    pair24 = [k for k in starts if i2[1:][win == k].max() > 1e-3 * pk]
    assert len(pair13) == 2 and len(pair24) == 3
    delta = 4 * 1e-6 * dt
    for k in pair13:
        m = (win == k) | (win == k - 100)
        full = m & (np.diff(t) >= 0.5 * dt)   # the slope over whole steps (a cut's rows share t)
        sens = dt * float(np.max(np.abs(np.diff(i_in)[full]) / np.diff(t)[full])) + float(np.abs(i_in[1:][m]).max())
        assert abs(q[k] - q[k - 100]) <= 2 * delta * sens, (k, q[k], q[k - 100])


def _two_floating_bridges(ofs, dt):
    """Two floating bridges on the one bus, the second source ofs*dt later: two diode islands."""
    b = _floating_bridge_c()
    b.add_sine_voltage_source("Vac2", "s2", "b2", v_dc=0.0, v_amplitude=325.0, frequency=50.0,
                              phase=-2 * np.pi * 50.0 * ofs * dt)
    b.add_resistor("Rs2", "s2", "a2", 1e-3)
    p.topology.add_bridge_rectifier(b, "BS", ac_a="a2", ac_b="b2", dc_pos="p", dc_neg="gnd", V_th=0.0)
    return b


def test_the_lone_turn_on_pair_sum_is_scoped_to_one_floating_island_and_no_injection():
    """The lone turn-on's pair sum and its KCL step act only when the circuit has exactly one
    floating diode island (every diode OFF) and nothing injects a current into a node row
    (`b_extra_fn`, device losses: the KCL step does not see it). With two floating bridges on
    one bus (bde430e0 applied it to both: the second bridge's turn-on then fell in the first
    one's restart window, located there on its own round-off voltage, and BS__D1 was stored OFF
    12 mV / 9.9 mV forward at offsets 0.3 / 2.0 dt; the 1 mV post-run check warned) the run is
    the pre-fix path bit for bit, which is what a zero `b_extra_fn` also selects. Measured on the
    scoped tip: BS__D1's largest OFF forward voltage 7.5e-8 V at offset 0.3 dt, far inside the
    check's 1 mV. A zero `b_extra_fn` on the single bridge leaves the late turn-on in place."""
    dt = 1.25e-7
    kw = dict(engine="pwl", mode_selection="auto", dt=dt, **SPLIT)

    def run(b, zero_injection, two=False):
        z = np.zeros(b.pool.state_size(b.graph))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = p.simulate(b, 0.06, b_extra_fn=(lambda t: z) if zero_injection else None, **kw)
            if two:   # each diode's post-run check runs on its first read (the cut rows too)
                p.with_event_limits(r).i("BS__D1")
            held = [str(x.message) for x in w if "held the diode" in str(x.message)]
            return np.asarray(r.times), np.asarray(r.states), held

    for ofs in (0.3, 2.0):
        t0, x0, held = run(_two_floating_bridges(ofs, dt), False, two=True)
        t1, x1, _ = run(_two_floating_bridges(ofs, dt), True)
        assert np.array_equal(t0, t1) and np.array_equal(x0, x1), ofs
        if ofs == 0.3:
            assert not [m for m in held if "BS__D1" in m]
    t0, x0, _ = run(_floating_bridge_c(), False)
    t1, x1, _ = run(_floating_bridge_c(), True)
    assert not (np.array_equal(t0, t1) and np.array_equal(x0, x1))
