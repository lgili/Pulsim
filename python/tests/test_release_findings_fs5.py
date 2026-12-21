"""Finding F-S-5: the variable-step engine aborted on a half bridge whose
nonlinear output capacitances make a current-driven (zero-voltage) transition.

Case A of ``test_soft_switching_validation.py`` (feat/core-integration-14t),
copied here with its closed forms: 400 V bus, 10 A pulled out of the switch
node, C_oss(v) = C0 / (1 + v/V0)^m (C0 1 nF, V0 25 V, m 0.5) on each switch.
It ran at b9e46778; trbdf2 aborted at 1 us from be5454f3 and both integrators
at t = 0 from cedac36b (Newton at h_min). Notes:
openspec/changes/update-number-changing-release/fixes/f-s-5.md.
"""
from __future__ import annotations

import functools
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p
from pulsim.losses import device_loss_summary

mp = pytest.importorskip("mpmath")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from kpi import compute_zvs_fraction  # noqa: E402 - pure python

VDC, C0, V0, M = 400.0, 1e-9, 25.0, 0.5
GON, GOFF, VF = 1e3, 1e-9, 0.7
TR = 100e-9                     # source ramp: a consistent start at 0 V
FSW = 1e6
I_A = 10.0
DEAD_A = 100e-9
T_TOL = 0.05e-9

mp.mp.dps = 25


# ------------------------------------------------------------------ truths --
def _C(v):
    return mp.mpf(C0) / (1 + mp.mpf(v) / V0) ** M


def _Q(v):
    return mp.quad(_C, [0, v])


def _W(v):
    return mp.quad(lambda u: u * _C(u), [0, v])


def _t_cross_A(level):
    v0 = VDC - I_A / GON
    t_off = 0.5 / FSW - DEAD_A
    return float(t_off + ((_Q(v0) - _Q(level)) + (_Q(VDC - level) - _Q(VDC - v0))) / I_A)


def _e_hard_A(t_pre, t_post):
    va, vb = -(VF + I_A / GON), VDC - I_A / GON
    imp = VDC * (_Q(vb) - _Q(va)) - (_W(VDC - vb) - _W(VDC - va)) - (_W(vb) - _W(va))
    cond = (VF * I_A + I_A ** 2 / GON) * t_pre + I_A ** 2 / GON * t_post
    return float(imp + cond)


# ------------------------------------------------------------ simulations --
def _builder():
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("Vdc", "vdc", "gnd", 0.0, VDC, 0.0, 1.0, 0.0, TR, 0.0)
    b.add_switch("Sh", "vdc", "sw", GON, GOFF)
    b.add_switch("Sl", "sw", "gnd", GON, GOFF)
    b.add_diode("Dh", "sw", "vdc", GON, GOFF, V_f=VF)
    b.add_diode("Dl", "gnd", "sw", GON, GOFF, V_f=VF)
    b.add_nonlinear_capacitor("Ch", "vdc", "sw", C0, V0, M)
    b.add_nonlinear_capacitor("Cl", "sw", "gnd", C0, V0, M)
    b.add_pulse_current_source("I", "gnd", "sw", 0.0, I_A, 0.0, 1.0, 0.0, TR, 0.0)
    return b


def _gates(b):
    return p.make_dead_time_pwm_pair_fn(FSW, 0.5, b.switch_index_of("Sh"),
                                        b.switch_index_of("Sl"), b.graph.num_switches, DEAD_A)


ENGINES = {
    "trbdf2": dict(engine="trbdf2"),
    "esdirk43": dict(engine="trbdf2", integrator="esdirk43"),
}


@functools.lru_cache(maxsize=None)
def _run(engine, t_end=2.2 / FSW, **extra):
    b = _builder()
    fn = _gates(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=t_end, switch_fn=fn, **ENGINES[engine], **extra)
    return b, fn, r


def _cross(t, v, level, t0, t1):
    k = np.nonzero((t >= t0) & (t <= t1))[0]
    for a, c in zip(k[:-1], k[1:]):
        if (v[a] - level) * (v[c] - level) <= 0 and v[a] != v[c]:
            return t[a] + (level - v[a]) * (t[c] - t[a]) / (v[c] - v[a])
    raise AssertionError(f"no crossing of {level} V in [{t0}, {t1}]")


def _window_loss(b, fn, r, t0, t1):
    rows = device_loss_summary(b, r, switch_fn=fn, t_from=t0, t_to=t1)
    return sum(e["E_total"] for e in rows if e["name"] in ("Sh", "Sl", "Dh", "Dl"))


@pytest.fixture(params=list(ENGINES))
def engine(request):
    return request.param


# ---------------------------------------------- the ten cells of case A --
@pytest.mark.parametrize("level", [300.0, 200.0, 100.0])
def test_current_driven_transition_time_is_the_charge_closed_form(engine, level):
    _, _, r = _run(engine)
    t, v = np.asarray(r.times), np.asarray(r.v("sw"))
    t_off = 0.5 / FSW - DEAD_A
    got = _cross(t, v, level, t_off - 1e-9, t_off + DEAD_A)
    assert abs(got - _t_cross_A(level)) <= T_TOL


def test_zvs_fraction_soft_low_side_hard_high_side(engine):
    b, fn, r = _run(engine)
    t, v = np.asarray(r.times), np.asarray(r.v("sw"))
    gate = [fn(x) for x in t]
    hs, ls = b.switch_index_of("Sh"), b.switch_index_of("Sl")
    lo = compute_zvs_fraction([g.get(ls) for g in gate], list(v), threshold_v=5.0)
    hi = compute_zvs_fraction([g.get(hs) for g in gate], list(VDC - v), threshold_v=5.0)
    assert (lo["zvs_fraction"], lo["total_turn_on_events"]) == (1.0, 2.0)
    assert (hi["zvs_fraction"], hi["total_turn_on_events"]) == (0.0, 2.0)


def test_hard_turn_on_energy_is_booked(engine):
    tp, tq = 2e-9, 20e-9
    b, fn, r = _run(engine)
    got = _window_loss(b, fn, r, 1.0 / FSW - tp, 1.0 / FSW + tq)
    assert got == pytest.approx(_e_hard_A(tp, tq), rel=0.05)


# ------------------------------------------------- the same run, other knobs --
@pytest.mark.parametrize("extra", [dict(rtol=1e-4), dict(rtol=1e-8), dict(dt=1e-10)],
                         ids=["rtol1e-4", "rtol1e-8", "dt1e-10"])
def test_case_a_transition_under_other_controls(engine, extra):
    _, _, r = _run(engine, **extra)
    t, v = np.asarray(r.times), np.asarray(r.v("sw"))
    t_off = 0.5 / FSW - DEAD_A
    got = _cross(t, v, 200.0, t_off - 1e-9, t_off + DEAD_A)
    assert abs(got - _t_cross_A(200.0)) <= T_TOL


def test_case_a_short_run_follows_the_bus(engine):
    """50 ns: inside the source ramp, the high side ON (1 mOhm across Ch):
    v(sw) = vdc - 1 mOhm x (the switch current), within 0.1 V of the ramp."""
    _, _, r = _run(engine, t_end=50e-9)
    t, v = np.asarray(r.times), np.asarray(r.v("sw"))
    assert t[-1] == pytest.approx(50e-9)
    assert np.max(np.abs(v - VDC * t / TR)) < 0.1


# ------------------------------------- the reduced case of the t = 0 abort --
@pytest.mark.parametrize("m", [0.0, 0.5])
def test_a_charge_law_capacitor_charged_from_0_v_by_a_ramp_runs(engine, m):
    """400 V ramp behind 1 mOhm into ONE charge-law capacitor from 0 V. The
    first (SDIRK) step's estimate takes it to ~2e-15 s, where the law's
    pow(1 + u, 1 - m) - 1 held Q to C0·V0·eps only: a 1e-8 A Newton floor,
    aborted at h_min on cedac36b. m = 0 is linear: closed form
    v = S·(t - tau·(1 - exp(-t/tau))), tau = R·C0 = 1 ps."""
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("Vdc", "vdc", "gnd", 0.0, VDC, 0.0, 1.0, 0.0, TR, 0.0)
    b.add_resistor("R", "vdc", "sw", 1e-3)
    b.add_nonlinear_capacitor("C", "sw", "gnd", C0, V0, m)
    r = p.simulate(b, t_end=50e-9, **ENGINES[engine])
    t, v = np.asarray(r.times), np.asarray(r.v("sw"))
    assert t[-1] == pytest.approx(50e-9)
    if m == 0.0:
        s, tau = VDC / TR, 1e-3 * C0
        assert np.max(np.abs(v - s * (t - tau * (1 - np.exp(-t / tau))))) < 1e-6 * VDC
    else:   # the node follows the bus within the RC's lag, R·C(v)·S <= 4 mV
        assert np.max(np.abs(v - VDC * t / TR)) < 5e-3


# ------------------------------------- run length as a property (F-S-5 session 2) --
def test_case_a_runs_at_every_run_length(engine):
    """The default h_min is span·1e-11, so the companion floor eps·Q/(γh)
    at a ps edge depends on t_end: Newton cycled there (period 6, 7, 10) and
    the two-step stagnation test declined it on 9 of 30 lengths. 40 lengths
    from a fixed seed in [0.2, 6] us; the full 200 are in the notes."""
    lengths = np.random.default_rng(20261120).uniform(0.2e-6, 6e-6, 40)
    bad = []
    for te in lengths:
        try:
            _run.__wrapped__(engine, t_end=float(te))
        except p.SimulationAborted:
            bad.append(te)
    assert bad == []


# ------------------------------------- F-Z-7: the two device paths on case A --
@pytest.mark.parametrize("te", [4.595132420726449e-06, 2.2e-6, 1.0690440e-06])
def test_case_a_device_paths_are_the_same_run(engine, te):
    """F-Z-7: device_path='interface' stamped the Coss law's residual as
    a·q + r (q/h − q_n/h), rounding relative to a·Q: an eps·Q/h floor that
    reached 1e-6 A on a sub-fs esdirk43 stage (the release aborted at h_min
    at 4.5951e-6 s). It now takes the hand stamp's increment form a·(q − q_n)
    and its tangent and commit operations: the same run to the bit (bound
    0; 41 of 41 seeded lengths on both integrators, the notes)."""
    runs = {}
    for path in ("legacy", "interface"):
        _, _, r = _run.__wrapped__(engine, t_end=te, device_path=path)
        runs[path] = (np.asarray(r.times), np.asarray(r.v("sw")), np.asarray(r.v("vdc")),
                      r.stats.n_newton_iterations)
    (tl, vl, bl, nl), (ti, vi, bi, ni) = runs["legacy"], runs["interface"]
    assert np.array_equal(tl, ti) and np.array_equal(vl, vi) and np.array_equal(bl, bi)
    assert nl == ni


# ------------- saturable cut-set opened by a switch (reviewer's case, session 2) --
def _cut_set():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "v", "gnd", 10.0)
    b.add_resistor("R", "v", "a", 1.0)
    b.add_saturable_inductor("L1", "a", "b", 1e-3, 5.0, 1e-4)
    b.add_inductor("L2", "b", "gnd", 1e-3)
    b.add_switch("S", "b", "gnd", 1e3, 1e-9)
    n, k = b.graph.num_switches, b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t < 2e-4)
        return m
    return b, fn


@pytest.mark.parametrize("cfg", [
    ("esdirk43", {}), ("esdirk43", dict(rtol=1e-8)), ("trbdf2", {}),
    # Session 3: both aborted at 200 us under the single window of 16 ("growing"
    # at omega 0.12 eps); the split windows (DECISIONS 11 amendment) run them.
    # With its six parameters moved by 1e-12 trbdf2 refused this circuit with
    # NewtonRoundoffBudgetExceeded on 1 / 8 / 17 / 26 of 200 draws at rtol 1e-7 /
    # 1e-8 / 1e-9 / 1e-10 and failed Newton at h_min on 0 / 1 / 2 / 1 more: the
    # edge's forced L-stable jump left the mode at 6.2e5 V, past what Newton
    # resolves, and TR-BDF2 chased it at 1e-14 s steps. Now 0 of 200 at each,
    # every draw within 4.61e-4 A (test_saturable_cut_set_round_off_draws).
    ("trbdf2", dict(rtol=1e-8)), ("trbdf2", dict(rtol=1e-9)),
], ids=["esdirk43", "esdirk43-rtol1e-8", "trbdf2", "trbdf2-rtol1e-8", "trbdf2-rtol1e-9"])
def test_saturable_cut_set_opened_by_a_switch(cfg):
    """L1 (atan law) + L2 forced into series at 200 us. Flux conservation:
    lam1(i1-) + L2 i2- = lam1(i+) + L2 i+ with i1- = 1.882674, i2- = 1.9e-4
    gives i+ = 0.908907 A (mpmath); 100 ns later the current has moved by
    < 4e-4 A (di/dt <= 10 V / 2.7 mH). esdirk43 aborted here since cedac36b."""
    eng, kw = cfg
    b, fn = _cut_set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-4, switch_fn=fn, **ENGINES[eng], **kw)
    t = np.asarray(r.times)
    i = np.asarray(r.v("v")) - np.asarray(r.v("a"))
    assert abs(np.interp(2.001e-4, t, i) - 0.908907) < 1e-3


@pytest.mark.parametrize(("rtol", "seed"), [(1e-9, 10), (1e-9, 36), (1e-10, 52), (1e-8, 82)],
                         ids=["refused", "refused-no-jump", "refused-row-2", "h-min"])
def test_saturable_cut_set_round_off_draws(rtol, seed):
    """Draws of the cut set above with its six parameters scaled by 1 + U(-1, 1)·1e-12
    (numpy default_rng(seed)) that refused (NewtonRoundoffBudgetExceeded: 131 round-off
    accepts in a row at ~1e-14 s steps after the edge) or failed Newton at h_min. Same value
    (0.908907 A at 200.1 us, scaled by R's draw), same 1e-3 A bound."""
    f = 1.0 + np.random.default_rng(seed).uniform(-1, 1, 6) * 1e-12
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "v", "gnd", 10.0 * f[0])
    b.add_resistor("R", "v", "a", 1.0 * f[1])
    b.add_saturable_inductor("L1", "a", "b", 1e-3 * f[2], 5.0 * f[3], 1e-4 * f[4])
    b.add_inductor("L2", "b", "gnd", 1e-3 * f[5])
    b.add_switch("S", "b", "gnd", 1e3, 1e-9)
    n, k = b.graph.num_switches, b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t < 2e-4)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-4, switch_fn=fn, engine="trbdf2", rtol=rtol)
    i = (np.asarray(r.v("v")) - np.asarray(r.v("a"))) / f[1]
    assert abs(np.interp(2.001e-4, np.asarray(r.times), i) - 0.908907) < 1e-3


# ------------- reference circuits that lean on the roundoff acceptance (session 3) --
# Every benchmark circuit with more than 50 roundoff accepts on trbdf2 defaults
# (ll13: 359, ll08: 117; no other circuit has more than 50). ll13 ran at
# 14b0c81a and aborted at 41 us under the single window of 16. Accuracy: the
# states at smooth instants against engine='pwl' + discontinuity_restart at a
# small dt (measured: ll13 2.0e-5 of range, ll08 2.3e-6 = the reference's own
# error); the bound is 50x looser.
_HEAVY = {
    "ll13": ("circuits/switching/isolated/ll13_active_clamp_forward.yaml", 2e-9, 4e-6,
             (1e-6, 3e-6), ["Lout", "Lm_core", "Lleak_prim", "Lsec"], ["vout", "clamp_node"]),
    "ll08": ("circuits/switching/buck/ll08_buck_mosfet.yaml", 1e-8, 5e-6,
             (1e-6, 3e-6), ["L1"], ["out"]),
}


# ll13 at trbdf2 rtol 1e-7 and esdirk43 rtol 1e-6 aborted at h_min on 14f (and its
# default on the gate-edge merge): a floating-point fixed point at the dead-time
# spike (3.8e8 V, ||dx|| below one ulp) declined against the start-state row
# scale. DECISIONS 12 of add-newton-roundoff-acceptance; measured 9.4e-6 /
# 1.0e-4 of range against the reference.
# ll13 at the reference tolerance (differential_runner.reference: rtol 1e-8,
# atol 1e-12) aborted at h_min after the 1.5 us turn-off on the gate-edge merge:
# the edge probe (2.3 fs, 3.5e8 V) passed as such a fixed point and was committed;
# probes now retake it longer, as 2.1.0 did (n_probe_newton_retries).
@pytest.mark.parametrize(("name", "kw"), [
    ("ll08", {}), ("ll13", {}), ("ll13", {"rtol": 1e-7}),
    ("ll13", {"rtol": 1e-6, "integrator": "esdirk43"}),
    # F-Z-6 (closed, integration 9f80b681: trbdf2 takes a consistent start from the zero start): the
    # t ~ 0 h_min abort is gone; this reference call runs under the release defaults
    ("ll13", {"rtol": 1e-8, "atol": 1e-12})])
def test_roundoff_heavy_reference_circuit_runs_on_trbdf2(name, kw):
    rel, dt_ref, period, offs, inductors, nodes = _HEAVY[name]
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path.insert(0, str(bench / "tools"))
    import v1_reader  # noqa: PLC0415
    case = v1_reader.load(bench / rel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run("trbdf2", **kw)
        ref = case.run("pwl", dt=dt_ref, discontinuity_restart=True)
    t, tr = np.asarray(r.times), np.asarray(ref.times)
    assert t[-1] == pytest.approx(case.t_end, rel=1e-12)
    ts = np.array([n * period + o for n in range(int(case.t_end / period)) for o in offs])
    sig = [(lambda x, k=k: np.asarray(x.i(k))) for k in inductors]
    sig += [(lambda x, k=k: np.asarray(x.v(k))) for k in nodes]
    for f in sig:
        y = f(ref)
        err = np.max(np.abs(np.interp(ts, t, f(r)) - np.interp(ts, tr, y))) / np.ptp(y)
        assert err < 1e-3


# ll13 at the reference tolerance with (C_clamp, Cout) moved by (7, -6) or
# (-7, -7) steps of 2.2e-16 (whatever Rload) aborted at h_min at 1.5 / 21.5 us:
# the turn-off's first edge probe converged at 3.5e8 V (spacing 6e-8 V against
# tol_dx 1e-9), and every step after it was a round-off accept at h_min until one
# was declined. The round-off acceptance fixes (last passing iterate kept, run
# budget, line search) carry those steps now. Measured over the 34 draws and 300
# others (2026-12-11): all run; the largest |draw - nominal| at the smooth
# instants is 1.5e-6 of the signal's range (Lleak_prim, clamp_node; vout 9.8e-7).
# The bound is ~30x that.
@pytest.mark.parametrize("draw", [(7, -6, 0), (7, -6, 8), (-7, -7, 0), (-7, -7, -8)])
def test_ll13_roundoff_draws_run_and_agree_with_nominal(draw, monkeypatch):
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path.insert(0, str(bench / "tools"))
    import v1_reader  # noqa: PLC0415
    rel = "circuits/switching/isolated/ll13_active_clamp_forward.yaml"
    ts = np.array([n * 4e-6 + o for n in range(12) for o in (1e-6, 3e-6)])

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = v1_reader.load(bench / rel).run("trbdf2", rtol=1e-8, atol=1e-12)
        t = np.asarray(r.times)
        sig = [np.asarray(r.i(k)) for k in ("Lout", "Lm_core", "Lleak_prim", "Lsec")]
        sig += [np.asarray(r.v(k)) for k in ("vout", "clamp_node")]
        return [(np.interp(ts, t, y), np.ptp(y)) for y in sig]

    nominal = run()
    k = dict(zip(("C_clamp", "Cout", "Rload"), draw))
    for meth in ("add_resistor", "add_capacitor"):
        orig = getattr(p.CircuitBuilder, meth)

        def scaled(self, *a, _o=orig, **kw):
            if a[0] in k:
                a = (*a[:3], a[3] * (1.0 + k[a[0]] * 2.2e-16), *a[4:])
            return _o(self, *a, **kw)
        monkeypatch.setattr(p.CircuitBuilder, meth, scaled)
    for (y, _), (y0, span) in zip(run(), nominal):
        assert np.max(np.abs(y - y0)) / span < 5e-5


# The retake's scale test must not read an UNRELATED source: a first cut took the
# largest node voltage / source value anywhere, so a 2 MV supply on its own node
# aborted all 34 draws again, a 2 MA current source (amperes read as volts) too,
# and a 2 MV 125 kHz PWM half of them, by its instantaneous value. Measured
# 2026-12-10: 34 of 34 run with each.
@pytest.mark.parametrize("extra", [
    "{type: voltage_source, name: Vhv, nodes: [hv, 0], waveform: {type: dc, value: 2.0e6}}",
    "{type: current_source, name: Ihv, nodes: [0, hv], value: 2.0e6}",
    "{type: voltage_source, name: Vhv, nodes: [hv, 0], waveform: {type: pwm, v_high: 2.0e6,"
    " v_low: 0.0, frequency: 125000, duty: 0.5, dead_time: 0.0, phase: 0.0}}",
])
def test_ll13_roundoff_draw_runs_beside_an_unrelated_megavolt_source(extra, tmp_path, monkeypatch):
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path.insert(0, str(bench / "tools"))
    import v1_reader  # noqa: PLC0415
    src = bench / "circuits/switching/isolated/ll13_active_clamp_forward.yaml"
    r_hv = "1e-7" if "current" in extra else "1e6"
    y = tmp_path / "ll13_hv.yaml"
    y.write_text(src.read_text().rstrip() + f"\n  - {extra}\n"
                 f"  - {{type: resistor, name: Rhv, nodes: [hv, 0], value: {r_hv}}}\n")
    k = {"C_clamp": 7, "Cout": -6, "Rload": 0}
    for meth in ("add_resistor", "add_capacitor"):
        orig = getattr(p.CircuitBuilder, meth)

        def scaled(self, *a, _o=orig, **kw):
            if a[0] in k:
                a = (*a[:3], a[3] * (1.0 + k[a[0]] * 2.2e-16), *a[4:])
            return _o(self, *a, **kw)
        monkeypatch.setattr(p.CircuitBuilder, meth, scaled)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = v1_reader.load(y).run("trbdf2", rtol=1e-8, atol=1e-12)
    assert r.times[-1] == pytest.approx(50e-6)


# The nominal run those draws are compared with, against engine='pwl' at dt = 1 ns at
# the same instants: measured 2026-12-10 at most 2.4e-6 of range (clamp_node; 3.1.0
# 2.6e-6), 1.3e-6 / 1.1e-6 / 9.6e-7 on Lleak_prim / vout / Lout. The bound is ~8x.
def test_ll13_reference_tolerance_nominal_agrees_with_pwl():
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path.insert(0, str(bench / "tools"))
    import v1_reader  # noqa: PLC0415
    case = v1_reader.load(bench / "circuits/switching/isolated/ll13_active_clamp_forward.yaml")
    ts = np.array([n * 4e-6 + o for n in range(12) for o in (1e-6, 3e-6)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run("trbdf2", rtol=1e-8, atol=1e-12)
        ref = case.run("pwl", dt=1e-9)
    t, tr = np.asarray(r.times), np.asarray(ref.times)
    for get in ([lambda x, k=k: np.asarray(x.i(k)) for k in ("Lout", "Lm_core", "Lleak_prim", "Lsec")]
                + [lambda x, k=k: np.asarray(x.v(k)) for k in ("vout", "clamp_node")]):
        y = get(ref)
        assert np.max(np.abs(np.interp(ts, t, get(r)) - np.interp(ts, tr, y))) / np.ptp(y) < 2e-5


# A 1.2 MV buck (ideal-ish vcswitch, Shockley freewheel diode, 1 mH, 1 uF, 1 kOhm,
# zero start): its nodes sit past Newton's fixed-point allowance (4 eps |v| > 1e-9)
# because of the supply, not an edge. A probe retake keyed on that allowance must
# not take its probes (a cut of the ll13 fix did: I(L1) 2.2e-7 -> 1.07e-5 of range
# against pwl, every row moved). Measured 2026-12-10: I(L1) 2.24e-7,
# V(out) 6.89e-7 of range (bit-identical to 3.1.0); the bound is ~3x the larger.
def test_megavolt_buck_trbdf2_agrees_with_pwl(tmp_path):
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path.insert(0, str(bench / "tools"))
    import v1_reader  # noqa: PLC0415
    y = tmp_path / "hv.yaml"
    y.write_text("""schema: pulsim-v1
version: 1
benchmark: {id: hv, validation: {type: none}}
simulation: {tstart: 0.0, tstop: 40e-6, dt: 0.05e-6, uic: true}
components:
  - {type: voltage_source, name: Vin, nodes: [vin, 0], waveform: {type: dc, value: 1.2e6}}
  - {type: vcswitch, name: S1, nodes: [ctrl, vin, sw], v_threshold: 6.0, ron: 0.02, roff: 1e7}
  - {type: diode, name: Df, nodes: [0, sw], is: 1e-12, n: 1.2}
  - {type: inductor, name: L1, nodes: [sw, out], value: 1m}
  - {type: capacitor, name: Co, nodes: [out, 0], value: 1u}
  - {type: resistor, name: Ro, nodes: [out, 0], value: 1k}
  - {type: voltage_source, name: Vg, nodes: [ctrl, 0], waveform: {type: pwm, v_high: 12.0, v_low: 0.0, frequency: 250000, duty: 0.4, dead_time: 0.0, phase: 0.0}}
""")
    case = v1_reader.load(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run("trbdf2")
        ref = case.run("pwl", dt=5e-10)
    t, tr = np.asarray(r.times), np.asarray(ref.times)
    for get in (lambda x: np.asarray(x.i("L1")), lambda x: np.asarray(x.v("out"))):
        yr = get(ref)
        assert np.max(np.abs(np.interp(tr, t, get(r)) - yr)) / np.ptp(yr) < 2e-6


# ------------- case A at a tight tolerance: the chatter floor (gate-edge line) --
# Closed form 62.8335 uJ (it leaves out the load current's cross term in Sh
# during the transient, 10 A x the excess drop: a 1-D ODE of the same circuit,
# Radau rtol 1e-13, gives 62.83666 uJ). After the 1 us hard turn-on (Sh into
# a conducting Dl across C_oss, tau ~1 ps) the post-edge restart started
# from the pre-edge x, where the Dl the settle turned OFF sits at
# v_D = 0.71 V > V_f for 30 as: a first step shorter than the probe read that
# as a crossing back, Dl chattered (2 breaks), h sat at h_chatter (0.22 ps)
# and 174 forced accepts crossed the transient: 63.0154 uJ (+0.29 %) on
# trbdf2 at rtol 1e-7 / 1e-8 / 1e-9 (2.1.0: 62.8372 / 62.8368 / 62.8367),
# esdirk43 63.0081 / 63.0065 / 63.0081 (2.1.0: 62.8414 / 63.0082 / 62.8368).
# Now (edge_layer, the probe from the controller's step, the edge sample's
# right limit): trbdf2 62.8373 / 62.8368 / 62.8367, esdirk43 62.8415 /
# 62.8377 / 62.8369.
@pytest.mark.parametrize("rtol", [1e-7, 1e-8, 1e-9])
@pytest.mark.parametrize("eng", list(ENGINES))
def test_hard_turn_on_energy_at_a_tight_tolerance(eng, rtol):
    b, fn, r = _run(eng, rtol=rtol)
    e = _window_loss(b, fn, r, 1e-6 - 2e-9, 1e-6 + 20e-9)
    assert r._trbdf2_stats["n_chatter_breaks"] == 0
    assert e == pytest.approx(_e_hard_A(2e-9, 20e-9), rel=2.5e-4)


# The same window at the DEFAULT tolerance, against the ODE (62.83666 uJ).
# 2.1.0: trbdf2 62.84903, esdirk43 62.92590 uJ; the error sits in the
# loop's first picosecond (the integrator at rtol 1e-3), not at the edge:
# the window [te, te + 10 fs] reads 1.59272 against the ODE's 1.59276 since
# the edge sample's right limit (2.1.0 1.47161: the committed probe's lag).
_E_ODE_A = 62.83666e-6
_ERR_210_DEFAULTS = {"trbdf2": 62.84903e-6 - _E_ODE_A, "esdirk43": 62.92590e-6 - _E_ODE_A}


@pytest.mark.parametrize("eng", list(ENGINES))
def test_hard_turn_on_energy_at_the_defaults(eng):
    b, fn, r = _run(eng)
    e = _window_loss(b, fn, r, 1e-6 - 2e-9, 1e-6 + 20e-9)
    assert r._trbdf2_stats["n_chatter_breaks"] == 0
    # equal to 2.1.0 within the five decimals its numbers were recorded to
    assert abs(e - _E_ODE_A) <= _ERR_210_DEFAULTS[eng] * 1.001


@pytest.mark.parametrize("rtol", [None, 1e-8])
def test_hard_turn_on_reports_no_missed_commutation(rtol):
    # the Dl the edge turns off sits ~30 as above V_f while v_D falls
    # through it (the edge layer): not a missed commutation
    b = _builder()
    fn = _gates(b)
    kw = {} if rtol is None else dict(rtol=rtol)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.simulate(b, t_end=2.2 / FSW, switch_fn=fn, engine="trbdf2", **kw)
    assert not [x for x in w if "missed commutation" in str(x.message)]


# A 20 V boost (1e7 Ohm off-switch) whose turn-off drives 2 A into a 10 kOhm
# Shockley clamp: a 20 kV spike, at `tol_newton_dx=1e-13` past the node spacing
# that test can see. Its converged edge probes are kept as in 3.1.0; a retake of
# "converged by chance" probes (dropped) lost the spike row: I(L1) 1.0e-5 -> 4.3e-4
# of range at rtol 1e-8 over 60 us. Measured 2026-12-11 over 25 us against pwl at
# dt = 5e-11: I(L1) 2.20e-5 (3.1.0 the same); the bound is ~4.5x.
def test_clamp_spike_at_tight_newton_tolerance_keeps_its_probe(tmp_path):
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path.insert(0, str(bench / "tools"))
    import v1_reader  # noqa: PLC0415
    y = tmp_path / "q2.yaml"
    y.write_text("""schema: pulsim-v1
version: 1
benchmark: {id: q, validation: {type: none}}
simulation: {tstart: 0.0, tstop: 25e-6, dt: 0.05e-6, uic: true}
components:
  - {type: voltage_source, name: Vin, nodes: [vin, 0], waveform: {type: dc, value: 20.0}}
  - {type: inductor, name: L1, nodes: [vin, drain], value: 20u}
  - {type: vcswitch, name: S1, nodes: [ctrl, drain, 0], v_threshold: 6.0, ron: 0.02, roff: 1e7}
  - {type: voltage_source, name: Vg, nodes: [ctrl, 0], waveform: {type: pwm, v_high: 12.0, v_low: 0.0, frequency: 50000, duty: 0.1, dead_time: 0.0, phase: 0.0}}
  - {type: diode, name: Dc, nodes: [drain, cl], is: 1e-12, n: 1.2}
  - {type: resistor, name: Rs, nodes: [cl, 0], value: 1e4}
""")
    case = v1_reader.load(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run("trbdf2", rtol=1e-8, tol_newton_dx=1e-13)
        ref = case.run("pwl", dt=5e-11)
    yr = np.asarray(ref.i("L1"))
    err = np.max(np.abs(np.interp(np.asarray(ref.times), np.asarray(r.times),
                                  np.asarray(r.i("L1"))) - yr)) / np.ptp(yr)
    assert err < 1e-4, err
