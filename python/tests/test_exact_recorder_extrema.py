"""The exact engine's in-loop recorder: a window's min / max is the extremum of the
engine's own solution over each step, not of its step ends (an exact step can span a
whole resonant swing). Before the fix the closed form covered one damped pair only and
only under the output rule: a half-bridge LLC's i(Lr) read max 0.914 A for 5.885 A.
The stored pass reads integral / avg / rms from res.avg's source (the interval means):
with output_rtol=0 it read 0.014202 for res.avg's 0.142679."""
import math
import warnings

import numpy as np
import pytest

import pulsim as p


def _sim(b, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, **kw)


def _tanks(pairs):
    """Lossless LC tanks, each rung from its capacitor's initial voltage."""
    b = p.CircuitBuilder()
    for k, (L, C, V0) in enumerate(pairs):
        b.add_inductor(f"L{k}", f"n{k}", "gnd", L)
        b.add_capacitor(f"C{k}", f"n{k}", "gnd", C, V0)
    return b


def _win(res, rec, probe):
    return {k: float(np.ravel(v)[0]) for k, v in res.recorded[rec].windows[probe].items()}


# oracle (a): one tank, L = 10 uH, C = 1 uF, V0 = 10 V: T = 19.87 us, so the 10 us exact
# steps span half a swing; max |i| = V0 sqrt(C/L) = 3.16228 A, v in [-10, 10] V.
# Before: output_rtol=0 read the step ends (i max 3.1587, i^2 refused to the ends).
@pytest.mark.parametrize("rule", [{}, {"output_rtol": 0}])
def test_lc_tank_window_extrema_are_the_closed_form(rule):
    L, C, V0 = 10e-6, 1e-6, 10.0
    imax = V0 * math.sqrt(C / L)
    w = 1 / math.sqrt(L * C)
    t_end = 3 * 2 * math.pi / w
    rec = [p.Recorder("r", ["i(L0)", "v(n0)", "i(L0)*i(L0)"], keep="none",
                      windows=[(0.1 * t_end, 0.9 * t_end)])]
    r = _sim(_tanks([(L, C, V0)]), t_end=t_end, engine="exact", recorders=rec, **rule)
    assert r.recorder_feed["mode"] == "in-loop", r.recorder_feed
    assert r.recorder_feed["closed_form"]["n_extrema_ends"] == 0, r.recorder_feed
    i, v, sq = (_win(r, "r", q) for q in ("i(L0)", "v(n0)", "i(L0)*i(L0)"))
    assert i["max"] == pytest.approx(imax, rel=1e-6)
    assert i["min"] == pytest.approx(-imax, rel=1e-6)
    assert v["max"] == pytest.approx(V0, rel=1e-6)
    assert v["min"] == pytest.approx(-V0, rel=1e-6)
    assert sq["max"] == pytest.approx(imax * imax, rel=1e-6)


# oracle (a'): two tanks (two conjugate pairs in one probe, the general path): the sum
# i(L0) + i(L1) = -sum_k V_k sqrt(C_k/L_k) sin(w_k t), its window max / min from the
# closed form on a 2e6-point grid refined by a parabola (error ~1e-13 relative).
def test_two_tank_sum_window_extrema_are_the_closed_form():
    pairs = [(10e-6, 1e-6, 10.0), (3e-6, 0.5e-6, 4.0)]
    t_end = 60e-6
    win = (7e-6, 53e-6)
    rec = [p.Recorder("r", ["i(L0)+i(L1)"], keep="none", windows=[win])]
    r = _sim(_tanks(pairs), t_end=t_end, engine="exact", recorders=rec)
    assert r.recorder_feed["mode"] == "in-loop", r.recorder_feed
    got = _win(r, "r", "i(L0)+i(L1)")
    def y(t):
        return sum(V0 * math.sqrt(C / L) * np.sin(t / math.sqrt(L * C)) for L, C, V0 in pairs)
    # i(L)'s stored sign convention: the one the rows follow
    tr = np.asarray(r.times)
    rows = np.asarray(r.i("L0")) + np.asarray(r.i("L1"))
    sgn = 1.0 if np.abs(rows - y(tr)).max() < np.abs(rows + y(tr)).max() else -1.0
    assert np.abs(rows - sgn * y(tr)).max() <= 1e-6 * np.abs(rows).max()
    ref = sgn * y(np.linspace(*win, 2_000_001))   # grid error <= |y''| h^2 / 8 ~ 2e-11 rel
    assert got["max"] == pytest.approx(ref.max(), rel=1e-6)
    assert got["min"] == pytest.approx(ref.min(), rel=1e-6)


def _llc():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dcp", "gnd", 100.0)
    b.add_switch("HS", "dcp", "a", 1e3, 1e-9)
    b.add_switch("LS", "a", "gnd", 1e3, 1e-9)
    b.add_inductor("Lr", "a", "r", 20e-6)
    b.add_capacitor("Cr", "r", "pr", 47e-9)
    b.add_transformer("T", "pr", "gnd", "s1", "s2", 200e-6, 50e-6, 0.999)
    b.add_diode("D1", "s1", "o", 1e3, 1e-9)
    b.add_diode("D2", "s2", "o", 1e3, 1e-9)
    b.add_diode("D3", "gnd", "s1", 1e3, 1e-9)
    b.add_diode("D4", "gnd", "s2", 1e3, 1e-9)
    b.add_capacitor("Co", "o", "gnd", 20e-6)
    b.add_resistor("Ro", "o", "gnd", 10.0)
    fn = p.make_dead_time_pwm_pair_fn(120e3, 0.5, b.switch_index_of("HS"), b.switch_index_of("LS"),
                                      b.graph.num_switches, 150e-9)
    return b, fn


_WIN, _PER = (0.72e-4, 0.95e-4), 1 / 120e3


# oracle (b): trbdf2 at rtol 1e-9 reads the window of i(Lr) as 5.88521 / -6.01412 A
# (measured 2027-01-01; the exact rows 5.88512 / -6.01402: rel 1.6e-5 apart, the referee's
# own resolution). Before: in-loop max 0.91418, min -5.59609 (the step ends).
def test_llc_in_loop_window_extrema_match_the_referee_and_the_stored_pass():
    from pulsim import _recorders
    b, fn = _llc()
    recs = [p.Recorder("r", ["i(Lr)", "v(o)"], keep="none", windows=[_WIN], period=_PER)]
    r = _sim(b, t_end=1e-4, engine="exact", switch_fn=fn, recorders=recs)
    w = _win(r, "r", "i(Lr)")
    assert w["max"] == pytest.approx(5.88521, rel=1e-4)   # a miss reads 0.914
    assert w["min"] == pytest.approx(-6.01412, rel=1e-4)
    st = _recorders.record_result(r, recs)["r"]
    # in-loop == stored pass at the default output rule, every statistic, to the rows' own
    # resolution: measured <= 1.5e-4 A on an 18.3 A swing (a period min: the rows sit inside
    # the trough, the in-loop value is trbdf2's to 1e-5 A); bound 2e-5 of the swing, where
    # the step ends' miss was 0.27 of it
    for kind in ("windows", "periods"):
        for pr in ("i(Lr)", "v(o)"):
            a, s = getattr(r.recorded["r"], kind)[pr], getattr(st, kind)[pr]
            swing = float(np.nanmax(s["max"]) - np.nanmin(s["min"]))
            for f in ("avg", "rms", "min", "max"):
                x, y = np.ravel(a[f]), np.ravel(s[f])
                ok = np.isfinite(x)
                assert np.all(np.abs(x[ok] - y[ok]) <= 2e-5 * swing), (kind, pr, f, x, y)


# item 3: the stored pass (t_start > 0 feeds from the rows) with output_rtol=0 reads
# res.avg's source: before, the trapezoid of 17 rows read 0.014202 for 0.142679.
def test_llc_sparse_rows_stored_pass_reads_res_avg():
    b, fn = _llc()
    recs = [p.Recorder("r", ["i(Lr)"], keep="none", windows=[_WIN])]
    r = _sim(b, t_end=1e-4, t_start=0.413e-4, engine="exact", switch_fn=fn, recorders=recs,
             output_rtol=0)
    assert r.recorder_feed["mode"] == "stored-arrays", r.recorder_feed
    w = _win(r, "r", "i(Lr)")
    assert w["avg"] == pytest.approx(r.avg("i(Lr)", *_WIN), rel=1e-6)
    assert w["rms"] == pytest.approx(r.rms("i(Lr)", *_WIN), rel=1e-6)
