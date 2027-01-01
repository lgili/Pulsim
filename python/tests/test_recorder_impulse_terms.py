"""A recorder's window / period integral and avg take the re-initialisation records'
impulses, as res.avg / res.integral do (an inductor cut's volt-seconds on v(n), a loop's
charge on i(X)). Before, every engine's recorder read the regular part only: a switch
opened on an inductor read v(a) +4.99993 V for the closed form's -4.063444 V, and a
half-bridge LLC's switch node 50.5999 V for res.avg's 50.1293 V (trbdf2 at rtol 1e-9:
50.1275), in-loop (t_start 0) and in the stored pass (a late start) alike."""
import math
import warnings

import numpy as np
import pytest

import pulsim as p

V, L, R, GON, GOFF = 10.0, 1e-3, 10.0, 1e3, 1e-9


def _cut():
    """10 V - switch (ON 0..20 us, then OFF) - 1 mH - 10 Ohm: the switch cuts i(L)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", V)
    b.add_switch("S", "in", "a", GON, GOFF)
    b.add_inductor("L", "a", "b", L)
    b.add_resistor("R", "b", "gnd", R)
    return b, dict(switch_fn=p.make_pwm_switch_fn(25e3, 0.5, 0, b.graph.num_switches))


def _closed_form_avg(ts, a, c, t1=20e-6):
    """avg v(a) over [a, c) with the cut at t1: the ON part V - i/g_on, the cut's
    impulse -L (i(t1) - i_off), the OFF part's leak V R / (1/g_off + R)."""
    rt = R + 1 / GON
    ii, tau = V / rt, L / rt
    i1 = ii * (1 - math.exp(-(t1 - ts) / tau))
    prim = lambda t: ii * ((t - ts) + tau * math.exp(-(t - ts) / tau))   # noqa: E731
    i_off = V / (1 / GOFF + R)
    on = V * (t1 - a) - (prim(t1) - prim(a)) / GON
    return (on - L * (i1 - i_off) + i_off * R * (c - t1)) / (c - a)


def _sim(b, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, **kw)


# exact in-loop (t_start 0), exact stored pass (a late start), pwl in-loop; the closed form
# is the regular trajectory plus the cut's -L i(t1) (before: +4.99993 / +4.99995 V, the
# regular part alone). Band 1e-6: the exact engine agrees to 2e-10, pwl at dt 10 ns to 2e-9.
@pytest.mark.parametrize("engine,extra,ts", [
    ("exact", {}, 0.0), ("exact", {}, 5e-6), ("pwl", {"dt": 1e-8}, 0.0), ("pwl", {"dt": 1e-8}, 5e-6)])
def test_cut_window_avg_takes_the_impulse(engine, extra, ts):
    win = (10e-6, 30e-6)
    b, kw = _cut()
    res = _sim(b, t_end=40e-6, t_start=ts, engine=engine, **kw, **extra,
               recorders=[p.Recorder("r", ["v(a)", "i(L)"], keep="none", windows=[win],
                                     period=10e-6)])
    assert len(res.reinit_records) == 1
    w = res.recorded["r"].windows["v(a)"]
    cf = _closed_form_avg(ts, *win)
    assert float(w["avg"][0]) == pytest.approx(cf, rel=1e-6)
    assert float(w["integral"][0]) == pytest.approx(cf * (win[1] - win[0]), rel=1e-6)
    assert float(w["avg"][0]) == pytest.approx(res.avg("v(a)", *win), rel=1e-6)
    # the impulse lands in the one period that holds the cut (half-open [t0, t1)):
    # periods sum to the window's integral
    pr = res.recorded["r"].periods["v(a)"]
    inside = (pr["t0"] >= win[0] - 1e-15) & (pr["t1"] <= win[1] + 1e-15)
    assert float(np.sum(pr["integral"][inside])) == pytest.approx(
        float(w["integral"][0]), rel=1e-6)
    # rms, min / max keep the regular part, as res.rms / res.minmax; i(L) has no impulse
    assert float(w["rms"][0]) == pytest.approx(res.rms("v(a)", *win), rel=1e-6)
    assert float(res.recorded["r"].windows["i(L)"]["avg"][0]) == pytest.approx(
        res.avg("i(L)", *win), rel=1e-6)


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
    return b, dict(switch_fn=fn)


# the LLC switch node: in-loop at t_start 0 (both output rules) and the stored pass at a
# late start. Before: 50.599917 (in-loop) and 49.988882 (stored) for res.avg's 50.129253 /
# 49.969902. Referees: trbdf2 at rtol 1e-9 reads 50.127524 (3.4e-5 off: its spike is
# resolved, not a record; band 1e-4); pwl at dt 1 ns with the same late start 49.969902.
@pytest.mark.parametrize("ts,win,rule", [
    (0.0, (72e-6, 95e-6), {}), (0.0, (72e-6, 95e-6), {"output_rtol": 0}),
    (41e-6, (45e-6, 95e-6), {})])
def test_llc_switch_node_window_avg_is_res_avg(ts, win, rule):
    b, kw = _llc()
    res = _sim(b, t_end=1e-4, t_start=ts, engine="exact", **kw, **rule,
               recorders=[p.Recorder("r", ["v(a)"], keep="none", windows=[win])])
    got = float(res.recorded["r"].windows["v(a)"]["avg"][0])
    assert got == pytest.approx(res.avg("v(a)", *win), rel=1e-6)
    ref = 50.127524 if ts == 0.0 else 49.969902
    assert got == pytest.approx(ref, rel=1e-4)


# a run split before, at and after the cut and resumed: the restored record re-emits the
# windows / periods that started before the split, whose records only the first run holds
# (the snapshot carries their volt-seconds): the uninterrupted run's values (measured equal
# to 3e-15 relative; a lost impulse moves the window avg by 4.6 V).
@pytest.mark.parametrize("engine,extra", [("exact", {}), ("pwl", {"dt": 1e-8})])
@pytest.mark.parametrize("t_split", [15e-6, 20e-6, 25e-6])
def test_resumed_record_keeps_the_impulses_before_the_split(engine, extra, t_split):
    import pickle

    def run(t_end, snap=None):
        b, kw = _cut()
        # numpy floats, as np.linspace gives them: the carried text must read back
        # (a resume raised ValueError from ast.literal_eval on "np.float64(1e-05)")
        return _sim(b, t_end=t_end, engine=engine, resume_from=snap, **kw, **extra,
                    recorders=[p.Recorder("r", ["v(a)"], keep="none",
                                          windows=[(np.float64(10e-6), np.float64(30e-6))],
                                          period=np.float64(10e-6))])
    u = run(40e-6)
    r = run(40e-6, pickle.loads(pickle.dumps(run(t_split).final_snapshot)))
    assert "continued" in r.recorder_feed["resume"]
    for kind in ("windows", "periods"):
        gu, gr = getattr(u.recorded["r"], kind)["v(a)"], getattr(r.recorded["r"], kind)["v(a)"]
        for f in ("integral", "avg"):
            np.testing.assert_allclose(gr[f], gu[f], rtol=1e-9, atol=1e-15)


# resumed twice, the window spanning both splits, the cut in the middle or the first leg:
# the second snapshot passes on what the first carried (it read 5.7251 V for 0.4604 V on a
# review circuit; here a lost impulse moves the window avg by 4.6 V)
@pytest.mark.parametrize("engine,extra", [("exact", {}), ("pwl", {"dt": 1e-8})])
@pytest.mark.parametrize("splits", [(15e-6, 25e-6), (20e-6, 25e-6), (12e-6, 18e-6)])
def test_twice_resumed_record_keeps_the_impulses(engine, extra, splits):
    import pickle

    def run(t_end, snap=None):
        b, kw = _cut()
        return _sim(b, t_end=t_end, engine=engine, resume_from=snap, **kw, **extra,
                    recorders=[p.Recorder("r", ["v(a)"], keep="none", windows=[(10e-6, 30e-6)],
                                          period=10e-6)])
    u = run(40e-6)
    r1 = run(splits[0])
    r2 = run(splits[1], pickle.loads(pickle.dumps(r1.final_snapshot)))
    r = run(40e-6, pickle.loads(pickle.dumps(r2.final_snapshot)))
    for kind in ("windows", "periods"):
        gu, gr = getattr(u.recorded["r"], kind)["v(a)"], getattr(r.recorded["r"], kind)["v(a)"]
        for f in ("integral", "avg"):
            np.testing.assert_allclose(gr[f], gu[f], rtol=1e-9, atol=1e-15)
