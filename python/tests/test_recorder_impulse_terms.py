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


# res.avg / res.integral of a sum of readings on the exact engine is the sum of its terms:
# a window bound inside a stored interval took the exact cut for one reading but the rows'
# interpolated piece for v(a,r) and v(a)-v(r): at output_rtol=0 (75 rows) v(a,r) read
# 4.668968 and v(a)-v(r) 4.668963 where the parts on the same run read 5.239763 (default
# rule: 5.239735). A late start (t_start 40 us) also lost the exact cut for ONE reading: the
# cut length from absolute times exceeded the native interval by round-off, and v(r) read
# 41.415563 for pwl's 40.644319 (dt 1 ns; v(a,r) 5.527079 for 6.298316). Referees: the parts
# on the same run (band 1e-6; measured 2e-10), pwl at dt 1 ns (band 1e-5; measured 1e-7).
@pytest.mark.parametrize("ts,rule,win,ref", [
    (0.0, {}, (72e-6, 95e-6), (5.2397635, 44.8894911)),
    (0.0, {"output_rtol": 0}, (72e-6, 95e-6), (5.2397635, 44.8894911)),
    (40e-6, {"output_rtol": 0}, (72e-6, 95e-6), (6.2983164, 40.6443189)),
    (40e-6, {}, (72e-6, 95e-6), (6.2983164, 40.6443189))])
def test_llc_two_node_avg_is_the_sum_of_its_nodes(ts, rule, win, ref):
    b, kw = _llc()
    res = _sim(b, t_end=1e-4, t_start=ts, engine="exact", **kw, **rule,
               recorders=[p.Recorder("r", ["v(a,r)", "2*v(a)-v(r)+1"], keep="none", windows=[win])])
    parts = res.avg("v(a)", *win) - res.avg("v(r)", *win)
    for q in ("v(a,r)", "v(a)-v(r)", "v(a, r)"):
        assert res.avg(q, *win) == pytest.approx(parts, rel=1e-6)
    assert res.integral("v(a,r)", *win) == pytest.approx(parts * (win[1] - win[0]), rel=1e-6)
    assert res.avg("2*v(a)-v(r)+1", *win) == pytest.approx(
        2 * res.avg("v(a)", *win) - res.avg("v(r)", *win) + 1, rel=1e-6)
    assert float(res.recorded["r"].windows["v(a,r)"]["avg"][0]) == pytest.approx(parts, rel=1e-6)
    assert parts == pytest.approx(ref[0], rel=1e-5)
    assert res.avg("v(r)", *win) == pytest.approx(ref[1], rel=1e-5)


def _cut_buck():   # a buck without its diode: Q cuts i(L) each period
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 24.0)
    b.add_switch("Q", "in", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 330e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 6.0)
    return b, dict(switch_fn=p.make_pwm_switch_fn(40e3, 0.37, 0, b.graph.num_switches, 1.3e-6))


# the loss summary's conduction energy of a switch whose turn-off spike (the cut, resolved
# inside a stored interval at output_rtol=0: no record) sits in a step a window bound cuts:
# the whole step's line, subtracted pro rata, started at a 2e8 V spike and read E_total
# -475.818 J over (90, 270) us and -121.16 J over (86, 96) us. Referee: res.integral('p(Q)')
# on the same run (4.94481e-4 J, and the default rule's E_total + E_impulse_total); band 1e-6
# (measured 3e-10). (86, 96) holds no spike: 5.46e-12 J, read 5.68e-12 (the charge term's
# pro rata), band 1e-10 J absolute (the spike would read 6.8e-5 J pro rata).
@pytest.mark.parametrize("win", [(90e-6, 270e-6), (86e-6, 96e-6), (85e-6, 96e-6)])
def test_cut_step_loss_energy_is_the_window_part(win):
    from pulsim.losses import device_loss_summary
    b, kw = _cut_buck()
    res = _sim(b, t_end=300e-6, engine="exact", output_rtol=0, **kw)
    assert len(res.reinit_records) == 0
    q = next(d for d in device_loss_summary(b, res, t_from=win[0], t_to=win[1],
                                            switch_fn=kw["switch_fn"]) if d["name"] == "Q")
    ref = res.integral("p(Q)", *win)
    assert q["E_total"] == pytest.approx(ref, rel=1e-6, abs=1e-10)


# min / max of a reading is not a sum of readings, though it is linear at small integers: the
# first form of the split read res.avg('min(v(sw),20)') 21.84436 on a buck (review). Referee:
# pwl at dt 2 ns 10.05797 (the rows' pass, as before the split); band 1e-5.
def test_min_of_a_reading_is_not_split():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 48.0)
    b.add_switch("Q", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 47e-6)
    b.add_capacitor("C", "out", "gnd", 22e-6)
    b.add_resistor("R", "out", "gnd", 4.0)
    kw = dict(switch_fn=p.make_pwm_switch_fn(50e3, 0.37, 0, b.graph.num_switches, 0.3e-6))
    res = _sim(b, t_end=300e-6, engine="exact", **kw)
    assert res.avg("min(v(sw),20)", 101.3e-6, 187.7e-6) == pytest.approx(10.05797, rel=1e-5)


# linear_terms splits a probe into readings only when it is affine in them (review round 4):
# a fixed 1e-9 floor let 1e-12*v(in)*v(out) pass as the constant 0 (res.avg read 0.0 for
# 3.51e-5), integer test points let a crafted polynomial vanish on all of them, and
# v(out,GND) kept a v(GND) term.
@pytest.mark.parametrize("probe", [
    "abs(v(a))", "min(v(a),20)", "max(v(a),v(b))", "v(a)*v(b)", "v(a)*v(a)", "1/v(a)",
    "v(b)/v(a)", "v(a)/v(a)", "1e-12*v(a)*v(b)", "v(a)+1e-10*v(a)*v(b)", "1e12*v(a)+v(a)*v(b)",
    "v(a)+1e-6*(v(a)+8)*v(a)*(v(a)-1)*(v(a)-5)*(v(a)-8)",
])
def test_linear_terms_refuses_a_probe_that_is_not_affine(probe):
    from pulsim import _recorders
    assert _recorders.linear_terms(probe) is None


@pytest.mark.parametrize("probe,c0,terms", [
    ("3+v(a)-2*(v(b)-(1-v(c)))", 5.0, {"v(a)": 1.0, "v(b)": -2.0, "v(c)": -2.0}),
    ("1.5e-3*v(a)+2E+1*i(L)", 0.0, {"v(a)": 1.5e-3, "i(L)": 20.0}),
    ("v(a)+v(aa)-i(L1)+2*i(L10)", 0.0, {"v(a)": 1.0, "v(aa)": 1.0, "i(L1)": -1.0, "i(L10)": 2.0}),
    ("v(a,GND)+v(gnd,b)-v(0,c)/2e3", 0.0, {"v(a)": 1.0, "v(b)": -1.0, "v(c)": 5e-4}),
    ("v(a)-v(a)+3", 3.0, {}),
])
def test_linear_terms_splits_an_affine_probe(probe, c0, terms):
    from pulsim import _recorders
    got = _recorders.linear_terms(probe)
    assert got is not None and got[0] == pytest.approx(c0, rel=1e-9, abs=1e-12)
    assert set(got[1]) == set(terms)
    for k, v in terms.items():
        assert got[1][k] == pytest.approx(v, rel=1e-9)


# RC charging from 0 V: v(out) = V(1 - e^{-t/tau}); window avg closed form, band 1e-6
def test_small_product_probe_reads_its_closed_form():
    V, R, C = 1e4, 1e3, 1e-6
    tau, t0, t1 = R * C, 0.13e-3, 0.77e-3
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", V)
    b.add_resistor("R", "in", "out", R)
    b.add_capacitor("C", "out", "gnd", C, 0.0)
    res = _sim(b, t_end=1e-3, engine="exact")
    vo = V - V * tau * (math.exp(-t0 / tau) - math.exp(-t1 / tau)) / (t1 - t0)
    assert res.avg("1e-12*v(in)*v(out)", t0, t1) == pytest.approx(1e-12 * V * vo, rel=1e-6)
    assert res.avg("v(out,GND)", t0, t1) == pytest.approx(vo, rel=1e-6)


# One rule for an inductor cut's volt-seconds (round 5): they enter a probe only through a
# v() it is affine in with constant coefficients. Any other probe of a v() carrying them has
# no value for the impulse: on the LLC with the cut made finite (a resistor Rp from a to
# ground, exact engine) the window means of v(a)*v(r) read 5461.7 / 6743.1 / 19552.4 for
# Rp 1e4 / 1e5 / 1e6 (grows as Rp: r and pr jump at the same instant), abs(v(a)) and
# v(a)*i(Lr) converge to values neither form of the record gives (53.544, 144.54), and
# min(v(a),1e9) caps each positive spike. So the regular part is read and a RuntimeWarning
# names the probe. Before, three silent treatments: 1e-12*v(a)*v(r) 5.18320535e-09 (a random
# point's slope times the areas: a floor of 1 in the linearity test), v(a)+1e-9*v(a)*v(r)
# 50.5999218 (no warning), min(v(a),1e9) 50.1292534 (the areas in). Bands: the regular
# part is the rows' pass of the same run (measured within 1.2e-8 of the exact v(a)'s regular
# part, 2.5e-6 for the in-loop recorder); a wrong treatment moves these by >= 6e-4.
_W5 = (72e-6, 95e-6)


def _llc_regular_va(res):
    from pulsim import _recorders
    return res.avg("v(a)", *_W5) - _recorders.impulse_area(res, "a", *_W5) / (_W5[1] - _W5[0])


@pytest.mark.parametrize("probe,regular", [
    ("v(a)*v(r)", lambda res, va: None),
    ("1e-12*v(a)*v(r)", lambda res, va: None),
    ("2*v(a)*v(r)", lambda res, va: None),
    ("v(a)+1e-9*v(a)*v(r)", lambda res, va: va),
    ("min(v(a),1e9)", lambda res, va: va),
    ("abs(v(a))", lambda res, va: None),
    ("v(a)*i(Lr)", lambda res, va: None),
    ("v(a)*v(r)+1e12", lambda res, va: None),   # a large offset passed before the review
])
def test_cut_probe_not_affine_in_the_node_reads_the_regular_part_and_warns(probe, regular):
    b, kw = _llc()
    res = _sim(b, t_end=1e-4, engine="exact", **kw)
    with pytest.warns(RuntimeWarning, match="not affine in v"):
        got = res.avg(probe, *_W5)
    with warnings.catch_warnings():   # once per result and probe
        warnings.simplefilter("error")
        assert res.avg(probe, *_W5) == got
    va = _llc_regular_va(res)
    want = regular(res, va)
    if probe.endswith("+1e12"):
        want = res.avg("v(a)*v(r)", *_W5) + 1e12
    if probe[0] in "12":   # a scaled product: the scale times the product's regular part
        want = float(probe.split("*")[0]) * res.avg("v(a)*v(r)", *_W5)
    if want is not None:
        assert got == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("probe,form", [
    ("v(a)+0*i(Lr)*i(Lr)", lambda a, r: a), ("2*v(a)-v(r)", lambda a, r: 2 * a - r),
    ("(v(a)+v(r))/2", lambda a, r: (a + r) / 2)])
def test_cut_probe_affine_in_the_nodes_takes_their_volt_seconds(probe, form):
    b, kw = _llc()
    res = _sim(b, t_end=1e-4, engine="exact", **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = res.avg(probe, *_W5)
    assert got == pytest.approx(form(res.avg("v(a)", *_W5), res.avg("v(r)", *_W5)), rel=1e-6)


# the recorder follows the same rule in both feeds and both output rules (measured: the
# regular part to 2.5e-6; the areas would move min(v(a),1e9) by 0.47 V)
@pytest.mark.parametrize("ts", [0.0, 1e-6])
@pytest.mark.parametrize("rule", [{}, {"output_rtol": 0}])
def test_cut_recorder_follows_the_affine_rule(ts, rule):
    b, kw = _llc()
    probes = ["v(a)", "min(v(a),1e9)", "v(a)+1e-9*v(a)*v(r)"]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=1e-4, t_start=ts, engine="exact", **kw, **rule,
                         recorders=[p.Recorder("r", probes, keep="none", windows=[_W5])])
    msgs = [str(w.message) for w in wl if "not affine in v" in str(w.message)]
    assert sum("'min(v(a),1e9)'" in m for m in msgs) == 1
    assert sum("'v(a)+1e-9*v(a)*v(r)'" in m for m in msgs) == 1
    w = res.recorded["r"].windows
    assert float(w["v(a)"]["avg"][0]) == pytest.approx(res.avg("v(a)", *_W5), rel=1e-6)
    va = _llc_regular_va(res)
    for q in probes[1:]:
        assert float(w[q]["avg"][0]) == pytest.approx(va, rel=1e-5)
