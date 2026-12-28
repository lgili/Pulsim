"""A V_f = 0.7 diode bridge onto C at light load (review 2026-12-11p H2): each
half-cycle the capacitor droops by T/2 * v / (R C) and the pair's turn-on overdrive is
that droop (9.9 mV at 1 mF and R = 1e5, 1 mV at 1e6). Whether trbdf2 takes a recharge is
not set by R or the droop alone: 10 mF misses at droops 1 mF takes (review 2026-12-11u M2). The reference is `engine='dsed'` (10
recharges in 0.1 s; `pwl` at dt 1 us agrees), measured: its turn-on count and v_C
between recharges, where both engines hold the capacitor."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p


def _bridge(R, C=1e-3):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0, 50.0, 0.0)
    for n, a, c in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, c, 1e3, 1e-9, 0.0, 0.7, form="conductance")
    b.add_capacitor("C", "p", "n", C)
    b.add_resistor("R", "p", "n", R)
    return b


def _run(R, C=1e-3, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(R, C), t_end=0.1, **kw)
    t = np.asarray(r.times)
    s = np.asarray(r.switch_states).reshape(len(t), -1).sum(axis=1)
    on_at = t[1:][(s[1:] > 0) & (s[:-1] == 0)]   # none ON -> some ON
    off_at = t[1:][(s[1:] == 0) & (s[:-1] > 0)]
    # a recharge window: one rise after at least 1 ms with every diode OFF (recharges come
    # every 10 ms; esdirk43 turns the t = 0 pair on, off and on again within 50 us)
    ons = sum(1 for ta in on_at if not np.any((off_at < ta) & (off_at > ta - 1e-3)))
    vc = np.asarray(r.v("p")) - np.asarray(r.v("n"))
    tk = 0.0175 + 0.01 * np.arange(9)   # mid-hold instants, one per half-cycle
    return ons, np.interp(tk, t, vc)


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
@pytest.mark.parametrize("R", [1e2, 1e3, 1e4])
def test_bridge_recharges_as_the_exact_engine(R, integrator):
    """Every recharge taken (count equal to dsed's) and v_C between recharges within
    0.05 mV of dsed's (measured <= 0.011 mV; one missed recharge is a whole droop,
    >= 9.9 mV at these loads)."""
    on_ref, v_ref = _run(R, engine="dsed")
    kw = {} if integrator == "trbdf2" else {"integrator": "esdirk43"}
    on, v = _run(R, engine="trbdf2", **kw)
    assert on_ref == 10
    assert on == on_ref
    assert np.max(np.abs(v - v_ref)) <= 5e-5


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_a_pair_forward_at_a_step_start_is_turned_on(integrator):
    """A pair forward-biased past its noise bound at a step's start, back on its reverse
    side at the step's end (past the source peak), was located at its turn-back and never
    turned on. At R = 1e5 (9.9 mV of overdrive; dsed 10 recharges) 3.1 took 5 recharges on
    both integrators (5..7 over 61 round-off draws); now 7 / 8 (6..8). The recharges still
    missed are the known limitation below."""
    on, _ = _run(1e5, engine="trbdf2", **({} if integrator == "trbdf2" else {"integrator": "esdirk43"}))
    assert on >= 6


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_light_load_pair_located_on_its_sum(integrator):
    """R = 1e5, 1 mF (9.9 mV of overdrive over a 90 us window): the series pair's own
    signals each carry the floating island's common mode with opposite signs. Located on
    one diode's zero, the landing found its partner still reverse (-1.8e-4 V), held both,
    and the next 90 us step crossed the whole window: 7 recharges (esdirk43 6..9) where
    dsed takes 10. Located on the pair's sum, which the common mode does not enter."""
    on_ref, v_ref = _run(1e5, engine="dsed")
    on, v = _run(1e5, engine="trbdf2", **({} if integrator == "trbdf2" else {"integrator": integrator}))
    assert on_ref == 10
    assert on == on_ref
    assert np.max(np.abs(v - v_ref)) <= 5e-5


_R1E7 = pytest.mark.xfail(strict=False, reason="docs/known-limitations.md: light-load bridge "
                          "at 0.1 mV of droop (R 1e7, 1 mF): every recharge taken on trbdf2 but "
                          "v_C up to 37 % of a droop off dsed; esdirk43 0.80 mV and missed counts")


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
@pytest.mark.parametrize("R,C", [(3e5, 1e-3), (1e6, 1e-3), pytest.param(1e7, 1e-3, marks=_R1E7),
                                 (1e4, 1e-2), (5e3, 1e-2)])
def test_light_load_recharges_taken(R, C, integrator):
    """The light-load cases the release missed (nominal draw, recharges of dsed's 10, trbdf2 /
    esdirk43: 3e5 8 / 10, 1e6 5 / 8, 1e7 1 / 1, 1e4 at 10 mF 7 / 9): a jumped forward window is
    retaken and a pair forward on its sum is a crossing. Count exact; v_C between recharges
    within 2 % of one droop (T/2 * V / (R C)) of dsed's, a missed recharge being 100 %.
    Measured over FUZZ_SEED 0..60: every count exact, worst v_C 0.88 % of a droop (esdirk43
    at 1e6; trbdf2 0.83 % at 1e4 / 10 mF). At 1e7 trbdf2 takes every recharge but reads v_C
    up to 37 % of a droop off; esdirk43 misses counts on 7 of 61 draws (the xfail)."""
    on_ref, v_ref = _run(R, C, engine="dsed")
    on, v = _run(R, C, engine="trbdf2", **({} if integrator == "trbdf2" else {"integrator": "esdirk43"}))
    droop = 0.01 * 98.6 / (R * C)
    assert on_ref == 10
    assert on == on_ref
    assert np.max(np.abs(v - v_ref)) <= 2e-2 * droop


@pytest.mark.parametrize("R", [1e5, 3e5, 1e6])
def test_esdirk43_light_load_diode_charge_and_loss(R):
    """At light load the pair conducts for less than one step. esdirk43 read the
    diodes' charge 0.031 uC where dsed reads 52.6 uC at R = 3e5 (loss -97 %), v_C 0.3 to
    0.8 mV high: an SDIRK step's trapezoidal trials crossed its SDIRK end at one instant
    (the methods' gap, not a zero), the interpolated landing put the conduction's charge in
    the capacitor's history, and the stored rows carried ~0 A. Measured over FUZZ_SEED
    0..60 (2026-12-18): charge (integral and the entry's i_avg·T) within 1.23e-5 of dsed,
    P_avg within 1.59e-5. At 1e6 the release missed one or two early recharges on 49 of 61
    ulp draws (+12 % in the window from the catch-up; the dsed check xfailed); every recharge
    is now taken (v_C within 8.7e-6 V of dsed over FUZZ_SEED 0..60) and the charge and loss
    read within 3.97e-4 / 3.56e-4 of dsed (median 4.6e-5 / 4.4e-5): a recharge of a 1 mV droop
    is short enough that esdirk43's landing shares the window's charge less exactly. Bands:
    KCL is the engine's own (C dv + int v/R, both diodes of a pair) to 1e-3, the esdirk43
    quadrature's share; charge 1.5e-4 and loss 2e-4 of dsed at 1e5 / 3e5, about ten times
    the measured gap; 1e-3 at 1e6 (2.5 times the worst draw); a missed recharge is >= 10 %."""
    from pulsim.losses import device_loss_summary
    out = {}
    for eng, kw in (("dsed", dict(engine="dsed")),
                    ("esdirk43", dict(engine="trbdf2", integrator="esdirk43"))):
        b = _bridge(R)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=0.1, **kw)
            L = device_loss_summary(b, r, t_from=0.02, t_to=0.1)
        q = sum(r.integral(f"i({d})", 0.02, 0.1) for d in ("D1", "D2", "D3", "D4"))
        t = np.asarray(r.times)
        vc = np.asarray(r.v("p")) - np.asarray(r.v("n"))
        v0, v1 = np.interp([0.02, 0.1], t, vc)
        q_kcl = 2 * (1e-3 * (v1 - v0) + (r.integral("v(p)", 0.02, 0.1)
                                         - r.integral("v(n)", 0.02, 0.1)) / R)
        P = sum(e["P_avg"] for e in L if str(e["name"]).startswith("D"))
        # The windowed entry's own charge, i_avg·T: it skipped the interval-mean
        # correction E_total takes (esdirk43 36.2 vs dsed 52.6 uC at 3e5, -46 % at 5e5).
        q_avg = 0.08 * sum(e["i_avg"] for e in L if str(e["name"]).startswith("D"))
        # Windows add up to the whole run (each cut where the whole-run integral is
        # linear), so two halves' charges sum to the whole-run entry's.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            halves = [(t_b - t_a) * sum(e["i_avg"] for e in device_loss_summary(
                b, r, t_from=t_a, t_to=t_b) if str(e["name"]).startswith("D"))
                for t_a, t_b in ((0.0, 0.05), (0.05, 0.1))]
            whole = 0.1 * sum(e["i_avg"] for e in device_loss_summary(b, r)
                              if str(e["name"]).startswith("D"))
        assert sum(halves) == pytest.approx(whole, rel=1e-9)
        out[eng] = (q, q_kcl, P, np.interp(0.0175 + 0.01 * np.arange(9), t, vc), q_avg)
    (q_ref, _, P_ref, v_ref, _), (q, q_kcl, P, v, q_avg) = out["dsed"], out["esdirk43"]
    assert abs(q - q_kcl) <= 1e-3 * q_kcl
    assert abs(q_avg - q_kcl) <= 1e-3 * q_kcl
    if np.max(np.abs(v - v_ref)) > 5e-5:   # a missed recharge (>= 1 mV droop at 1e6)
        pytest.xfail("a recharge missed (test_light_load_recharges_taken): "
                     "the window holds the catch-up, the charge is right for this v_C")
    bq, bp = (1e-3, 1e-3) if R >= 1e6 else (1.5e-4, 2e-4)
    assert abs(q - q_ref) <= bq * q_ref
    assert abs(q_avg - q_ref) <= bq * q_ref
    assert abs(P - P_ref) <= bp * P_ref


@pytest.mark.parametrize("R,C", [(1e5, 1e-3), (3e5, 1e-3), (1e6, 1e-3), (1e4, 1e-2)])
def test_trbdf2_jumped_forward_window_is_retaken(R, C):
    """trbdf2 (default integrator) at light load: a 100 us step jumped the pair's forward
    window (52 us wide at R 3e5 / 1 mF) with all three of its points reverse; the recharge
    was missed and v_C ran one droop low. Measured before the fix: 8 / 5 / 7 of 10
    recharges at 3e5, 1e6 (1 mF) and 1e4 (10 mF); ripple 6.56 mV against dsed's 3.28 mV at
    3e5. The step whose points' parabola peaks forward is retaken to end at the peak. Bands:
    the count is exact; ripple within 1 % of dsed (a missed recharge doubles it). Measured
    after the fix (nominal draw, trbdf2 / dsed, mV): 9.8144 / 9.8144, 3.2784 / 3.2784,
    0.9854 / 0.9854, 9.8152 / 9.8126 (0.03 %); passed on FUZZ_SEED 0..60. The ripple is the
    stored samples' max - min (the peak sits at a located turn-off, the trough just before a
    located turn-on, so both are landed rows)."""
    def ripple(r):
        t = np.asarray(r.times)
        vc = (np.asarray(r.v("p")) - np.asarray(r.v("n")))[t >= 0.02]
        return float(vc.max() - vc.min())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = p.simulate(_bridge(R, C), t_end=0.1, engine="dsed")
        res = p.simulate(_bridge(R, C), t_end=0.1, engine="trbdf2")
    on_ref, _ = _run(R, C, engine="dsed")
    on, _ = _run(R, C, engine="trbdf2")
    assert on_ref == 10
    assert on == on_ref
    assert abs(ripple(res) - ripple(ref)) <= 1e-2 * ripple(ref)


@pytest.mark.parametrize("R,dt", [(1e4, 1e-5), (1e5, 1e-5), (1e6, 1e-5), (1e4, 1e-6), (1e5, 1e-6),
                                  (1e6, 1e-6), (1e5, 3e-7)])
def test_trbdf2_step_cap_keeps_bridge_recharges(R, dt):
    """A step cap (dt) made the bridge miss recharges: the island's common mode does not move
    while the step's noise bound grows as h shrinks (2C/h), so at small steps one diode of the
    pair crossed alone with the pair's sum still reverse (D1 +0.21 mV, sum -1.37 mV at dt 1 us,
    R 1e6) and the sum crossed steps later with that diode already forward, under its bound:
    neither path took it and the pair stayed OFF 5.6 mV forward. Measured before the fix (1 mF,
    Rs 1 mOhm, recharges of dsed's 8 in 0.02 .. 0.1 s): dt 1 us 4 / 1 / 0 at R 1e4 / 1e5 / 1e6
    (ripple 196 / 68.9 / 7.9 mV against 97.1 / 9.81 / 0.985), dt 10 us 8 / 8 / 4. At dt 0.3 us
    (R 1e5) a step ended with the sum +7.2e-7 V forward, inside its round-off band (2.0e-6 V), and
    the next step started forward: the sum's exit from that band is the crossing (the first fix
    alone took 4 of 8 on the design note's bridge; the release 1 of 10 here).
    Bands: count exact, ripple within 2 % of dsed (a missed recharge doubles it)."""
    def run(**kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(_bridge(R), t_end=0.1, **kw)
        t = np.asarray(r.times)
        vc = (np.asarray(r.v("p")) - np.asarray(r.v("n")))[t >= 0.02]
        return float(vc.max() - vc.min())
    on_ref, _ = _run(R, engine="dsed")
    on, _ = _run(R, engine="trbdf2", dt=dt)
    assert on_ref == 10
    assert on == on_ref
    rip_ref, rip = run(engine="dsed"), run(engine="trbdf2", dt=dt)
    assert abs(rip - rip_ref) <= 2e-2 * rip_ref


def _bridge_rs(R, C, half=False):
    """The design note's probe circuits: Rs = 1 mOhm source resistance (the pair's loop
    R ~ 3 mOhm), a bridge or (half=True) a half-wave rectifier onto C || R."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "s", "gnd", 0.0, 100.0, 50.0, 0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    ds = (("D1", "a", "p"),) if half else (
        ("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd"))
    for n, a, c in ds:
        b.add_diode(n, a, c, 1e3, 1e-9, 0.0, 0.7, form="conductance")
    lo = "gnd" if half else "n"
    b.add_capacitor("C", "p", lo, C)
    b.add_resistor("R", "p", lo, R)
    return b, [d[0] for d in ds], lo


# The step means that closed this gap (round 5, kMeanMissRel) were not landed: the review of
# 2026-12-28 found them breaking Kirchhoff's current law between series devices (a bridge with
# one unequal diode read D1 6.700e-5 C against its series partner D4 5.929e-5 C; dsed 5.928e-5)
# and the readers disagreeing (loss summary vs res.avg +1.0 %). docs/known-limitations.md.
_NO_MEAN = pytest.mark.xfail(strict=False, reason="docs/known-limitations.md: light-load diode charge "
                             "on trbdf2 is read from the rows (no step mean stored); rows vs the "
                             "capacitor's balance -6.3 / -48 / -3.8 / -36 % on these four cases")


@pytest.mark.parametrize("R,C,half", [(1e6, 1e-3, False), (1e6, 3e-3, False), (1e4, 1e-2, False),
                                      (1e6, 1e-2, True)])
@_NO_MEAN
def test_trbdf2_diode_charge_matches_the_capacitor(R, C, half):
    """A recharge taken in one to three TR-BDF2 steps longer than the pair's RC: the rows read
    ~0 and 0.055 A where the step carried 0.12 A at its stage, so the diode charge read from the
    rows misses the charge the capacitor received (C dv + int v / R, the solve's own balance) by
    -6.3 / -48 / -3.8 / -36 % on these four cases. Expected failure until a step mean that keeps
    KCL between series devices, read by every reader on one quadrature, lands.
    Property, not a value: the diodes' charge equals the capacitor's within 2e-3."""
    b, ds, lo = _bridge_rs(R, C, half)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=0.1, engine="trbdf2")
    k = 1.0 if half else 0.5   # a bridge: both diodes of a pair carry the charge
    q_d = k * sum(r.integral(f"i({d})", 0.02, 0.1) for d in ds)
    t = np.asarray(r.times)
    vc = np.asarray(r.v("p")) - (0 * t if half else np.asarray(r.v(lo)))
    v0, v1 = np.interp([0.02, 0.1], t, vc)
    q_load = (r.integral("v(p)", 0.02, 0.1) - (0.0 if half else r.integral(f"v({lo})", 0.02, 0.1))) / R
    q_c = C * (v1 - v0) + q_load
    assert abs(q_d - q_c) <= 2e-3 * q_c


@pytest.mark.parametrize("rel,diode", [("switching/boost/boost_classic.yaml", "Drect"),
                                       ("closed_loop/cl_buck_pi.yaml", "Dfw")])
def test_trbdf2_ordinary_converters_keep_their_row_charge(rel, diode):
    """Negative control: a diode carrying an inductor's current is smooth at the step's scale
    (its quadrature misses the chord by <= 8.9e-5 of its current on these references, 11x under
    the 1e-3 threshold), so the diode's charge read by res.integral stays the trapezoid of its
    rows. A guard for any future step-mean store: round 3's predicate stored 75 / 500 means
    here and moved readings by up to 4.5e-5: band 1e-6."""
    import sys
    from pathlib import Path
    pytest.importorskip("yaml")
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench), str(bench / "tools")]
    import v1_reader
    case = v1_reader.load(bench / "circuits" / rel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, sfn, obs = case.build()
        kw = dict(engine="trbdf2", t_start=case.t_start)
        if sfn is not None:
            kw["switch_fn"] = sfn
        if obs is not None:
            kw["step_observer"] = obs
        x0 = None if case.uic else case._dc_start(b, sfn)
        if x0 is not None:
            kw["initial_state"] = x0
        r = p.simulate(b, case.t_end, **kw)
        q = r.integral(f"i({diode})")
        q_rows = np.trapezoid(np.asarray(r.i(diode)), np.asarray(r.times))
    assert abs(q - q_rows) <= 1e-6 * abs(q_rows)
