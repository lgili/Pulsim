"""A Newton MOSFET / IGBT cut by its gate's ramp under the restart rule with the split.

100 A in 1 mH (E = 5 J) through a level-1 IGBT (FWD on) or MOSFET (body diode), neither
of whose diodes can carry that direction; the gate falls 15 -> 0 V at 1.02 ns in 1 ps or
100 ps; dt = 1 ns. Oracle: trbdf2 at rtol 1e-8 (its loss ports agree with the trapezoid of
its p(QL) rows to 2e-4). The current decays through the devices' off-state conductances,
tau = L * 1.03e-9 S = 1.0 ps, so nothing is instantaneous at dt = 1 ns once the pieces are
fine enough: the record is 0 and every joule is a device's.

Bound (the ramp tests' derivation, test_restart_pulse_ramp_corners): a piece of z_k = h_k/tau
is off by c3*z_k^2 of the energy moving through the mode, E. The ramp's piece is sub-stepped
uniformly at the cap n = 2^max_dt_halvings (the gate creates the rate inside it: no probe reads
it), z_k <= fall/(n*tau); the decay after the ramp's end follows the mode over
Ze = ln(100 A / 1e-6 A) time constants in n - 1 pieces. B = c3*max(fall/(n tau), Ze/(n-1))^2,
asserted as 2*B*E (two resolutions). A real miss is the whole 5 J recorded (before this change)
or 2-3 J in the wrong device.
"""

import warnings

import numpy as np
import pytest

import pulsim as p

E = 5.0
TAU = 1.0e-12   # L * 1.03e-9 S: the off-state conductances the decay runs through (the probe's a)
C3 = ((1 - 2 * (1 - 2**-0.5)) ** 3 + 2 * (1 - 2**-0.5) ** 3) / 3
SPLIT = dict(discontinuity_restart=True, enable_substep_state_correction=True)


def _cut(kind, fall, ports=True):
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("Vg", "g", "gnd", 15.0, 0.0, t_start=1.02e-9, pulse_width=1.0,
                               period=10.0, rise_time=fall, fall_time=0.0)
    b.add_inductor("L", "sw", "gnd", 1e-3, i0=-100.0)
    if kind == "igbt":
        b.add_igbt_level1("Q", "sw", "gnd", "g", 1.5, 0.05, 5.0, with_fwd=True)
        devs = ("Q", "Q_fwd")
    else:
        b.add_mosfet_level1("Q", "sw", "gnd", "g", 50.0, 4.0)
        devs = ("Q", "Q_body")
    if ports:
        for d in devs:
            b.set_device_losses(d, Tj=25.0)
    return b, devs


def _run(kind, fall, **kw):
    b, devs = _cut(kind, fall)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=12e-9, dt=1e-9, **kw)
    rec = sum(x.dW for x in r.reinit_records)
    e = [r.device_energy(d)["E_cond_electrical"] for d in devs]
    e_l = 0.5e-3 * float(np.asarray(r.i("L"))[-1]) ** 2
    return r, rec, e, e_l


_TRUTH = {}


def _truth(kind, fall):
    if (kind, fall) not in _TRUTH:
        _TRUTH[kind, fall] = _run(kind, fall, engine="trbdf2", rtol=1e-8, atol=1e-12,
                                  dt_init=1e-15)[2]
    return _TRUTH[kind, fall]


def _bound(fall, halvings):
    n = 2 ** halvings
    return 2 * C3 * max(fall / (n * TAU), np.log(100 / 1e-6) / (n - 1)) ** 2 * E


@pytest.mark.parametrize("kind", ["igbt", "mosfet"])
@pytest.mark.parametrize("fall", [1e-12, 1e-10])
def test_the_gate_ramp_cut_books_every_joule_in_its_devices(kind, fall):
    r, rec, e, e_l = _run(kind, fall, engine="pwl", max_dt_halvings=8, **SPLIT)
    tol = _bound(fall, 8)
    assert r.counters["restart_gate_ramp_caps"] >= 1
    assert rec == pytest.approx(0.0, abs=1e-9), list(r.reinit_records)
    for got, want in zip(e, _truth(kind, fall)):
        assert abs(got - want) <= tol, (e, _truth(kind, fall), tol)
    assert abs(E - rec - sum(e) - e_l) <= tol, (rec, e, e_l)


@pytest.mark.parametrize("kind", ["igbt", "mosfet"])
@pytest.mark.parametrize("halvings", [11, 12])
def test_past_ten_halvings_the_cut_is_booked_as_at_ten(kind, halvings):
    """The pieces stop at 2^10 whatever max_dt_halvings asks. Past 1024 pieces the step kept
    only its ends and booked from them: at 11 and 12 halvings Q read 1.4e-8 J (MOSFET) /
    9.8e-7 J (IGBT) and the body / FWD diode ~1e-20 J against the trbdf2 truth (1.539 /
    3.461 J and 2.857 / 2.143 J at the 100 ps fall), 5 J of the balance missing, silently."""
    fall = 1e-10
    r, rec, e, e_l = _run(kind, fall, engine="pwl", max_dt_halvings=halvings, **SPLIT)
    e10 = _run(kind, fall, engine="pwl", max_dt_halvings=10, **SPLIT)[2]
    tol = _bound(fall, 10)
    assert r.counters["restart_gate_ramp_caps"] >= 1
    assert e == pytest.approx(e10, rel=1e-9)
    for got, want in zip(e, _truth(kind, fall)):
        assert abs(got - want) <= tol, (e, _truth(kind, fall), tol)
    assert abs(E - rec - sum(e) - e_l) <= tol, (rec, e, e_l)


def test_the_device_port_agrees_with_the_rows_on_trbdf2():
    """The Newton port (its law's power at the integrator's stage points) against the
    trapezoid of the p(Q) rows (3073 rows over the event)."""
    b, _ = _cut("igbt", 1e-10)
    r = p.simulate(b, t_end=12e-9, dt=1e-9, engine="trbdf2", rtol=1e-8, atol=1e-12,
                   dt_init=1e-15)
    rows = float(np.trapezoid(np.asarray(r["p(Q)"]), np.asarray(r.times)))
    assert r.device_energy("Q")["E_cond_electrical"] == pytest.approx(rows, rel=1e-3)


@pytest.mark.parametrize("fall", [1e-12, 1e-10])
def test_at_the_default_cap_the_residual_is_second_order_and_named(fall):
    """max_dt_halvings = 6 (64 pieces): measured IGBT share off by -7.6e-3 (1 ps) and -2.1e-2
    (100 ps) of its value, 2e-3 / 9e-3 of E unbooked (the pieces' own integration error);
    SDIRK's per-piece c3*z_k^2 makes it shrink ~16x per two halvings (measured 16.5x and 23x):
    asserted > 4x (order > 1)."""
    t = _truth("igbt", fall)
    err = {}
    for h in (6, 8):
        r, rec, e, e_l = _run("igbt", fall, engine="pwl", max_dt_halvings=h, **SPLIT)
        assert r.counters["restart_gate_ramp_caps"] >= 1
        assert rec == pytest.approx(0.0, abs=1e-9)
        err[h] = abs(e[0] - t[0])
        assert abs(E - rec - sum(e) - e_l) <= 0.05 * E   # measured 9e-3 E at 6
    assert err[6] > 4 * err[8], err


def test_at_the_default_cap_the_mosfet_fall_is_booked_in_its_devices():
    """The MOSFET's 1 ps fall at the default cap (64 pieces). With the sigmoid-blended
    level-1 law the whole 5 J left as a cut-set record caused by Q (its E_impulse); with
    the passive softplus law (2026-12-03) the pieces integrate it and book it in Q and
    Q_body. Measured against the trbdf2 truth of the same law: Q 0.0289 vs 0.0221 J,
    Q_body 4.9802 vs 4.9779 J, balance −9.1e-3 J; inside the SDIRK per-piece bound
    _bound(fall, 6) = 0.035 J that the 8-halvings test applies at its own cap. That bound
    is loose for Q's 0.022 J, so Q's own error must also shrink with the pieces:
    6.8e-3 J at 6 halvings, 1.4e-6 J at 8 (asserted > 4x, as the IGBT case above).
    Not covered any more: a cap hit whose remainder is a cut-set record (no MOSFET
    fixture found that still does that under the passive law)."""
    t = _truth("mosfet", 1e-12)
    r, rec, e, e_l = _run("mosfet", 1e-12, engine="pwl", **SPLIT)
    tol = _bound(1e-12, 6)
    assert r.counters["restart_gate_ramp_caps"] >= 1
    assert rec == pytest.approx(0.0, abs=1e-9), list(r.reinit_records)
    for got, want in zip(e, t):
        assert abs(got - want) <= tol, (e, t, tol)
    assert abs(E - rec - sum(e) - e_l) <= tol, (rec, e, e_l)
    e8 = _run("mosfet", 1e-12, engine="pwl", max_dt_halvings=8, **SPLIT)[2]
    assert abs(e[0] - t[0]) > 4 * abs(e8[0] - t[0]), (e[0], e8[0], t[0])


@pytest.mark.parametrize("split", [False, True])
def test_an_ideal_gate_edge_still_records_the_cut(split):
    """No ramp (rise_time = 0): the gate's edge is an instant of the model; the whole
    1/2 L i^2 is the record, as before (no gate-ramp piece)."""
    b, _ = _cut("igbt", 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=12e-9, dt=1e-9, engine="pwl", discontinuity_restart=True,
                       enable_substep_state_correction=split)
    assert r.counters["restart_gate_ramp_caps"] == 0
    assert sum(x.dW for x in r.reinit_records) == pytest.approx(E, rel=1e-5)


def test_a_ramp_that_drives_no_gate_keeps_the_exclusion():
    """A second ramped source into a resistor: not every ramp drives a gate, so the run keeps
    the Newton exclusion (corners not landed): the cut is recorded whole, as before."""
    b, _ = _cut("igbt", 1e-10)
    b.add_pulse_voltage_source("Vx", "x", "gnd", 0.0, 1.0, t_start=0.5e-9, pulse_width=1.0,
                               period=10.0, rise_time=1e-10, fall_time=0.0)
    b.add_resistor("Rx", "x", "gnd", 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=12e-9, dt=1e-9, engine="pwl", **SPLIT)
    assert r.counters["restart_gate_ramp_caps"] == 0
    assert sum(x.dW for x in r.reinit_records) == pytest.approx(E, rel=1e-5)


@pytest.mark.parametrize("halvings", [0, 3, 5])
def test_below_the_default_cap_the_exclusion_stays(halvings):
    """Fewer than 64 pieces left up to 3.1 J of the 5 J booked nowhere (measured at 2-5), so
    the corners stay unlanded there: the cut is recorded whole, caused by the IGBT."""
    r, rec, e, e_l = _run("igbt", 1e-10, engine="pwl", max_dt_halvings=halvings, **SPLIT)
    assert r.counters["restart_gate_ramp_caps"] == 0
    assert rec == pytest.approx(E, rel=1e-5) and r.reinit_records[0].cause == "Q"


def test_a_periodic_gate_source_has_no_ramp_before_its_start():
    """A buck leg whose gate (period 4 ns) starts at 8.95 ns: over [0, 3.5 ns] it holds its
    initial 15 V, so no piece is taken for a ramp (review: the period wrap read a ramp at
    t_start - 2 periods; 1 capped piece and 15 sub-steps on a constant gate)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 100.0)
    b.add_pulse_voltage_source("Vg", "g", "sw", 15.0, 0.0, t_start=8.95e-9, pulse_width=1.5e-9,
                               period=4e-9, rise_time=1e-10, fall_time=1e-10)
    b.add_igbt_level1("Q", "vin", "sw", "g", 1.5, 0.05, 5.0)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-6)
    b.add_inductor("L", "sw", "out", 1e-6, i0=10.0)
    b.add_resistor("R", "out", "gnd", 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=3.5e-9, dt=1e-9, engine="pwl", **SPLIT)
    assert r.counters["restart_gate_ramp_caps"] == 0


def test_a_newton_port_refuses_tables_and_heat_by_name():
    b, _ = _cut("igbt", 1e-10, ports=False)
    with pytest.raises(ValueError, match="electrical conduction energy only"):
        b.set_device_losses("Q", Tj=25.0, conduction="table")
    with pytest.raises(ValueError, match="electrical conduction energy only"):
        b.set_device_losses("Q", Tj=25.0, heat_node="g")


def test_inner_ramp_pieces_skip_the_consistent_start_probe():
    """update-3.0-follow-ups 13.10: a gate ramp's pieces after the first start at no event;
    their consistent-start probe found nothing on 6300 of 6300 pieces of the mos_l1 chopper
    and was 59 % of its Newton solves. Measured 2026-12-11: 44203 -> 19003 solves (restart
    off: 5000), 75.9 -> 33.9 ms, waveform bit-identical. Bound 4.5x the restart-off count:
    3.80x measured, 18 % margin for a platform's round-off; 8.84x before."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "openspec/changes/"
                           "update-linear-time-assembly/probes"))
    import golden_baseline as g  # noqa: PLC0415

    n = []
    for dr in (True, False):
        b, sw = g.mos_l1()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 5e-4, engine="pwl", dt=1e-7, switch_fn=sw, discontinuity_restart=dr)
        n.append(r.newton.solves)
    assert r.n_restart_steps == 0 and n[0] <= 4.5 * n[1], n


def test_a_ramp_spread_over_many_pieces_takes_its_share_of_the_cap():
    """update-3.0-follow-ups 5: the cap's 64 sub-steps resolve one whole gate sweep; a ramp
    already cut by the step grid gives each piece its share, ceil(64 * 100 ns / 2 us) = 4,
    floored at 8 (7 extra; the floor: see test_an_igbt_gate_ramp_share_meets_the_oracle).
    examples/boost_realistic_igbt.yaml to 0.5 ms, mean v(vout) over the last 40 % against
    trbdf2 rtol 1e-9: 30.31758 V vs 30.31847 V (8.9e-4 V, 13930 extra sub-steps for 1990
    caps; share 4: 3.3e-3 V, 5970; full cap 5e-5 V, 125370). A real miss (one unarmed piece,
    no crossing cut inside a ramp) reads 30.2601 V, 0.058 V off; the bound 0.01 V is 3x the
    share-4 error."""
    from pathlib import Path

    yaml = Path(__file__).resolve().parents[2] / "examples" / "boost_realistic_igbt.yaml"
    kw = dict(t_end=5e-4, max_newton_iterations=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(p.load_yaml_file(str(yaml)).builder, dt=1e-7, **kw)
        t = p.simulate(p.load_yaml_file(str(yaml)).builder, engine="trbdf2", rtol=1e-9, atol=1e-11, **kw)
    caps = r.counters["restart_gate_ramp_caps"]
    assert caps >= 1000 and r.counters["restart_substeps"] <= 7 * caps, r.counters
    assert abs(r.avg("v(vout)", 3e-4, 5e-4) - t.avg("v(vout)", 3e-4, 5e-4)) <= 0.01


def _leg(T, ts, igbt=None, shockley=False):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 100.0)
    b.add_inductor("L", "vin", "sw", 1e-4, i0=10.0)
    if shockley:
        b.add_shockley_diode("D", "sw", "vin")
    else:
        b.add_diode("D", "sw", "vin", 1e3, 1e-6)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 15.0, 0.0, t_start=ts, pulse_width=1e-6,
                               period=1.0, rise_time=T, fall_time=T)
    if igbt is None:
        b.add_mosfet_level1("Q", "sw", "gnd", "g", 50.0, 4.0, with_body_diode=not shockley)
    else:
        b.add_igbt_level1("Q", "sw", "gnd", "g", 1.5, 0.05, **({"V_T": 5.0} | igbt))
    b.set_device_losses("Q", Tj=25.0)
    return b


def _leg_edges(k, igbt=None, ts=1.0047e-6):
    """(pwl, trbdf2 rtol 1e-8) energies of the turn-off edge and of the turn-on edge."""
    dt, T = 1e-8, k * 1e-8
    t1, t2 = ts + T + 0.3e-6, ts + 2 * T + 1.3e-6
    e = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for eng, kw in (("pwl", dict(dt=dt)), ("trbdf2", dict(rtol=1e-8, atol=1e-12, dt_init=1e-15))):
            a, c = (p.simulate(_leg(T, ts, igbt), t_end=te, engine=eng, **kw).device_energy("Q")["E_cond_electrical"]
                    for te in (t1, t2))
            e[eng] = (a, c - a)
    return e["pwl"], e["trbdf2"]


@pytest.mark.parametrize("k,ts", [(3, 1.0047e-6), (8, 1.0047e-6), (16, 1.0047e-6), (64, 1.0047e-6),
                                  (4, 1.005e-6)], ids=["k3", "k8", "k16", "k64", "k4-half-step"])
@pytest.mark.parametrize("igbt", [{}, {"kappa": 100.0}], ids=["default", "kappa100"])
def test_an_igbt_gate_ramp_share_meets_the_oracle(igbt, k, ts):
    """An IGBT ramp piece takes its share of the cap, at least 8 (the full cap where it covers
    half the ramp or more). Same leg as the MOSFET test below, IGBT 1.5 V / 50 mOhm, V_T 5.
    With at least 2 per piece (dadcecf2) the review of 90f2f9d7 read E_off / E_on +2.6 / +3.5 %
    (default, k = 64), +2.0 / +4.9 % (kappa 100, k = 16), +4.1 / +14 % (kappa 100, k = 64).
    Measured 2026-12-18 with the floor: default +0.07 / -0.70 % (16), -0.002 / -0.44 % (64);
    kappa 100 +0.33 / +1.01 % (16), +0.17 / -0.44 % (64); full cap -0.01..-1.1 % (V_T 12 and
    k = 2, 4: docs). Bound 2 % per edge: 2x the largest measured, under the smallest defect.
    Wave 35: kappa 100 at the share read E_on +2.15 % (k = 8), -1.60 % (k = 3), -1.70 % (k = 4
    half-step start) against the full cap's -1.23 / -1.44 / -1.49 %; a kappa above 15 now takes
    the full cap (those numbers). The full cap's own E_on residual (-1.0..-1.7 % at k <= 16) was
    measured with an energy window ending off the pwl grid (pwl stops at the last grid point
    <= t_end: -1.5..-3.2 % from that alone, review of the last push), so it is at least partly
    that artifact; at dt/4 -0.62 %, at dt/16 -0.09 % (kappa 100, k = 8 ramp length).
    The fuzz plugin cannot perturb this circuit (no resistor, no capacitor)."""
    (p_off, p_on), (o_off, o_on) = _leg_edges(k, igbt, ts)
    assert p_off == pytest.approx(o_off, rel=0.02) and p_on == pytest.approx(o_on, rel=0.02), (p_off, p_on, o_off, o_on)


@pytest.mark.parametrize("k", [2, 4, 16, 64])
def test_a_mosfet_gate_ramp_keeps_the_full_cap_per_piece(k):
    """A level-1 MOSFET's channel turns over a narrow band of its gate sweep, so a ramp piece's
    share of the cap misses it (dadcecf2, the IGBT-only saving): hard-switched leg, 100 V,
    10 A, dt 10 ns, ramp over k steps starting mid-step. Oracle trbdf2 rtol 1e-8. At the full
    cap (measured 2026-12-18) E_off / E_on are within +0.8 % / +0.08 % (k = 2), +0.3 / -0.08 %
    (4), -0.07 / -0.11 % (16), -0.07 / -0.09 % (64); at the share +3.4 / +2.0, +3.6 / +3.7,
    +5.1 / +6.1, +18 / +12 %. Bound 1 % per edge (the review's acceptance)."""
    dt, ts, T = 1e-8, 1.0047e-6, k * 1e-8
    t1, t2 = ts + T + 0.3e-6, ts + 2 * T + 1.3e-6
    e = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for eng, kw in (("pwl", dict(dt=dt)), ("trbdf2", dict(rtol=1e-8, atol=1e-12, dt_init=1e-15))):
            e[eng] = [p.simulate(_leg(T, ts), t_end=te, engine=eng, **kw).device_energy("Q")["E_cond_electrical"]
                      for te in (t1, t2)]
    (p1, p2), (o1, o2) = e["pwl"], e["trbdf2"]
    assert p1 == pytest.approx(o1, rel=0.01) and p2 - p1 == pytest.approx(o2 - o1, rel=0.01), (e, k)


def test_a_shockley_diodes_sub_step_pieces_are_read_on_solved_states():
    """A sub-stepped ramp's pieces are rows of the result (inner events); with a Newton law
    in the run their quadrature starts (stage combinations) are not used, since the readers
    evaluate the law AT a start: the IGBT leg with a Shockley freewheel diode (ramp over 4
    steps) read res.integral('i(D)') 0.279 C (pieces' starts) and 7.14 C (one folded start)
    against trbdf2's +1.1265e-5 C (rtol 1e-8). On the pieces' solved states: +6.0e-5
    relative, rms -2.8e-5; with the pieces skipped (550fb473) -3.3e-3 / -3.1e-3.
    Bound 1e-3: 16x the measured error, a third of the skipped-pieces one."""
    dt, ts, T = 1e-8, 1.0047e-6, 4e-8
    te = round((ts + 2 * T + 1.3e-6) / dt) * dt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_leg(T, ts, {}, shockley=True), t_end=te, engine="pwl", dt=dt)
        o = p.simulate(_leg(T, ts, {}, shockley=True), t_end=te, engine="trbdf2", rtol=1e-8,
                       atol=1e-12, dt_init=1e-15)
    assert r.integral("i(D)") == pytest.approx(o.integral("i(D)"), rel=1e-3)
    assert r.rms("i(D)") == pytest.approx(o.rms("i(D)"), rel=1e-3)


@pytest.mark.parametrize("igbt,k,band", [(None, 2, 0.05), (None, 16, 0.02), ({}, 4, 0.02), ({}, 16, 0.02)],
                         ids=["mosfet-k2", "mosfet-k16", "igbt-k4", "igbt-k16"])
def test_a_shockley_freewheel_diode_keeps_the_gate_ramp_sub_stepping(igbt, k, band):
    """The same leg with a Shockley (Newton) freewheel diode: it is not gated, the fast mode is
    the gate-created one, so the ramp is sub-stepped as with a PWL diode. Before (no sub-steps)
    E_off / E_on read -72 / -25 % (MOSFET k = 2), +167 / +343 % (16), IGBT -2.4 / -6.8 % (4),
    -6.8 / -11.3 % (16). Measured 2026-12-18 at the default cap: MOSFET -3.3 / -1.8 % (2),
    -0.13 / -0.15 % (16); IGBT +0.17 / -1.08 % (4), -0.18 / +0.23 % (16). The residual is the
    cap's: max_dt_halvings 8 reads -0.25 / -0.002 % (MOSFET k = 2), 10 reads -0.08 / -0.09 %.
    Bound: about 1.5-2x the largest measured, far under the defect. Windows end on the pwl grid
    (an off-grid end reads E_on 1.5-3 % low by itself). No resistor or capacitor to fuzz."""
    dt, ts, T = 1e-8, 1.0047e-6, k * 1e-8
    t1, t2 = (round(t / dt) * dt for t in (ts + T + 0.3e-6, ts + 2 * T + 1.3e-6))
    e = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for eng, kw in (("pwl", dict(dt=dt)), ("trbdf2", dict(rtol=1e-8, atol=1e-12, dt_init=1e-15))):
            e[eng] = [p.simulate(_leg(T, ts, igbt, shockley=True), t_end=te, engine=eng, **kw)
                      .device_energy("Q")["E_cond_electrical"] for te in (t1, t2)]
    (p1, p2), (o1, o2) = e["pwl"], e["trbdf2"]
    assert p1 == pytest.approx(o1, rel=band) and p2 - p1 == pytest.approx(o2 - o1, rel=band), (e, k)


@pytest.mark.parametrize("delta", [0.0, 1.3e-14], ids=["on-grid", "inside-snap-band"])
@pytest.mark.parametrize("igbt,band", [(None, 0.05), ({}, 0.01)], ids=["mosfet", "igbt"])
def test_a_gate_ramp_on_a_step_boundary_with_a_long_period_is_sub_stepped(igbt, band, delta):
    """Row 36: a ramp starting on a step boundary (or 1.3e-14 s after it) with period 1 s. The
    pulse's snap band, 64 eps max(T, |t|) = 1.4e-14 s, exceeds the restart window (dt * 1e-6 =
    1e-14 s): the half-open check cancelled the corner, and the in-ramp test wrapped it into the
    previous period, so the piece up to the diode crossing was one trapezoid: E_off +1694 %
    (MOSFET), +17 % (IGBT) at k = 1. Cured: +2.77 % / +0.026 % against trbdf2 rtol 1e-8 (the
    restart path, as a start 0.9e-6 dt before the boundary already read). Bands 5 % / 1 %: about
    2x / 40x the cured reading, 300x / 17x under the defect. Fuzz cannot perturb the leg."""
    dt = 1e-8
    ts = 1e-6 + delta
    te = ts + dt + 0.3e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e_p = p.simulate(_leg(dt, ts, igbt), t_end=te, engine="pwl", dt=dt).device_energy("Q")["E_cond_electrical"]
        e_o = p.simulate(_leg(dt, ts, igbt), t_end=te, engine="trbdf2", rtol=1e-8, atol=1e-12,
                         dt_init=1e-15).device_energy("Q")["E_cond_electrical"]
    assert e_p == pytest.approx(e_o, rel=band), (e_p, e_o)


def test_a_grid_aligned_periodic_gate_ramp_late_in_a_run_is_sub_stepped():
    """Row 36's prediction: past ~7e7 steps (here a run started at 0.75 s, dt 10 ns) the snap
    band 64 eps |t| = 1.07e-14 s exceeds the 1e-14 s restart window, so every grid-aligned ramp
    corner of a periodic gate (10 us, k = 1) was missed. Measured on 3.1.0 (pwl bit-identical at
    the boundary case): E +268 % at t0 = 0.75 s vs +0.74 % at t0 = 0, oracle trbdf2 rtol 1e-8.
    Cured: +0.745 % at both. Band 2 %: 2.7x the cured reading, 130x under the defect."""
    dt, per, t0 = 1e-8, 1e-5, 0.75
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = [p.simulate(_periodic_leg(dt, t0, per), t_start=t0, t_end=t0 + 2 * per, **kw).device_energy("Q")["E_cond_electrical"]
             for kw in (dict(engine="pwl", dt=dt), dict(engine="trbdf2", rtol=1e-8, atol=1e-12, dt_init=1e-15))]
    assert e[0] == pytest.approx(e[1], rel=0.02), e


def _periodic_leg(T, ts, per):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 100.0)
    b.add_inductor("L", "vin", "sw", 1e-4, i0=10.0)
    b.add_diode("D", "sw", "vin", 1e3, 1e-6)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 15.0, 0.0, t_start=ts, pulse_width=per / 2,
                               period=per, rise_time=T, fall_time=T)
    b.add_mosfet_level1("Q", "sw", "gnd", "g", 50.0, 4.0)
    b.set_device_losses("Q", Tj=25.0)
    return b
