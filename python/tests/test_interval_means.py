"""Readings from the engine's interval means (wave 26): esdirk43 takes long
steps, and the chord between its stored rows read the average of a switched
node 0.7 % off. res.avg takes the step's own stage quadrature instead, on which
the inductor's volt-second balance holds as the method integrates it."""
import warnings

import numpy as np
import pytest

import pulsim as p


def _opencap():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_inductor("L1", "vin", "d", 10e-6)
    b.add_switch("S", "d", "gnd", 1e2, 1e-7)
    b.add_capacitor("Cp", "d", "gnd", 1e-9)
    b.add_resistor("Rd", "d", "gnd", 1e3)
    return b


def _run(**kw):
    b = _opencap()
    fn = p.make_pwm_switch_fn(frequency=50e3, duty=0.3, switch_idx=0,
                              num_switches=b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 4e-4, switch_fn=fn, **kw)
    i = np.asarray(r.states)[:, list(b.state_var_names()).index("I(L1)")]
    # ∫v(d) = ∫(24 - v_L) = 24 T - L Δi: the flux oracle
    return r, 24.0 - 10e-6 * (i[-1] - i[0]) / 4e-4


def test_esdirk43_avg_of_a_switched_node_closes_the_volt_second_balance():
    r, oracle = _run(engine="trbdf2", integrator="esdirk43")
    im = r.interval_means
    assert im is not None and im["states"].shape[1] == np.asarray(r.states).shape[1]
    # most row intervals carry a mean (landings and the edges' probe rows do not)
    assert len(im["t0"]) > 0.9 * (len(r.times) - 1)
    # the chord read 23.825 V here (rel 7e-3)
    assert r.avg("v(d)") == pytest.approx(oracle, rel=1e-6)
    assert r.integral("i(Rd)") == pytest.approx(oracle * 4e-4 / 1e3, rel=1e-6)
    # a window inside the run stays a reading of the same trajectory
    a, b = r.avg("v(d)", 0.0, 2e-4), r.avg("v(d)", 2e-4, 4e-4)
    assert 0.5 * (a + b) == pytest.approx(r.avg("v(d)"), rel=1e-9)


def test_plain_trbdf2_stores_no_interval_means():
    r, oracle = _run(engine="trbdf2")
    assert r.interval_means is None
    assert r.avg("v(d)") == pytest.approx(oracle, rel=1e-4)


@pytest.mark.parametrize("integ", ["esdirk43", None])
def test_a_decimated_run_reads_the_full_run(integ):
    # store_every merges the dropped steps' means (or the full run's line)
    # into each kept interval, time-weighted: the kept rows' chord read
    # 17.06 V (esdirk43) / 23.81 V (trbdf2) at store_every 10
    kw = dict(engine="trbdf2", **({"integrator": integ} if integ else {}))
    full, oracle = _run(**kw)
    dec, _ = _run(store_every=10, **kw)
    assert len(dec.times) < len(full.times) / 5
    assert dec.avg("v(d)") == pytest.approx(full.avg("v(d)"), rel=1e-7)
    assert dec.integral("i(Rd)") == pytest.approx(full.integral("i(Rd)"), rel=1e-7)


def test_esdirk43_diode_landings_carry_their_mean():
    # an ESDIRK landing step (cut at a diode's located zero) stores its stage
    # mean as a full step does (wave 26 left them as the chord)
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "ac", "gnd", 0.0, 20.0, 50.0)
    b.add_diode("D", "ac", "out", 1e3, 1e-9, 0.7)
    b.add_capacitor("C", "out", "gnd", 100e-6)
    b.add_resistor("R", "out", "gnd", 100.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.06, engine="trbdf2", integrator="esdirk43")
    t = np.asarray(r.times)
    rows = set(t.tolist())
    landed = [e.t_estimated for e in r.commutation_events if e.t_estimated in rows]
    covered = set(np.asarray(r.interval_means["t1"]).tolist())
    # which landings take the ESDIRK stages (not an interpolated or a
    # restart landing) is decided at round-off: bounded, not named. Fuzz
    # draws 0..60: 5 or 6 of 6 covered; before wave 27 none was
    assert len(landed) >= 4
    assert sum(x in covered for x in landed) >= len(landed) // 2
    # KCL at the output on the method's own quadrature: ∫i_D = C Δv + ∫i_R
    v = np.asarray(r.v("out"))
    assert r.integral("i(D)") == pytest.approx(100e-6 * (v[-1] - v[0]) + r.integral("i(R)"), rel=1e-6)


@pytest.mark.parametrize("engine", ["esdirk43", "dsed"])
def test_rms_reads_the_quadratic_through_the_interval_mean(engine):
    # wave 28: on an interval with a mean the reading is the quadratic through
    # its two ends and that mean (error O(h^3), zero mean), so a square's mean
    # is O(h^4) off where the line's is O(h^2). Closed-form RMS of an RC and an
    # RL step: the line read esdirk43 (rtol 1e-3, 24 rows) +4.5e-3 / -7.3e-4,
    # dsed +9.5e-6 / -6.7e-6; the quadratic +3.2e-6 / +4.9e-7, 7e-11 / 1e-11
    # (esdirk43's is its run's own start error: its avg is as far off)
    import math
    kw = (dict(engine="dsed") if engine == "dsed" else
          dict(engine="trbdf2", integrator="esdirk43", rtol=1e-3))
    tol = 1e-8 if engine == "dsed" else 3e-5
    R = 10.0
    for C, L in ((1e-6, None), (None, 1e-4)):
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "in", "gnd", 1.0)
        b.add_resistor("R1", "in", "x", R)
        if C:
            b.add_capacitor("C1", "x", "gnd", C)
        else:
            b.add_inductor("L1", "x", "gnd", L)
        tau = R * C if C else L / R
        T = 5 * tau
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, T, **kw, **({} if engine == "dsed" else dict(dt=T / 20)))
        e1 = tau / T * (1 - math.exp(-T / tau))
        e2 = tau / (2 * T) * (1 - math.exp(-2 * T / tau))
        exact = math.sqrt(e2 if C else 1 - 2 * e1 + e2) / R
        assert r.rms("i(R1)") == pytest.approx(exact, rel=tol)


@pytest.mark.parametrize("V_f", [0.0, 0.7])
@pytest.mark.parametrize("engine", ["esdirk43", "dsed"])
def test_loss_summary_closes_the_energy_balance_on_the_interval_means(engine, V_f):
    # wave 28: the summary's switch / diode / resistor integrals read each
    # one-stamp step as the quadratic through its mean. Source energy =
    # dissipated + the inductor's stored change over the run: the lines left
    # +8.1e-7 (esdirk43) / -3.0e-6 (dsed) of the source energy, the quadratic
    # -1.5e-9 / -2.8e-11
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("S", "in", "a", 1e2, 1e-7)
    # wave 28b: a V_f diode (i = g·(v − V_f) while ON) reads its steps the
    # same way: line -2.7e-6 (esdirk43) / -3.5e-6 (dsed), quadratic -5.6e-9 /
    # -2.7e-11, and its i_avg equals res.avg again (line: +3.9e-5 / +9.0e-6)
    b.add_diode("D", "gnd", "a", 1e2, 1e-7,
                **(dict(V_f=V_f, V_th=V_f + 1e-3) if V_f else {}))
    b.add_inductor("L1", "a", "o", 1e-4)
    b.add_resistor("RL", "o", "gnd", 2.0)
    fn = p.make_pwm_switch_fn(frequency=20e3, duty=0.4, switch_idx=0,
                              num_switches=b.graph.num_switches)
    kw = (dict(engine="dsed") if engine == "dsed" else
          dict(engine="trbdf2", integrator="esdirk43", rtol=1e-3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, switch_fn=fn, **kw)
        s = {e["name"]: e for e in p.device_loss_summary(b, r)}
    i = np.asarray(r.i("L1"))
    src = -12.0 * r.integral("i(V)")
    out = sum(float(s[k]["E_total"]) for k in ("S", "D", "RL")) + 0.5e-4 * (i[-1] ** 2 - i[0] ** 2)
    assert abs(src - out) < 1e-7 * src
    assert s["D"]["i_avg"] == pytest.approx(r.avg("i(D)"), rel=1e-6)


def _chopper():
    # chopper_with_rc_snubber: the RC snubber (tau 1 us) across the switch node
    b = p.CircuitBuilder()
    b.add_voltage_source("Vcc", "vcc", "gnd", 20.0)
    b.add_switch("S1", "vcc", "sw", 200.0, 1e-6)
    b.add_diode("Dfw", "gnd", "sw", 200.0, 1e-6)
    b.add_inductor("L1", "sw", "out", 1e-3)
    b.add_resistor("Rload", "out", "gnd", 10.0)
    b.add_resistor("Rsn", "sw", "nsn", 10.0)
    b.add_capacitor("Csn", "nsn", "vcc", 100e-9)
    return b


def test_esdirk43_step_from_a_gate_edge_probe_row_carries_its_mean():
    # The step after a turn-on edge starts at the edge, but its row interval at
    # the post-edge probe row a picosecond later: it stored no mean and read
    # the chord over 5e-7 s of a 1 us RC decay (2 % per step, 7 steps). Oracle:
    # the snubber's charge, ∫ i(Rsn) dt = Csn Δv(Csn), on the run's own rows.
    b = _chopper()
    fn = p.make_pwm_switch_fn(frequency=5e3, duty=0.5, switch_idx=0,
                              num_switches=b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1.5e-3, engine="trbdf2", integrator="esdirk43", switch_fn=fn)
    t = np.asarray(r.times)
    pr = np.flatnonzero(np.asarray(r.probe_rows, dtype=bool))
    im = r.interval_means
    cov = set(zip(np.asarray(im["t0"]).tolist(), np.asarray(im["t1"]).tolist()))
    long_from_probe = [k for k in pr if k + 1 < t.size and t[k + 1] - t[k] > 1e-9
                       and (t[k], t[k + 1]) not in cov]
    assert len(pr) > 0 and long_from_probe == []
    vc = np.asarray(r.v("nsn")) - np.asarray(r.v("vcc"))
    q = 100e-9 * (vc[-1] - vc[0])
    # without the probe rows' means off by 1.17e-7 C (avg i(Rsn) 7.8e-5 A for -4.9e-7);
    # with the sliver held at the probe row -9.26e-12 C (-0.5 s i_probe at each of 7 edges,
    # avg 1.3 % off): the sliver now takes out its own row interval's line. The net charge
    # is 7.3e-10 C; 1e-12 C is 0.14 % of it.
    assert r.integral("i(Rsn)") == pytest.approx(q, abs=1e-12), (r.integral("i(Rsn)"), q)



def test_esdirk43_in_loop_recorder_window_reads_the_interval_means():
    # the in-loop Recorder integrated the line between steps: 23.825 V where
    # res.avg reads the volt-second oracle 23.9994 V (a11, review 2026-12-17n)
    rec = p.Recorder("w", ["v(d)", "i(Rd)"], keep="none", windows=[(0.0, 4e-4), (1e-4, 3e-4)],
                     period=2e-5)
    r, oracle = _run(engine="trbdf2", integrator="esdirk43", recorders=[rec])
    assert r.recorder_feed["mode"] == "in-loop"
    w = r.recorded["w"].windows
    assert w["v(d)"]["avg"][0] == pytest.approx(oracle, rel=1e-6), (w["v(d)"]["avg"][0], oracle)
    assert w["v(d)"]["avg"][1] == pytest.approx(r.avg("v(d)", 1e-4, 3e-4), rel=1e-6)
    assert w["i(Rd)"]["integral"][0] == pytest.approx(r.integral("i(Rd)"), rel=1e-6)
    assert w["v(d)"]["rms"][0] == pytest.approx(r.rms("v(d)"), rel=1e-6)
    per = r.recorded["w"].periods["v(d)"]
    k = len(per["avg"]) - 1
    assert per["avg"][k] == pytest.approx(r.avg("v(d)", per["t0"][k], per["t1"][k]), rel=1e-6)


def test_esdirk43_in_loop_recorder_correction_is_never_silently_skipped():
    # review 2026-12-17t: with store_every=2 the window stayed on the line (23.8250 V
    # where res.avg reads 23.9994 V); a capacitor's i() (loop-only) stayed on the line
    # with no word (its charge 1.10e-8 C for C·Δv 2.53e-8 C).
    rec = p.Recorder("w", ["v(d)"], keep="none", windows=[(0.0, 4e-4)])
    r, oracle = _run(engine="trbdf2", integrator="esdirk43", recorders=[rec], store_every=2)
    got = r.recorded["w"].windows["v(d)"]["avg"][0]
    assert got == pytest.approx(r.avg("v(d)"), rel=1e-6), (got, r.avg("v(d)"))
    assert got == pytest.approx(oracle, rel=1e-6), (got, oracle)
    b = _opencap()
    fn = p.make_pwm_switch_fn(frequency=50e3, duty=0.3, switch_idx=0,
                              num_switches=b.graph.num_switches)
    rec = p.Recorder("c", ["v(d)", "i(Cp)"], keep="none", windows=[(0.0, 4e-4)])
    with pytest.warns(RuntimeWarning, match=r"c:i\(Cp\)"):
        p.simulate(b, 4e-4, switch_fn=fn, engine="trbdf2", integrator="esdirk43",
                   recorders=[rec])
