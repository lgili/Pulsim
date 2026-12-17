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
