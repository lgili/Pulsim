"""The exact engine's interval means (wave 27): between two stored rows dsed
knows its mode's closed form, so res.avg / res.integral take the exact mean of
each interval instead of the chord. The chord read a 1.6 GHz ring that outlived
the output rule's sample cap at 2590 V for 24 V, and smooth circuits a few 1e-6
off their closed form."""
import math
import warnings

import numpy as np
import pytest

import pulsim as p


def _sim(b, t_end, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # the output cap warning of the ring
        return p.simulate(b, t_end, engine="dsed", **kw)


def _col(b, r, name):
    return np.asarray(r.states)[:, list(b.state_var_names()).index(name)]


def _switched(L, Cp, R, f, D, t_end):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_inductor("L1", "vin", "d", L)
    b.add_switch("S", "d", "gnd", 1e2, 1e-7)
    b.add_capacitor("Cp", "d", "gnd", Cp)
    if R:
        b.add_resistor("Rd", "d", "gnd", R)
    fn = p.make_pwm_switch_fn(frequency=f, duty=D, switch_idx=0,
                              num_switches=b.graph.num_switches)
    r = _sim(b, t_end, switch_fn=fn)
    i = _col(b, r, "I(L1)")
    # ∫v(d) = ∫(24 - v_L) = 24 T - L Δi: the flux oracle
    return r, 24.0 - L * (i[-1] - i[0]) / t_end


def test_ring_past_the_sample_cap_reads_its_flux_balance():
    # 24 V, 1 uH, 10 fF: the off ring outlives the 4096-sample cap
    r, oracle = _switched(1e-6, 1e-14, 0, 100e3, 0.2, 1e-4)
    assert r.interval_means is not None
    assert r.avg("v(d)") == pytest.approx(oracle, rel=1e-6)   # the chord: 2590.35


@pytest.mark.parametrize("kw, named", [
    ({}, "engine='dsed' without dt / dt_out"),
    ({"output_rtol": 1e-4}, "engine='dsed', output_rtol=..."),
])
def test_sample_cap_warning_names_what_was_passed(kw, named):
    # the cap warning named engine='exact', output_rtol=... on a run that passed neither
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_inductor("L1", "vin", "d", 1e-6)
    b.add_switch("S", "d", "gnd", 1e2, 1e-7)
    b.add_capacitor("Cp", "d", "gnd", 1e-14)
    fn = p.make_pwm_switch_fn(frequency=100e3, duty=0.2, switch_idx=0,
                              num_switches=b.graph.num_switches)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.simulate(b, 1e-4, engine="dsed", switch_fn=fn, **kw)
    cap = [str(x.message) for x in w if "sample cap" in str(x.message)]
    assert cap and all(m.startswith(f"simulate({named})") for m in cap), cap


def test_switched_rc_node_reads_its_flux_balance():
    r, oracle = _switched(10e-6, 1e-9, 1e3, 50e3, 0.3, 4e-4)
    assert r.avg("v(d)") == pytest.approx(oracle, rel=1e-6)   # the chord: rel 3.7e-6
    assert r.integral("i(Rd)") == pytest.approx(oracle * 4e-4 / 1e3, rel=1e-6)


def test_rl_step_reads_its_closed_form():
    R, L, T = 1.0, 1e-3, 5e-3
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R1", "in", "x", R)
    b.add_inductor("L1", "x", "gnd", L)
    r = _sim(b, T)
    tau = L / R
    exact = (1.0 - tau / T * (1.0 - math.exp(-T / tau))) / R
    assert r.avg("i(L1)") == pytest.approx(exact, rel=1e-6)


def test_sine_driven_rc_closes_its_charge_balance():
    # ∫ i(R1) dt = C Δv(c): the source's share of each mean is its 3-point
    # Gauss-Legendre mean (degree 5), the state's the closed form
    R, C, T = 100.0, 1e-6, 1e-3
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 3e3)
    b.add_resistor("R1", "in", "c", R)
    b.add_capacitor("C1", "c", "gnd", C)
    r = _sim(b, T)
    vc = np.asarray(r.v("c"))
    assert r.integral("i(R1)") == pytest.approx(C * (vc[-1] - vc[0]), rel=1e-6)


def test_means_are_computed_on_first_read_and_free_the_result():
    # wave 28: computing them in simulate() cost 1.25-1.50x its wall on four
    # references; a run that never reads an average now pays a flag per row
    import gc
    import weakref
    R, L, T = 1.0, 1e-3, 5e-3
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R1", "in", "x", R)
    b.add_inductor("L1", "x", "gnd", L)
    r = _sim(b, T)
    assert "_interval_means_lazy" in r.__dict__   # nothing computed yet
    im = r.interval_means
    assert im is not None and "_interval_means_lazy" not in r.__dict__
    assert r.interval_means["states"].shape == im["states"].shape   # kept, not recomputed
    tau = L / R
    assert r.avg("i(L1)") == pytest.approx((1.0 - tau / T * (1.0 - math.exp(-T / tau))) / R, rel=1e-6)
    r2 = _sim(b, T)   # unread: the pending computation does not keep the result alive
    ref = weakref.ref(r2)
    del r2
    gc.collect()
    assert ref() is None


def test_a_failed_first_read_keeps_the_means_for_the_next():
    # the getter dropped the pending computation before running it: an
    # interrupted first read left every later one on the chord (-4.9e-6 here)
    R, L, T = 1.0, 1e-3, 5e-3
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R1", "in", "x", R)
    b.add_inductor("L1", "x", "gnd", L)
    r = _sim(b, T)
    fill, calls = r._interval_means_lazy, []

    def interrupted_once(res):
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        fill(res)

    r._interval_means_lazy = interrupted_once
    with pytest.raises(KeyboardInterrupt):
        r.interval_means
    tau = L / R
    assert r.avg("i(L1)") == pytest.approx((1.0 - tau / T * (1.0 - math.exp(-T / tau))) / R, rel=1e-9)
    assert len(calls) == 2 and "_interval_means_lazy" not in r.__dict__
