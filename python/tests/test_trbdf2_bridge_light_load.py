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


@pytest.mark.xfail(strict=False, reason="docs/known-limitations.md: light-load bridge "
                   "recharges are missed on trbdf2 below a droop that grows with C (about "
                   "10 mV at 0.1 and 1 mF, past 20 mV at 10 mF)")
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
@pytest.mark.parametrize("R,C", [(3e5, 1e-3), (1e6, 1e-3), (1e7, 1e-3),
                                 (1e4, 1e-2), (5e3, 1e-2)])
def test_light_load_recharges_known_limitation(R, C, integrator):
    on_ref, v_ref = _run(R, C, engine="dsed")
    on, v = _run(R, C, engine="trbdf2", **({} if integrator == "trbdf2" else {"integrator": "esdirk43"}))
    assert on == on_ref and np.max(np.abs(v - v_ref)) <= 5e-5


def test_a_window_inside_one_step_is_not_jumped():
    """R = 3e5, 1 mF: 3.3 mV of overdrive opens a ~52 us forward window at each source
    peak; 100 us steps (h_max) crossed two of them with the pair reverse at t, the stage
    point and t + h (trbdf2: 8 of 10 recharges, v_C 3.29 mV low). A step whose parabola
    through those three readings peaks forward is halved: 10 of 10, v_C within 1.6e-8 V
    of dsed. On 12 of 61 ulp draws one window is still missed (9 of 10): a step from the
    window's start to its end crossed it, the pair's turn-on located and then held (the
    known limitation below). (esdirk43 takes all 10 there with or without the rule; its
    v_C stays 0.7-0.8 mV off dsed.)"""
    on_ref, v_ref = _run(3e5, engine="dsed")
    on, v = _run(3e5, engine="trbdf2")
    assert on_ref == 10
    assert on >= 9
    if on == on_ref:
        assert np.max(np.abs(v - v_ref)) <= 5e-5
