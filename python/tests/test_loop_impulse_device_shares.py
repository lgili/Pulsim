"""``pwl``: a capacitor loop closed inside one step names every device with its share.

A switch closing a charged 100 uF bank onto an uncharged one through S (10 mOhm) and a
diode D (1 mOhm) relaxes in tau = 0.55 us, inside one 10 us step: the restart records the
closure (``capacitor_loop``, dW = 0.2486 J). The record named S alone and the loss summary
booked all of dW to S's ``E_impulse_total``: D got nothing. ``dsed`` resolves the
transient: S 0.22866 J, D 0.022866 J (the 10:1 ratio of the on-resistances of one series
path). The record now names every dissipating device with its share, booked to each
device's ``E_impulse_total``; ``E_total`` keeps meaning the regular part (unchanged). A loop
whose share cannot be derived (parallel paths) names them without shares and leaves dW to
its cause, as before. ``res.avg`` / ``res.integral`` of ``p(X)`` keep the regular part and
warn once, naming the excluded energy.
"""

from __future__ import annotations

import warnings

import pytest

import pulsim as p

# engine='dsed' at dt 1 ns over [0, 1 ms] (review_2026-12-28a/work/d_capbank_10u.json)
DSED_E_S, DSED_E_D, DSED_Q = 0.22866406375681853, 0.02286640636538183, 0.011521352595503605


def _bank(parallel=False):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 100.0)
    b.add_resistor("Rc", "in", "a", 1.0)
    b.add_capacitor("C1", "a", "gnd", 100e-6, 100.0)
    b.add_switch("S", "a", "b", 1e2, 1e-9)
    b.add_diode("D", "b", "c", 1e3, 1e-9)
    if parallel:
        b.add_diode("D2", "b", "c", 5e2, 1e-9)
    b.add_capacitor("C2", "c", "gnd", 100e-6, 0.0)
    b.add_resistor("R2", "c", "gnd", 50.0)
    sw = p.make_pwm_switch_fn(500.0, 0.6, b.switch_index_of("S"), b.graph.num_switches, 10.3e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine="pwl", dt=10e-6, switch_fn=sw)
    return b, sw, r


def _closure(r):
    recs = [q for q in r.reinit_records if q.kind == "capacitor_loop" and q.t < 20e-6]
    assert len(recs) == 1, [(q.t, q.kind) for q in r.reinit_records]
    return recs[0]


def test_the_series_loop_record_splits_dw_by_resistance():
    _, _, r = _bank()
    rec = _closure(r)
    shares = dict(zip(rec.energy_devices, rec.energies))
    assert set(shares) == {"S", "D"}
    assert shares["S"] / shares["D"] == pytest.approx(10.0, rel=1e-9)
    assert shares["S"] + shares["D"] == pytest.approx(rec.dW, rel=1e-12)
    # D carries the loop's charge too (it was not on the record: i(D) missed it)
    q = dict(zip(rec.devices, rec.charges))
    # (its end reads C2's jump, S's C1's: the step's slow motion at the ends, 0.5 % apart)
    assert q["D"] == pytest.approx(q["S"], rel=1e-2)


def test_each_device_books_its_share_as_impulse_and_e_total_stays_regular():
    b, sw, r = _bank()
    rec = _closure(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summ = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sw)}
    # the loop's tau is 1/18 of the step: the method's own error stays (~1 %); before,
    # S took all 0.2486 J and D 0 J
    assert summ["S"]["E_impulse_total"] == pytest.approx(DSED_E_S, rel=2e-2)
    assert summ["D"]["E_impulse_total"] == pytest.approx(DSED_E_D, rel=2e-2)
    assert summ["S"]["E_impulse_total"] + summ["D"]["E_impulse_total"] == pytest.approx(rec.dW, rel=1e-9)
    # E_total is the regular part: far below the closure (7.7e-4 J on S)
    assert summ["S"]["E_total"] < 1e-2 * rec.dW
    assert r.integral("i(D)") == pytest.approx(DSED_Q, rel=2e-2)   # before: 0.00655 C


def test_a_power_reading_warns_once_naming_the_excluded_energy():
    b, sw, r = _bank()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e1 = r.integral("p(D)")
        r.avg("p(D)")
        r.integral("p(D)", 0.5e-3, 1e-3)   # no record in it: no warning either way
    msgs = [str(x.message) for x in w if issubclass(x.category, RuntimeWarning) and "'D'" in str(x.message)]
    assert len(msgs) == 1, msgs
    assert "E_impulse_total" in msgs[0]
    assert e1 < 1e-2 * DSED_E_D   # the reading itself keeps the regular part (unchanged)


def test_parallel_paths_name_the_devices_without_shares():
    b, sw, r = _bank(parallel=True)
    rec = _closure(r)
    assert {"D", "D2"} <= set(rec.energy_devices)
    assert list(rec.energies) == []          # not derived: the record says so
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summ = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sw)}
    # dW stays the cause's impulsive category, outside E_total (nothing invented)
    assert summ["S"]["E_impulse_total"] == pytest.approx(rec.dW, rel=1e-9)
    assert summ["S"]["E_total"] < 0.1 * rec.dW
