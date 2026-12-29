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

import math
import warnings

import pytest

import pulsim as p

# engine='dsed' at dt 1 ns over [0, 1 ms] (review_2026-12-28a/work/d_capbank_10u.json)
DSED_E_S, DSED_E_D, DSED_Q = 0.22866406375681853, 0.02286640636538183, 0.011521352595503605


def _bank(parallel=False, rx=False, rl=False):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 100.0)
    b.add_resistor("Rc", "in", "a", 1.0)
    b.add_capacitor("C1", "a", "gnd", 100e-6, 100.0)
    b.add_switch("S", "a", "b", 1e2, 1e-9)
    if rx:   # an explicit series resistor between S and D
        b.add_resistor("Rx", "b", "m", 5e-3)
        b.add_diode("D", "m", "c", 1e3, 1e-9)
        if rl:   # a branch point at m the series pass cannot pass
            b.add_resistor("Rl", "m", "gnd", 50.0)
    else:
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


# engine='dsed' at dt 1e-8 over [0, 20 us] (review_2026-12-28a5/work/dsed.json, case sRd)
DSED_RX = {"S": 0.1569302759541196, "Rx": 0.07846513792555977, "D": 0.015693027585111922}


def test_a_series_resistor_in_the_loop_gets_its_share():
    """Review 2026-12-28a5: with Rx 5 mOhm between S and D the record named S alone with
    energies=[dW] (0.248 J, as if derived): loop_charges carries no charge through a
    resistor, so D read 0 and was skipped. The charge is now carried through the series
    nodes: S, Rx and D share dW 10 : 5 : 1."""
    b, sw, r = _bank(rx=True)
    rec = _closure(r)
    shares = dict(zip(rec.energy_devices, rec.energies))
    assert set(shares) == {"S", "Rx", "D"}
    assert sum(shares.values()) == pytest.approx(rec.dW, rel=1e-12)
    assert shares["S"] / shares["D"] == pytest.approx(10.0, rel=1e-9)
    assert shares["Rx"] / shares["D"] == pytest.approx(5.0, rel=1e-9)
    q = dict(zip(rec.devices, rec.charges))
    assert q["Rx"] == pytest.approx(q["S"], rel=1e-12) and q["D"] == pytest.approx(q["S"], rel=1e-2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summ = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sw, t_to=20e-6)}
    for name, exact in DSED_RX.items():
        # pwl 0.15498 / 0.07749 / 0.015498 J: the loop's tau is 1/12 of the step (~1.3 % low)
        assert summ[name]["E_impulse_total"] == pytest.approx(exact, rel=2e-2), name


@pytest.mark.parametrize("dt", [1e-7, 3e-7, 1 / 3e6, 1e-5, 2e-5, 1e-9, 7e-8])
def test_t_end_on_the_grid_does_not_warn(dt):
    """Review 2026-12-28a5: the off-grid warning (1e-9*dt) fired on 10 of 217 on-grid
    t_end built by summing dt (dt = 1/3e6, N = 12345: 2.5e-9*dt past the point). The band
    is the engine's own split_snap*dt = 1e-6*dt. A product or a literal never warns; a sum
    warns exactly when the engine's last grid point misses it by more than the band (past
    ~1e6 terms a sum drifts by 1e-5..1e-3*dt: that is real; a sum short of a point by more
    than the engine's 1e-9*dt pad makes it stop one step early: that is real too)."""
    from pulsim import _pulsim as m

    def warns(t_end):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m._run_options_kw(t_end, dt, "pwl", 0.0)
        return any("grid point" in str(x.message) for x in w)

    for n in (1, 3, 10, 77, 1000, 12345, 10**5, 333333, 10**6, 1234567, 10**7):
        assert not warns(n * dt), ("product", n)
        if dt != 1 / 3e6:   # a typed decimal (1/3e6 has none)
            assert not warns(float(f"{n * dt:.15g}")), ("literal", n)
    s, k = 0.0, 0
    for n in (10, 1000, 12345, 10**5, 10**6, 10**7):
        while k < n:
            s += dt
            k += 1
        t_last = math.floor(s / dt + 1e-9) * dt   # the engine's last grid point
        # (a sum short of the point by > 1e-9*dt loses the engine's last step: told, rightly)
        assert warns(s) == (s - t_last > 1e-6 * dt), ("sum", n, s / dt - n)
        if s / dt - n > 0 and n <= 10**5:   # the review's case: 2.5e-9*dt past, dt = 1/3e6
            assert not warns(s), ("sum", n)
    for frac in (0.5, 1e-4, 2e-6):   # truly off the grid: told
        assert warns((1000 + frac) * dt)


def test_a_window_to_a_summed_t_end_reads_a_number():
    """The summed t_end lands 2.5e-9*dt past the last sample: res.avg read NaN."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R", "in", "x", 1.0)
    b.add_capacitor("C", "x", "gnd", 1e-6, 0.0)
    dt, s = 1 / 3e6, 0.0
    for _ in range(12345):
        s += dt
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # no off-grid warning either
        r = p.simulate(b, s, engine="pwl", dt=dt)
    assert r.avg("v(x)", 0.0, s) == r.avg("v(x)")
    assert math.isfinite(r.integral("v(x)", 0.0, s))


def test_a_loop_the_series_pass_cannot_close_is_not_booked():
    """Review of wave 64a-6: Rl 50 Ohm from m to ground stopped the series pass at Rx; S
    and Rx then shared all of dW (S 0.1653 J, Rx 0.0826 J) and D got nothing (dsed 0.157 /
    0.0785 / 0.0157 J). An open end (a node without a capacitor whose named charges do not
    balance) now leaves the record unbooked: dW stays the cause's."""
    _, _, r = _bank(rx=True, rl=True)
    rec = _closure(r)
    assert list(rec.energies) == []


# engine='dsed' at dt 10 ns over [0, 20 us] (review_2026-12-29a6/work/attack_c*.json)
DSED_RETURN = {
    "c2_return": {"S": 0.15695098662530715, "D": 0.015695098652230746, "Rx": 0.07843279400959104},
    "c2_top": {"S": 0.15695098662530715, "D": 0.015695098652230746, "Rx": 0.07843279400959104},
    "c1_return": {"S": 0.15795377619582235, "D": 0.015795377609282284, "Rx": 0.07696213082241347},
}


def _bank_esr(where, ry=False):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 100.0)
    b.add_resistor("Rc", "in", "a", 1.0)
    if where == "c1_return":
        b.add_capacitor("C1", "a", "g1", 100e-6, 100.0)
        b.add_resistor("Rx", "g1", "gnd", 5e-3)
    else:
        b.add_capacitor("C1", "a", "gnd", 100e-6, 100.0)
    b.add_switch("S", "a", "b", 1e2, 1e-9)
    b.add_diode("D", "b", "c", 1e3, 1e-9)
    if where == "c2_return":
        b.add_capacitor("C2", "c", "g2", 100e-6, 0.0)
        b.add_resistor("Rx", "g2", "gnd", 5e-3)
        if ry:   # a second resistor in the return: the leg is no longer one series path
            b.add_resistor("Ry", "g2", "gnd", 5e-3)
    elif where == "c2_top":
        b.add_resistor("Rx", "c", "x", 5e-3)
        b.add_capacitor("C2", "x", "gnd", 100e-6, 0.0)
    else:
        b.add_capacitor("C2", "c", "gnd", 100e-6, 0.0)
    b.add_resistor("R2", "c", "gnd", 50.0)
    sw = p.make_pwm_switch_fn(500.0, 0.6, b.switch_index_of("S"), b.graph.num_switches, 10.3e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine="pwl", dt=10e-6, switch_fn=sw)
        summ = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sw, t_to=20e-6)}
    return r, summ


@pytest.mark.parametrize("where", sorted(DSED_RETURN))
def test_a_resistor_in_a_capacitors_own_leg_gets_its_share(where):
    """Review 2026-12-29a6 (R3): a resistor between a capacitor and ground (an ESR in the
    return leg), or between the diode and C2, sat at a node the series pass did not walk
    (a capacitor is there), so S and D shared all of dW as if derived: C2's return S
    0.2255 / D 0.02255 / Rx 0.00003 J for dsed's 0.15695 / 0.01570 / 0.07843 J. The
    capacitor's jump at that node is the resistor's charge: S, Rx and D share 10 : 5 : 1."""
    r, summ = _bank_esr(where)
    rec = _closure(r)
    shares = dict(zip(rec.energy_devices, rec.energies))
    assert set(shares) == {"S", "Rx", "D"}
    assert sum(shares.values()) == pytest.approx(rec.dW, rel=1e-9)
    assert shares["Rx"] / shares["D"] == pytest.approx(5.0, rel=1e-9)
    for name, exact in DSED_RETURN[where].items():
        # pwl shares dW by resistance; the loop's tau is 1/12 of the step and Rc's recharge
        # passes C1's leg too (measured -1.4 .. +1.2 %); the defect was +44 % on S
        assert summ[name]["E_impulse_total"] == pytest.approx(exact, rel=2.5e-2), name


def test_a_return_leg_the_walk_cannot_follow_is_not_booked():
    """Two resistors from C2's return node to ground: its jump is carried by no single
    named element, so the path is not found and nothing is shared (devices named only)."""
    r, summ = _bank_esr("c2_return", ry=True)
    rec = _closure(r)
    assert list(rec.energies) == []
    assert not summ["Rx"].get("E_impulse_total") and not summ["Ry"].get("E_impulse_total")
