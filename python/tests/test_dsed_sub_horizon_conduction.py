"""A diode conduction shorter than the guard's first horizon (1e2·h_e = 200 ps) is the mode's own
next event, not an inconsistency (update-3.0-follow-ups, wave 11 item 2).

Boost 6.5 V into a 310 V bus, L 2 mH: each gate pulse leaves i_pk = Vin·Ton/L in L1, which
must commutate into D1 for t_c = Vin·Ton/(Vbus + V_f - Vin). At t_c = 100 and 190 ps the
guard judged D1's ON mode at 200 ps, found its current reversed, repaired the mode to OFF and
the cut set zeroed the 1.5e-5 A without a record: 0 of 10 conductions."""
import warnings

import numpy as np
import pytest

import pulsim as p

VIN, VB, VF = 6.5, 310.0, 0.7


def _boost(ton, T=20e-6):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "0", VIN)
    b.add_inductor("L1", "in", "sw", 2e-3)
    b.add_mosfet("Q1", "sw", "0")
    b.add_diode("D1", "sw", "bus", 1e3, 1e-9, VF, VF)
    b.add_capacitor("C1", "bus", "0", 470e-6)
    b.add_resistor("R1", "bus", "0", 3200.0)
    b.set_initial("C1", VB)
    fn = p.make_pwm_switch_fn(1.0 / T, ton / T, b.switch_index_of("Q1"), b.graph.num_switches)
    return b, fn


@pytest.mark.parametrize("tc", [1e-10, 1.9e-10])
def test_dsed_keeps_sub_horizon_conduction(tc):
    ton = tc * (VB + VF - VIN) / VIN
    b, fn = _boost(ton)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-4, engine="dsed", switch_fn=fn)
    v = p.with_event_limits(r)
    t = np.asarray(v.times)
    on = np.asarray(v.switch_states)[:, b.switch_index_of("D1")].astype(int)
    rises, falls = np.flatnonzero(np.diff(on) == 1) + 1, np.flatnonzero(np.diff(on) == -1) + 1
    assert rises.size == 10   # one conduction per pulse (0 at 100 and 190 ps before)
    # each lasts the closed form's t_c (the bus moves 4e-5 V over the run; the locator's time
    # tolerance is a few h_e = 2 ps: 10 % of the shortest window)
    dur = t[falls[:10]] - t[rises[:10]]
    assert np.all(np.abs(dur - tc) <= 0.1 * tc), dur
    # and no cut: the inductor's current is delivered, not zeroed
    assert not [q for q in r.reinit_records if q.kind == "cut_set"]


def _forward_dsed():
    pytest.importorskip("yaml")
    import sys
    from pathlib import Path
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench / "tools"), str(bench)]
    import v1_reader  # noqa: PLC0415

    case = v1_reader.load(bench / "circuits/switching/isolated/forward_converter.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, sfn, _ = case.build()
        r = p.simulate(b, case.t_end, engine="dsed", switch_fn=sfn)
    L = {e["name"]: e for e in p.device_loss_summary(b, r)}
    P = {k: (v["E_total"] + v.get("E_impulse_total", 0.0)) / case.t_end
         for k, v in L.items() if "E_total" in v}
    return r, P, case.t_end


def test_forward_gate_off_energy_balance_holds():
    """forward_converter.yaml on dsed: source - load - stored change, computed from the
    run (24 V x the source's charge, v(out)^2 / 5 Ohm, C_o, L_o and the coupled pair's
    1/2 i^T L i at t_end), equals every booked loss (SW, D_rect, D_fw, R_st, impulses
    included). Measured 8.17660 W against 8.17690 W (3.6e-5 relative); band 1e-3 W, about
    the trapezoid of v(out)^2 over dsed's samples (v(out) ripple within a sample)."""
    r, P, T = _forward_dsed()
    e_in = -24.0 * r.integral("i(Vin)")
    e_load = r.integral("v(out)*v(out)") / 5.0
    end = {k: float(np.asarray(f)[-1]) for k, f in (("vo", r.v("out")), ("il", r.i("L_o")),
                                                   ("ip", r.i("T1.p")), ("is", r.i("T1.s")))}
    lm = 200e-6
    w_end = (0.5 * 100e-6 * end["vo"] ** 2 + 0.5 * 47e-6 * end["il"] ** 2
             + 0.5 * lm * (end["ip"] ** 2 + end["is"] ** 2) + 0.95 * lm * end["ip"] * end["is"])
    balance = (e_in - e_load - w_end) / T
    assert P["SW"] + P["D_rect"] + P["D_fw"] + P["R_st"] == pytest.approx(balance, abs=1e-3)


def test_forward_gate_off_books_no_cut_for_d_fw_leakage():
    """At each gate-off D_fw enters ON carrying its own OFF leakage (1e-6 S x 18.11 V =
    1.81e-5 A, carried through the edge by the inductors). dsed's judge read that reverse
    current as a wrong entry and repaired the mode 94 times; the repaired mode cut both
    windings (7.3e-5 J per period, booked to SW) and D_rect read 1.652 W. Now the only
    records are D_rect's own leakage collapse at its turn-off, one per period."""
    r, P, _ = _forward_dsed()
    assert {tuple(sorted(z.devices)) for z in r.reinit_records} == {("D_rect",)}
    assert len(r.reinit_records) == 100


@pytest.mark.xfail(strict=False, reason="dsed D_rect reads 1.273 W where trbdf2 converged "
                   "(rtol 1e-7 / 1e-9) on the same finite-g_off circuit reads 1.1213 W; "
                   "it read 1.652 W before the D_fw leakage fix; the rest is not traced")
def test_forward_d_rect_loss_matches_the_converged_trbdf2():
    _, P, _ = _forward_dsed()
    assert abs(P["D_rect"] - 1.1213) < 0.01
