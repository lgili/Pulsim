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


def test_forward_gate_off_energy_splits_as_the_resolved_circuit():
    """forward_converter.yaml: at each gate-off the guard used to repair D_rect OFF with the
    primary, so the whole transformer energy was cut at once and booked to SW as an impulse.
    With D_rect left to commutate by itself, the total still closes (source - load - stored
    change = every loss, impulses included, 8.162 W for SW + D_rect on both builds) and the
    split moves to the finite-g_off circuit resolved by trbdf2 at rtol 1e-7 / 1e-9 (D_rect
    1.1213 / 1.1213 W, SW 7.0404 / 7.0409 W): D_rect 1.652 -> 1.273 W. The rest (0.15 W) is
    left: 0.062 W of it is D_rect's own opening cut, booked as its impulse."""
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
    P = {k: (v["E_total"] + v.get("E_impulse_total", 0.0)) / case.t_end for k, v in L.items() if "E_total" in v}
    assert P["SW"] + P["D_rect"] == pytest.approx(8.1623, abs=2e-3)   # the balance, both builds
    assert abs(P["D_rect"] - 1.1213) < 0.2   # 0.53 before; 0.15 now
