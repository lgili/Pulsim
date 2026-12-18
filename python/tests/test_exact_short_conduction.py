"""The exact engine keeps a diode conduction shorter than the judge's wide horizon.

Boost (6.5 V, 2 mH, MOSFET, PWL diode into a 470 uF bus preset to 310 V): at the gate's
turn-off the inductor's 8.29 mA commutates into the diode and falls to zero in
8.29 mA * 2 mH / 304 V = 54.5 ns. With no declared period (a plain switch_fn) the
mode judge's second horizon is 1e4 * h_e = t_end / 1000: from t_end = 55 us it reached
past that zero, read the ON mode's reverse current there as a violation, repaired the
diode to OFF and the cut set zeroed the inductor current at the edge (a 'cut_set'
re-initialisation per period, no diode event). pwl at 1 ns and trbdf2 resolve the
54.5 ns conduction at every t_end.
"""
import warnings

import numpy as np
import pytest

import pulsim as p

VIN, L, TON, T = 6.5, 2e-3, 2.55e-6, 20e-6


def _boost():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "0", VIN)
    b.add_inductor("L1", "in", "sw", L)
    b.add_mosfet("Q1", "sw", "0")
    b.add_diode("D1", "sw", "bus", 1e3, 1e-9, 0.7, 0.7)
    b.add_capacitor("C1", "bus", "0", 470e-6)
    b.add_resistor("R1", "bus", "0", 3200.0)
    b.set_initial("C1", 310.0)
    on = p.SwitchStateMask(b.graph.num_switches)
    on.set(b.switch_index_of("Q1"), True)
    off = p.SwitchStateMask(b.graph.num_switches)
    return b, (lambda t: on if (t % T) < TON else off)


_LCP_DROPS = pytest.mark.xfail(strict=True, reason=(
    "explicit 'lcp' drops it from t_end = 55 us: pass 0 of ModeSelector::select leaves D1 a "
    "tie and the widened pass at 1e4*h_e (past the 54.5 ns zero) decides it OFF (tasks.md)"))


@pytest.mark.parametrize("t_end,mode_selection", [
    *((t, None) for t in (20e-6, 54e-6, 55e-6, 200e-6)),
    (20e-6, "lcp"), (54e-6, "lcp"),
    pytest.param(55e-6, "lcp", marks=_LCP_DROPS), pytest.param(200e-6, "lcp", marks=_LCP_DROPS),
])
def test_a_short_diode_conduction_is_resolved(t_end, mode_selection):
    b, fn = _boost()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, engine="exact", switch_fn=fn, mode_selection=mode_selection)
    assert not [q for q in r.reinit_records if q.kind == "cut_set"]
    t, i = np.asarray(r.times), np.asarray(r.i("L1"))
    k = np.flatnonzero(t >= TON)[0]
    # the row after the edge still carries the current (no jump to zero): it falls at
    # (V_bus + V_f - Vin) / L = 1.52e5 A/s over the 2 ps to that row ...
    assert i[k] > 8e-3 and abs(i[k + 1] - i[k]) <= 1.6e5 * (t[k + 1] - t[k])
    # ... and the diode's turn-off is the next row, at the current's zero
    # (di/dt = -(V_bus + V_f - Vin) / L, the bus held by 470 uF; R_on drop 8 uV)
    assert t[k + 2] - TON == pytest.approx(i[k] * L / (310.0 + 0.7 - VIN), rel=2e-3)
    assert abs(i[k + 2]) < 1e-5
