"""A diode turn-off into OFF leaks: the right-limit row reads the slow manifold only where the
leak mode is a jump at the run's resolution (update-3.0-follow-ups, wave 10).

After a DCM turn-off the inductor is fed by OFF leaks only: an RL mode of tau = L·Σg_off. The
exact engine collapses it (row v(sw) = the far end's, the leak current) when tau is below
kParasiticFraction (1e-6) of the time between the surrounding time events (5 us here: 5e-12
s); a slower mode is resolved and its row keeps the held current. pwl's leak1 row (1aace277)
collapsed every leak current, also at g_off 1e-7 .. 1e-3 S (tau 1e-11 .. 1e-7 s, a jump of
i(L) from 4.8e-8 to -0.023 A at 1e-3 S); trbdf2 / esdirk43 held the current at every g_off
(v(sw) 0 V where dsed reads v(vout) at g_off 1e-9). Every engine now takes dsed's rule."""
import warnings

import numpy as np
import pytest

import pulsim as p


def _buck(g):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_mosfet("Q1", "vin", "sw")
    b.add_diode("D1", "gnd", "sw", 1e3, g)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 30.0)
    return b, "sw", "vout"


def _boost(g):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 12.0)
    b.add_inductor("L", "in", "sw", 100e-6)
    b.add_mosfet("Q1", "sw", "gnd")
    b.add_diode("D1", "sw", "out", 1e3, g)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", 200.0)
    return b, "sw", "in"


_KW = {"pwl": dict(engine="pwl", dt=1e-6), "trbdf2": dict(engine="trbdf2"),
       "esdirk43": dict(engine="trbdf2", integrator="esdirk43"), "dsed": dict(engine="dsed")}


def _rows(fac, g, eng):
    """(v(a) - v(c), i(L) left, i(L) right) at every D1 turn-off right-limit row (Q1 OFF)."""
    b, a, c = fac(g)
    q, d = b.switch_index_of("Q1"), b.switch_index_of("D1")
    fn = p.make_pwm_switch_fn(100e3, 0.5, q, b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = p.with_event_limits(p.simulate(b, t_end=1e-3, switch_fn=fn, **_KW[eng]))
    t = np.asarray(w.times)
    ss = np.asarray(w.switch_states).reshape(len(t), -1)
    j = np.flatnonzero((ss[:-1, d] > 0) & (ss[1:, d] == 0) & (ss[1:, q] == 0)
                       & np.isclose(t[1:], t[:-1], rtol=1e-12, atol=0.0)) + 1
    il = np.asarray(w.i("L"))
    return np.asarray(w.v(a))[j] - np.asarray(w.v(c))[j], il[j - 1], il[j]


@pytest.mark.parametrize("g", [1e-9, 1e-8, 1e-7, 1e-5, 1e-3])
@pytest.mark.parametrize("fac", [_buck, _boost], ids=["buck", "boost"])
@pytest.mark.parametrize("eng", ["pwl", "trbdf2", "esdirk43"])
def test_leak_mode_right_limit_follows_the_exact_engine(eng, fac, g):
    gap, il_l, il_r = _rows(fac, g, eng)
    ref, _, ref_r = _rows(fac, g, "dsed")
    assert gap.size > 10 and ref.size > 40   # (pwl gives some in-step turn-offs no row: 18..28 of 58)
    # the collapsed rows read 0 to round-off (dsed 2e-8 V), the held ones -23.08 .. +35.41 V
    # (those depend on each turn-off's located instant, and pwl rows only some: 1 %)
    tol = max(1e-3 * 24.0, 1e-2 * np.max(np.abs(ref)))
    assert abs(gap.min() - ref.min()) < tol and abs(gap.max() - ref.max()) < tol, (
        gap.min(), gap.max(), ref.min(), ref.max())
    if np.max(np.abs(ref)) > 1.0:   # a resolved mode: no current jump (pwl's read -0.023 A)
        if eng == "pwl":   # its left row is the step's interpolation, not the located state
            assert np.max(np.abs(il_r)) <= 1.01 * np.max(np.abs(ref_r)), (il_r.min(), il_r.max())
        else:
            assert np.max(np.abs(il_r - il_l)) <= 1e-6 * np.max(np.abs(il_l)), np.max(np.abs(il_r - il_l))
