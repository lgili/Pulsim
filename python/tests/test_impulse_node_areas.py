"""An inductor cut's spike is part of a node voltage's average and integral.

When a switch interrupts an inductor current within an instant (pwl's restart rule,
dsed's fast-mode projection), the switch-node voltage carries an impulse whose area
is the cut's flux jump. No stored row carries it, so before this change res.avg of
v(sw_drain) on the flyback references read 14.41 V (pwl) / 19.45 V (dsed) where flux
balance of the transformer gives 24 - lambda_p(T)/T = 24.000 V. The records now carry
the volt-seconds at every node (ReinitRecord.area_nodes / areas) and res.avg /
res.integral add them, as they add a capacitor loop's charge to i(X).

Oracle: flux balance of the primary from a start at rest, avg v(sw_drain) =
24 - (L1*ip(T) + M*is(T))/T, from the run's own end state (no stored-row integral).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path[:0] = [str(BENCH), str(BENCH / "tools")]
import v1_reader  # noqa: E402

CIR = {"flyback_converter": (100e-6, 95e-6), "forward_converter": (200e-6, 190e-6),
       "synchronous_flyback": (100e-6, 95e-6)}
ENG = {"dsed": {}, "pwl": {"dt": 1e-7}}


def _run(name, eng):
    case = v1_reader.load(BENCH / f"circuits/switching/isolated/{name}.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, sfn, _ = case.build()
        r = p.simulate(b, case.t_end, engine=eng, switch_fn=sfn, t_start=case.t_start, **ENG[eng])
    return case, b, r


@pytest.mark.parametrize("eng", list(ENG))
@pytest.mark.parametrize("name", list(CIR))
def test_switch_node_average_closes_the_flux_balance(name, eng):
    L1, M = CIR[name]
    case, b, r = _run(name, eng)
    names = list(b.state_var_names())
    x = np.asarray(r.states)[-1]
    lam = L1 * x[names.index("I(T1.p)")] + M * x[names.index("I(T1.s)")]
    T = case.t_end - case.t_start
    assert float(r.avg("v(sw_drain)")) == pytest.approx(24.0 - lam / T, abs=2e-3)
    assert float(r.integral("v(sw_drain)")) == pytest.approx(24.0 * T - lam, abs=2e-3 * T)



def test_dsed_forward_converter_books_every_turn_off_jump():
    """Each SW turn-off collapses the 10 ps leakage mode (3.56 A -> 0.41 A); the jump moved
    less than 1e-3 of the circuit's vs*g_on current scale (4800 A), so 99 of 100 wrote no
    record and 3.7 W left the ledger (booked 13.63 W). Oracle: source energy minus the
    energy stored at t_end (T1 with its mutual term, C_out, L_o), from a start at rest."""
    case, b, r = _run("forward_converter", "dsed")
    names = list(b.state_var_names())
    x = np.asarray(r.states)[-1]
    ip, is_ = x[names.index("I(T1.p)")], x[names.index("I(T1.s)")]
    w_end = (0.5 * 200e-6 * (ip**2 + is_**2) + 190e-6 * ip * is_
             + 0.5 * 100e-6 * x[names.index("V(out)")] ** 2
             + 0.5 * 47e-6 * x[names.index("I(L_o)")] ** 2)
    T = case.t_end - case.t_start
    oracle = (24.0 * float(r.avg("i(T1.p)")) * T - w_end) / T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        booked = sum(e.get("P_avg", 0) + e.get("P_impulse_avg", 0) for e in p.device_loss_summary(b, r))
    assert sum(rec.kind == "cut_set" for rec in r.reinit_records) == 100
    assert booked == pytest.approx(oracle, rel=1e-4)

def _rl_cut():
    # V 12 - R 10 - L 100u - n - Q (no diode), Q opens at 5 us with i(L) = 0.4722 A
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_resistor("R", "in", "m", 10.0)
    b.add_inductor("L", "m", "n", 100e-6)
    b.add_mosfet("Q", "n", "gnd")
    k, nsw = b.switch_index_of("Q"), b.graph.num_switches

    def fn(t):
        s = p.SwitchStateMask(nsw)
        s.set(k, t < 5e-6)
        return s
    return b, fn


@pytest.mark.parametrize("eng", list(ENG))
def test_cut_record_puts_the_flux_on_the_open_node(eng):
    """The walk from ground: R and the source hold no area, L holds L*Δi, the OFF
    MOSFET decides nothing, so v(n) takes +L*i(5 us) and v(m), v(in) none."""
    b, fn = _rl_cut()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-5, switch_fn=fn, engine=eng, **ENG[eng])
    (rec,) = [q for q in r.reinit_records if q.kind == "cut_set"]
    i0 = 12.0 / 10.0 * (1.0 - np.exp(-5e-6 * 10.0 / 100e-6))   # the RL rise to 5 us
    area = dict(zip(rec.area_nodes, rec.areas))
    assert set(area) == {"n"}
    assert area["n"] == pytest.approx(100e-6 * i0, rel=1e-3)


@pytest.mark.parametrize("eng", list(ENG))
def test_cut_at_a_window_boundary_belongs_to_the_window_that_starts_there(eng):
    """pwl stores the 5 us cut at 4.9999999999999996e-6 and dsed at 5.000000000000001e-6;
    read by a bare a <= t < b, pwl's [0, 5 us] took the cut's -L*i and read 2.4e-12 V*s,
    its [5 us, 10 us] 0. Oracle: int v_L = L*di, +L*i(5 us) up to the cut, -L*i(5 us)
    from it (the spike), and the two windows add up to the whole."""
    b, fn = _rl_cut()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-5, switch_fn=fn, engine=eng, **ENG[eng])
    li = 100e-6 * 12.0 / 10.0 * (1.0 - np.exp(-5e-6 * 10.0 / 100e-6))
    w1, w2 = r.integral("v(m, n)", 0.0, 5e-6), r.integral("v(m, n)", 5e-6, 1e-5)
    assert w1 == pytest.approx(li, rel=1e-3)
    assert w2 == pytest.approx(-li, rel=1e-3)
    assert w1 + w2 == pytest.approx(r.integral("v(m, n)"), abs=1e-6 * li)
