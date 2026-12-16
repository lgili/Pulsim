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
    if (name, eng) == ("forward_converter", "dsed"):
        pytest.xfail("dsed books 1 of the forward converter's 100 turn-off jumps as a record "
                     "(update-3.0-follow-ups: the others are not projections)")
    L1, M = CIR[name]
    case, b, r = _run(name, eng)
    names = list(b.state_var_names())
    x = np.asarray(r.states)[-1]
    lam = L1 * x[names.index("I(T1.p)")] + M * x[names.index("I(T1.s)")]
    T = case.t_end - case.t_start
    assert float(r.avg("v(sw_drain)")) == pytest.approx(24.0 - lam / T, abs=2e-3)
    assert float(r.integral("v(sw_drain)")) == pytest.approx(24.0 * T - lam, abs=2e-3 * T)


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
