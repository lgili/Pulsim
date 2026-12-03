"""p_in on the fixed-step engine (add-design-optimization-workflow
DECISIONS 29; probe probes/pin_quadrature.py).

A DCM buck on `steady=SteadySpec(method='pss')`, `engine='pwl'` at T/200
read p_in 1.0 % high: the sample at a gate edge holds the left limit,
and the source current, integrated straight across the edge, charged
half a step of the switch's peak current to the step after it. The
states are exact (p_out within 1e-7); the efficiency never read p_in.
Each side of the edge is now integrated separately."""

import pytest

import pulsim as p
from pulsim.design import Evaluator, SteadySpec

T = 1e-5
DESIGN = dict(L=20e-6, R=50.0)


def buck(d):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "x", d["L"])
    b.add_resistor("RLs", "x", "vout", 0.01)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", d["R"])
    return b, p.make_pwm_switch_fn(1 / T, 0.5, b.switch_index_of("S"),
                                   b.graph.num_switches)


@pytest.fixture(scope="module")
def exact():
    r = Evaluator(buck, period=T, loads=("RL",),
                  steady=SteadySpec(method="pss")).evaluate(DESIGN)
    assert r.counters["route"] == "pss/dsed"
    return r


def _pwl(n, method="pss"):
    return Evaluator(buck, period=T, loads=("RL",), engine="pwl",
                     options={"dt": T / n},
                     steady=SteadySpec(method=method)).evaluate(DESIGN)


def test_p_in_on_the_fixed_step_pss_route_is_second_order(exact):
    e = {}
    for n in (200, 800):
        r = _pwl(n)
        assert r.status == "ok" and r.counters["route"] == "pss/pwl"
        e[n] = abs(r.kpis["p_in"] / exact.kpis["p_in"] - 1)
        # the balance closes (it was 9.9e-3 at T/200)
        assert abs(r.counters["energy_residual"]) < 1e-6
    assert e[200] < 1e-6                     # measured 1.5e-7 (was 1.0e-2)
    assert e[200] / e[800] > 8               # measured 16: O(h^2)


def test_the_efficiency_never_read_p_in(exact):
    # the claim checked: efficiency is p_out / (p_out + losses), equal to
    # the exact route's within 1e-8 at T/200
    r = _pwl(200)
    assert abs(r.kpis["efficiency"] - exact.kpis["efficiency"]) < 1e-8


def test_the_transient_route_keeps_its_own_balance():
    # there the step ending at an edge ran with the new mask at its end
    # (the engine's first order, docs/known-limitations.md): the samples'
    # trapezoid is that step's energy; no correction, the balance closes
    r = _pwl(200, method="transient")
    assert r.status == "ok"
    assert abs(r.counters["energy_residual"]) < 1e-6


def test_a_schedule_that_does_not_advance_turns_the_correction_off():
    # review of slice 6: _gate_edges looped a million times on
    # next_edge_after(t) == t and inserted a million duplicate points
    from types import SimpleNamespace as NS

    from pulsim import design
    stuck = NS(next_edge_after=lambda t: max(t, 0.0))
    assert design._gate_edges(stuck, 0.0, T) is None
    _b, sf = buck(DESIGN)
    sf_, edges = design._gate_edges(sf, 0.0, 2 * T)
    assert sf_ is sf and edges == pytest.approx([0.0, T / 2, T, 1.5 * T, 2 * T])


def _coss_buck(d):
    """``buck`` with 1 nF across the switch (C_oss): under the restart rule the
    turn-off step starts its lines from a quadrature start, not the state."""
    b, sf = buck(d)
    b.add_capacitor("Coss", "vin", "sw", 1e-9)
    return b, sf


_RULE = dict(discontinuity_restart=True, enable_substep_state_correction=True,
             control_tick="state", device_path="interface")   # the release's pwl options


def test_p_in_takes_the_restart_rules_quadrature_starts():
    """CCM (R = 5 ohm). p_in read from the right limits took each turn-off step as a line from
    the pre-edge source current, while C_oss (1 nF) charges in ~3 ns: the
    balance residual read 6.2e-3 (T/200) and 3.1e-3 (T/400), first order.
    From the quadrature starts (as res.avg reads it): 1.005e-3 and 1.001e-3,
    no longer moving with dt. What is left is the turn-on collapse of the
    1 nF, which design's balance does not book (E_impulse;
    docs/known-limitations.md): C·V²/2 per period, 2.88e-7 J x 100 kHz =
    1.00e-3 of p_in here (a 10 % band)."""
    res, p_in = {}, {}
    for n in (200, 400):
        r = Evaluator(_coss_buck, period=T, loads=("RL",), engine="pwl",
                      options={"dt": T / n, **_RULE},
                      steady=SteadySpec(method="transient")).evaluate(dict(L=20e-6, R=5.0))
        assert r.status == "ok"
        res[n], p_in[n] = r.counters["energy_residual"], r.kpis["p_in"]
    assert abs(p_in[200] / p_in[400] - 1) < 1e-5            # was 3.1e-3
    impulse = 0.5 * 1e-9 * 24.0 ** 2 / T / p_in[400]
    for n in (200, 400):
        assert res[n] == pytest.approx(impulse, rel=0.1), (n, res[n], impulse)
