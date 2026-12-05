"""`pulsim.design`: shooting on trbdf2 with an explicit rtol, and the
extremum reading of the ripple KPIs.

1. `periodic_steady_state(engine='trbdf2')` takes the run noise of the
   difference Jacobian as the requested rtol: at 1e-5 that is a band of
   100 x 1e-5 / 1e-4 = 10 around multiplier 1, so every orbit read
   "I - M is singular" (DCM / CCM / pin_quadrature bucks). The Jacobian's
   multipliers were 3e-6 from the exact ones. A band wider than the
   default route's (1e-4) is now measured from the run: 100 x
   |M(10h) - M(h)| in the states' frame (DCM buck at rtol 1e-5: 2.8e-3).
2. `ripple_*` took the vertex of the parabola through the three samples
   around the extremum. Across a corner it overshoots: a PWM source on
   trbdf2 read `ripple_i.L` 1.0e-3 high (the engine's restart step
   5e-13 s after the edge); a commutation inside the three samples
   (DCM inductor current on trbdf2) 7.6e-3. The sample is read there;
   smooth extrema keep the vertex.

Oracles: exact `pss` on `dsed`; closed forms for the sine circuits."""

import math
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim import periodic_steady_state
from pulsim.design import Evaluator, SteadySpec

T = 1e-5


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def dcm_buck(d):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", d.get("R", 50.0))
    return b, p.make_pwm_switch_fn(1 / T, d.get("D", 0.3),
                                   b.switch_index_of("S"),
                                   b.graph.num_switches)


def pwm_source(d):
    b = p.CircuitBuilder()
    b.add_pwm_voltage_source("V", "a", "gnd", 24.0, 0.0, 1 / T, 0.4, 0.0)
    b.add_inductor("L", "a", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 5.0)
    return b, None


def sine_rc(d):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 10.0, 1 / T)
    b.add_resistor("R", "a", "vout", 10.0)
    b.add_capacitor("C", "vout", "gnd", 0.2e-6)
    return b, None


C_RLC = 1 / ((2 * math.pi * 1.1e5) ** 2 * 100e-6)


def sine_rlc(d):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 10.0, 1 / T)
    b.add_resistor("R", "a", "m", 2.0)
    b.add_inductor("L", "m", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", C_RLC)
    return b, None


W = 2 * math.pi / T
P2P_RC = 2 * 10 / abs(complex(10.0 * W * 0.2e-6, -1.0))        # |Zc / Z| x 20
P2P_RLC = 2 * 10 / abs(complex(2.0, W * 100e-6 - 1 / (W * C_RLC)))


def _ev(build, engine="auto", method="pss", **kw):
    return Evaluator(build, period=T, loads=("RL",), output="vout",
                     engine=engine, steady=SteadySpec(method=method), **kw)


# ---------------------------------------------------------------- 1

@pytest.mark.parametrize("rtol", [1e-5, 1e-6])
def test_trbdf2_shooting_takes_an_explicit_rtol(rtol):
    b, sf = dcm_buck({})
    exact = periodic_steady_state(b, period=T, switch_fn=sf)
    b, sf = dcm_buck({})
    r = periodic_steady_state(b, period=T, switch_fn=sf, engine="trbdf2",
                              options={"rtol": rtol})
    # measured 6e-7 / 1.3e-6 from 0.988977 (was: "I - M is singular")
    assert np.abs(np.sort(np.abs(r.multipliers))
                  - np.sort(np.abs(exact.multipliers))).max() < 1e-4
    truth = _ev(dcm_buck).evaluate({})
    rec = _ev(dcm_buck, "trbdf2", options={"rtol": rtol}).evaluate({})
    assert rec.status == "ok", rec.reason
    # measured 5.3e-8 / 7.9e-8
    assert abs(rec.kpis["p_out"] / truth.kpis["p_out"] - 1) < 1e-5


def test_an_unresolvable_band_says_so_not_floating_capacitor():
    # rtol 1e-3: measured band 0.086, wider than 1 - 0.989
    b, sf = dcm_buck({})
    with pytest.raises(p.ConvergenceError) as e:
        periodic_steady_state(b, period=T, switch_fn=sf, engine="trbdf2",
                              options={"rtol": 1e-3})
    assert "cannot be told from singular at rtol=0.001" in str(e.value)
    assert "floating capacitor" not in str(e.value)


# ---------------------------------------------------------------- 2

def test_a_corner_after_a_landed_source_edge_reads_the_sample():
    truth = Evaluator(pwm_source, period=T, output="vout", sources=(),
                      engine="dsed", samples_per_period=20000,
                      steady=SteadySpec(method="transient",
                                        tol=1e-10)).evaluate({})
    r = Evaluator(pwm_source, period=T, output="vout", sources=(),
                  engine="trbdf2",
                  steady=SteadySpec(method="transient")).evaluate({})
    e = abs(r.kpis["ripple_i.L"] / truth.kpis["ripple_i.L"] - 1)
    assert e < 2e-5          # measured 2.3e-6 (was 1.04e-3)


@pytest.mark.parametrize("engine, method, bound", [
    ("trbdf2", "transient", 1e-4),     # measured 9.1e-6 (was 7.6e-3)
    ("dsed", "transient", 1e-7),       # 8.5e-11 (was 2.1e-5)
    ("trbdf2", "pss", 1e-6),           # 7.5e-9 (was 1.2e-4)
])
def test_a_commutation_corner_reads_the_sample(engine, method, bound):
    truth = _ev(dcm_buck).evaluate({})
    r = _ev(dcm_buck, engine, method).evaluate({})
    assert abs(r.kpis["ripple_i.L"] / truth.kpis["ripple_i.L"] - 1) < bound


def dcm_boost(d):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 10e-6)
    b.add_switch("S", "sw", "gnd", 1e3, 1e-9)
    b.add_diode("D1", "sw", "vout", 1e3, 1e-9)
    b.add_capacitor("C", "vout", "gnd", 4.7e-6)
    b.add_resistor("RL", "vout", "gnd", 200.0)
    return b, p.make_pwm_switch_fn(1 / T, 0.4, b.switch_index_of("S"),
                                   b.graph.num_switches)


def test_a_dcm_boost_ripple_reads_the_corner_sample():
    # the parabola across the diode's turn-off read ripple_v 0.917 V
    # against the exact 0.515 V (0.78 off); measured now 1.6e-6
    truth = _ev(dcm_boost).evaluate({})
    r = _ev(dcm_boost, "trbdf2", "transient").evaluate({})
    assert r.status == "ok", r.reason
    for k in ("ripple_v", "ripple_i.L"):
        assert abs(r.kpis[k] / truth.kpis[k] - 1) < 1e-4, k


@pytest.mark.parametrize("build, kpi, exact, engine, opts, bound", [
    (sine_rc, "ripple_v", P2P_RC, "trbdf2", {}, 1.5e-4),          # 7.2e-5
    (sine_rc, "ripple_v", P2P_RC, "pwl", {"dt": T / 200}, 1e-4),  # 5.0e-5
    (sine_rlc, "ripple_i.L", P2P_RLC, "trbdf2", {}, 2e-3),        # 8.9e-4
    (sine_rlc, "ripple_i.L", P2P_RLC, "pwl", {"dt": T / 200}, 2e-3),  # 8.5e-4
])
def test_smooth_extrema_keep_the_vertex(build, kpi, exact, engine, opts,
                                        bound):
    """Unchanged by the corner rules (the same numbers before and after);
    the vertex is still taken: the value is not the sampled one."""
    import pulsim.design as D
    ev = Evaluator(build, period=T, output="vout", sources=(),
                   engine=engine, options=opts,
                   steady=SteadySpec(method="transient"))
    r = ev.evaluate({})
    assert abs(r.kpis[kpi] / exact - 1) < bound
    raw = D._extreme
    try:
        D._extreme = lambda tw, yw, k, sign, c=None: yw[k]
        sampled = ev.evaluate({}).kpis[kpi]
    finally:
        D._extreme = raw
    assert sampled != r.kpis[kpi]
