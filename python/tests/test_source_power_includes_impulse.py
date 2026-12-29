"""res.integral("p(V)") of a voltage source includes the zero-time charge (wave 64a-7 item 7).

A 10 V source switched onto an uncharged 1 uF (parallel 1 kOhm) puts C*V = 1e-5 C through
the source in zero time: 1.0e-4 J at 10 V, beside the 1.0e-4 J the resistor takes in 1 ms.
On 94aee20b9 ``i(V)`` and ``v(a)*i(V)`` read the charge and ``p(V)`` did not (-1.0e-4 J for
-2.0e-4 J). Oracle (closed form): -(V^2/R * t + C * V^2) = -2.0e-4 J.
"""
import warnings

import pytest

import pulsim as p

ENGINES = [("pwl", dict(dt=1e-6)), ("trbdf2", {}), ("dsed", {})]


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_source_power_reads_the_charge_delivered_in_zero_time(engine, kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_capacitor("C", "a", "gnd", 1e-6)
    b.add_resistor("R", "a", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # the reading is whole: nothing left to warn about
        r = p.simulate(b, 1e-3, engine=engine, **kw)
        e = r.integral("p(V)")
        assert e == pytest.approx(-2.0e-4, rel=1e-6)                 # -1.0e-4 before
        assert e == pytest.approx(r.integral("v(a)*i(V)"), rel=1e-9)
        assert r.avg("p(V)") == pytest.approx(-0.2, rel=1e-6)
        assert r.integral("p(V)", 1e-4, 1e-3) == pytest.approx(-0.9e-4, rel=1e-6)   # no impulse inside


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_floating_source_in_the_loop_reads_its_own_share(engine, kw):
    # 10 V and a 4 V source in series onto 1 uF: 6 V, 6e-6 C; V2 absorbs 4 V * 6e-6 C
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_voltage_source("V2", "a", "b", 4.0)
    b.add_capacitor("C", "b", "gnd", 1e-6)
    b.add_resistor("R", "b", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine=engine, **kw)
        assert r.integral("p(V2)") == pytest.approx(4.8e-5, rel=1e-6)    # 2.4e-5 before
        assert r.integral("p(V)") == pytest.approx(-1.2e-4, rel=1e-6)    # -6.0e-5 before
