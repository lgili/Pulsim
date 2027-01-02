"""dsed's collapsed fast-mode record of a capacitor loop books its charge.

C1 1 uF at 10 V (|| 1 kOhm) - S - C2 3 uF at 2 V (|| 1 kOhm); S (conductance g_on) closes at
1 us. With g_on = 1e6 / 1e9 the loop's tau = Ceq/g_on is a fast mode dsed collapses by
projection, and the record listed S with no charge: res.integral('i(S)') read -5.99e-9 C
(the regular part alone) against 5.987e-6 C. Oracle: KCL at C1's node, which only S and R1
touch, q(S) = C1*(10 - v_a(end)) - integral i(R1), from the run's own end state.
"""
import warnings

import numpy as np
import pytest

import pulsim as p


@pytest.mark.parametrize("gon", (1e6, 1e9))
def test_dsed_fast_mode_collapse_record_books_its_charge(gon):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "a", "gnd", 1e-6, 10.0)
    b.add_resistor("R1", "a", "gnd", 1e3)
    b.add_capacitor("C2", "c", "gnd", 3e-6, 2.0)
    b.add_resistor("R2", "c", "gnd", 1e3)
    b.add_switch("S", "a", "c", gon, 1e-9)
    n, k = b.graph.num_switches, b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= 1e-6)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-6, switch_fn=fn, engine="dsed")
    (rec,) = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert list(rec.devices) == ["S"] and len(rec.charges) == 1
    # charge sharing at the instant (C1 at 9.99 V after R1's 1 us): C1*C2/(C1 + C2)*(9.99 - 2)
    assert rec.charges[0] == pytest.approx(5.993e-6, rel=1e-3)
    va = np.asarray(r.v("a"))
    q_kcl = 1e-6 * (10.0 - va[-1]) - r.integral("i(R1)")
    assert r.integral("i(S)") == pytest.approx(q_kcl, rel=1e-6)
