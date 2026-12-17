"""Impulse 3.6: a 10 V source into an ideal diode bridge onto C 1 uF declared at 10 V
(|| 1 kOhm). trbdf2 starts the pair OFF (zero overdrive), the capacitor droops 1.58e-5 V and
the pair re-enters 1.6 ns in. Oracle: i(V) = -10 mA after the re-entry (q_V over 5 us =
-0.01 (5e-6 - 1.6e-9) C; the re-entry's impulse C·dv = 1.58e-11 C, a source books no impulse
charge yet), the re-entry is a capacitor_loop record of C·dv, and no row or right limit reads
the impulse as a current (before: right limit -6.3e6 A, q_V -1.632e-6 C).
"""
import warnings

import numpy as np
import pytest

import pulsim as p

D = dict(form="branch", R_on=0.0, g_off=1e-9)


def _bridge():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "c", 10.0)
    b.add_resistor("Rg", "c", "gnd", 1e6)
    for nm, f, t_ in (("D1", "a", "p"), ("D2", "c", "p"), ("D3", "n", "a"), ("D4", "n", "c")):
        b.add_diode(nm, f, t_, **D)
    b.add_capacitor("C", "p", "n", 1e-6, 10.0)
    b.add_resistor("R", "p", "n", 1e3)
    b.add_resistor("Rn", "n", "gnd", 1e6)
    return b


def test_trbdf2_bridge_reentry_books_the_loop_charge():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(), t_end=5e-6, engine="trbdf2")
    assert r.integral("i(V)") == pytest.approx(-5.0e-8, rel=1e-3)
    assert np.max(np.abs(np.asarray(r["i(V)"]))) < 0.1
    rl = np.asarray(r.right_limit_states)
    assert rl.size == 0 or np.max(np.abs(rl)) < 20.0
    recs = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    for q in recs:   # each the re-entry's C·dv (the droop: 10 mA over a few ns, < 5e-11 C)
        lam = abs(q.lambda_)
        assert 0.0 < lam < 5e-11
        assert q.dW == pytest.approx(0.5 * lam * lam / 1e-6, rel=1e-6)
        # KCL at a (V, D1 and the OFF D3 meet): D1 takes lam a -> p, so V takes it c -> a,
        # -lam from its a to its c terminal (impulse 3.1: the source books its charge)
        assert dict(zip(q.devices, q.charges)) == {
            d: pytest.approx(-lam if d == "V" else lam, rel=1e-6) for d in q.devices}
        assert "V" in q.devices
