"""Impulse 3.4: two ideal diodes into one capacitor at t = 0 on pwl.

C1 1 uF (10 V) -D1-> C2 2 uF (0 V, || 1 kOhm) <-D2- C3 1 uF (6 V, || 1 kOhm). Charge
conservation + complementarity at the instant: one common (10 + 6)/4 = 4 V, so
q(D1) = 1e-6 (10 - 4) = 6e-6 C, q(D2) = 1e-6 (6 - 4) = 2e-6 C, dW = 3.6e-5 J. D2 conducts
only the impulse (C3 then falls faster than C2): pwl's step ends with D2 OFF, and booked the
tracker's share (D1 6.667e-6 C) and the collapse (no charges) as two records.
"""
import warnings

import pytest

import pulsim as p

D = dict(form="branch", R_on=0.0, g_off=1e-9)


def _shared(into_c2=True):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, 10.0)
    b.add_capacitor("C2", "y", "gnd", 2e-6, 0.0)
    b.add_capacitor("C3", "z", "gnd", 1e-6, 6.0)
    b.add_resistor("R", "y", "gnd", 1e3)
    b.add_resistor("R3", "z", "gnd", 1e3)
    b.add_diode("D1", "x", "y", **D)
    if into_c2:
        b.add_diode("D2", "z", "y", **D)
    else:
        b.add_diode("D2", "x", "z", **D)
    return b


def _run(b, engine):
    kw = {"dt": 2.5e-10} if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=5e-6, engine=engine, **kw)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_two_diodes_into_one_capacitor_one_record(engine):
    r = _run(_shared(), engine)
    recs = [q for q in r.reinit_records if q.kind == "capacitor_loop" and q.t == 0.0]
    assert len(recs) == 1
    q = dict(zip(recs[0].devices, recs[0].charges))
    assert q["D1"] == pytest.approx(6e-6, rel=1e-9)
    assert q["D2"] == pytest.approx(2e-6, rel=1e-9)
    assert recs[0].dW == pytest.approx(3.6e-5, rel=1e-9)
    assert r.integral("i(D2)") == pytest.approx(2e-6, rel=1e-6)


def test_one_diode_conducting_keeps_its_record():
    """Control: C1 -D1-> C2 and C1 -D2-> C3 (6 V): only D1 conducts; 2/3 of 10 V moves
    (common 10/3 V), q(D1) = 2e-6 (10/3) C, dW = 1/2 (1e-6 2e-6 / 3e-6) 100 J."""
    r = _run(_shared(into_c2=False), "pwl")
    recs = [q for q in r.reinit_records if q.t == 0.0]
    assert len(recs) == 1 and list(recs[0].devices) == ["D1"]
    assert list(recs[0].charges) == [pytest.approx(2e-6 * 10.0 / 3.0, rel=1e-9)]
    assert recs[0].dW == pytest.approx(0.5 * 2e-6 / 3.0 * 100.0, rel=1e-9)
