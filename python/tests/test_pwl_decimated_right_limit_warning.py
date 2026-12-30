"""pwl with store_every > 1: the missing-right-limit warning counts missing rows only.

A plain RC charged by its source at the start (10 V onto 1 uF at 0 V, no switch, no diode)
warned "1 event right limit(s) could not be computed ... rerun with store_every=1" at
store_every=10 on 94aee20b9 (audit 2026-12-29, A12): the counter also counts rows that ARE
stored, and a decimated run keeps no event rows to tell them apart by. The kernel now counts
the stored ones (counters["right_limit_solved"]). The run at store_every=1 is the oracle: it
names no missing row. A row that IS missing still warns when decimated:
test_restart_right_limit.py::test_missing_right_limits_are_named.
"""
import warnings

import pytest

import pulsim as p


@pytest.mark.parametrize("store_every", [1, 10])
def test_a_source_charged_rc_names_no_missing_right_limit(store_every):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "0", 10.0)
    b.add_capacitor("C", "a", "0", 1e-6)
    b.add_resistor("R", "a", "0", 1e3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(b, 5e-6, engine="pwl", dt=1e-8, store_every=store_every)
    assert not [str(x.message) for x in w if "right limit" in str(x.message)]
    assert r.n_right_limit_fallbacks == r.counters["right_limit_solved"] == 1
