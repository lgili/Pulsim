"""pwl: a reported inner event has a right limit (review 2026-12-11z, NaN right states).

A source's ramp corner inside a fixed step splits the step (the restart rule's event split)
and is reported in `res.inner_events`, but its right state was a NaN row: the right limit
was solved only at a mode event (36 of 12 684 inner events over the benchmark runs). A
corner is continuous in the sources, but the algebraic unknowns can still move (a current
fed through the ramped source's own branch), so it is solved like an event's. One case is
left: a capacitor tied directly across a source that starts to ramp at the corner cannot be
pinned to its pre-corner voltage while the source moves; that row is counted in
`res.n_right_limit_fallbacks` and stays NaN (2 of 12 684 in the benchmark runs).
The stored rows do not change.
"""
import warnings

import numpy as np
import pytest

import pulsim as p


def _rc_ramp(rise):
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("Vp", "in", "0", 0.0, 10.0, 0.25e-6, 3e-6, 0.0, rise, rise)
    b.add_resistor("Rs", "in", "a", 1.0)
    b.add_capacitor("Cs", "a", "0", 1e-6)
    b.add_resistor("R", "a", "out", 10.0)
    b.add_capacitor("C", "out", "0", 1e-6)
    return b


@pytest.mark.parametrize("rise", [1e-9, 1e-7, 3e-7])
def test_ramp_corners_inside_a_step_carry_a_right_limit(rise):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_rc_ramp(rise), 8e-6, 1e-6, engine="pwl")
    ie = r.inner_events
    assert ie is not None and len(ie["times"]) == 4   # both corners of the rise and the fall
    right, left = np.asarray(ie["right_states"]), np.asarray(ie["left_states"])
    assert np.isfinite(right).all()
    names = [str(x) for x in r._builder.state_var_names()]
    # sources continuous at a corner: every node voltage is the same both sides
    for n in ("V(in)", "V(a)", "V(out)"):
        k = names.index(n)
        np.testing.assert_allclose(right[:, k], left[:, k], rtol=0, atol=1e-9 * 10.0)
