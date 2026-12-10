"""trbdf2's first step and the continuous control states' stage-2 solve.

On a run's first TR-BDF2 step the q rows take no part in the error estimate (their derivative
slots are still init's zeros), so the continuous states' BDF2-stage solve at the step end was
first run in the commit, after the step had been accepted and the circuit's history committed.
If it failed there, its ``ContinuousSolveError`` escaped from the middle of the commit. Now that
solve is run before the accept on the first step too: a failure rejects the step, which is
retried shorter. No natural circuit was found whose first step fails only there, so a test-only
hook (``pulsim._pulsim._continuous_solve_fault(h_above, t_until)``) makes every BDF2-stage
solve over a step longer than ``h_above`` ending by ``t_until`` fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import pulsim as p


def _observer():
    """A 1 kHz sine from 0 into an RC (tau 1 ms) and an integrator that reads v(vout): a
    consistent start, so the first step is a TR-BDF2 step (not the SDIRK restart)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "s", "gnd", 0.0, 1.0, 1e3)
    b.add_resistor("R", "s", "vout", 1000.0)
    b.add_capacitor("C", "vout", "gnd", 1e-6)
    ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
    ch.add("int", p.Integrator(gain=1e3), inputs=dict(x="vout"), output="x")
    return b, ch.make_step_observer(b)


def _vout(t):
    """v(vout) for v_s = sin(w t) into the RC from rest (closed form)."""
    w, tau = 2e3 * np.pi, 1e-3
    a = 1.0 / (1.0 + (w * tau) ** 2)
    return a * (np.sin(w * t) - w * tau * np.cos(w * t) + w * tau * np.exp(-t / tau))


def _run(mk, fault=None):
    b, obs = mk()
    if fault is not None:
        p._pulsim._continuous_solve_fault(*fault)
    try:
        return p.simulate(b, 1e-3, engine="trbdf2", step_observer=obs, rtol=1e-8, atol=1e-12)
    finally:
        p._pulsim._continuous_solve_fault(0.0, 0.0)


def test_first_step_continuous_solve_failure_rejects_the_step():
    """The first step's continuous re-solve at its end fails: the step is rejected and retried
    shorter (one more reject than the clean run) and the run ends where the clean one does
    (v(vout) at 1 ms within 1e-6 of the closed form, both runs). Before, the run raised the
    ContinuousSolveError out of the first step's commit."""
    clean = _run(_observer)
    t = np.asarray(clean.times)
    h1 = t[1] - t[0]
    res = _run(_observer, (0.5 * h1, 1.5 * h1))
    tf = np.asarray(res.times)
    assert tf[1] - tf[0] <= 0.5 * h1
    assert res._trbdf2_stats["n_reject"] >= clean._trbdf2_stats["n_reject"] + 1
    for r in (clean, res):
        assert abs(float(r.v("vout")[-1]) - _vout(1e-3)) <= 1e-6


def test_a_continuous_solve_that_fails_at_every_length_aborts_by_name():
    """A solve that fails however short the first step gets: the run aborts at h_min with the
    engine's own message, not from inside a commit."""
    with pytest.raises(RuntimeError, match="run_transient_trbdf2: the Newton solve of the "
                                           "continuous control states failed"):
        _run(_observer, (1e-300, 1.0))
