"""Recorder(keep='times', land=True): trbdf2 ends a step on each requested
time (add-probes-and-recorders 8.2), so the row there is a solved state;
land=False (the default) and the fixed grid leave the run's steps alone."""

from __future__ import annotations

import numpy as np
import pytest

import pulsim as p

T_END = 2e-3
TIMES = (1.234e-4, 3.3e-4, 7.77e-4, 1.5e-3)


def _rc():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 10.0, 1e3, 0.0)
    b.add_resistor("R", "a", "out", 100.0)
    b.add_capacitor("C", "out", "gnd", 1e-6)
    return b


def _rec(land, times=TIMES):
    return p.Recorder("s", ["v(out)"], keep="times", times=times, land=land)


def test_landed_times_are_solved_states_on_trbdf2():
    res = p.simulate(_rc(), T_END, engine="trbdf2", recorders=[_rec(True)])
    r = res.recorded["s"]
    assert not r.interpolated.any()
    t = np.asarray(res.times)
    v = np.asarray(res.states)[:, _rc().node_id_of("out")]
    for k, tau in enumerate(TIMES):
        i = np.flatnonzero(t == tau)
        assert i.size == 1, tau                  # a step ends exactly there
        assert r["v(out)"][k] == v[i[0]]         # that step's state, bit for bit


def test_landing_is_the_tick_landing():
    # The oracle: a run whose steps end at the same instants through another
    # landing source (no-op controller ticks at period T) has the same steps
    # and states bit for bit, so a landed row is the state of a run that
    # stepped onto that instant.
    T = 1e-4
    ts = tuple(k * T for k in range(1, 20))
    landed = p.simulate(_rc(), T_END, engine="trbdf2", recorders=[_rec(True, ts)])
    ticked = p.simulate(_rc(), T_END, engine="trbdf2", controller_period=T,
                        step_observer=lambda t, x: None)
    assert np.asarray(landed.times).tobytes() == np.asarray(ticked.times).tobytes()
    assert np.asarray(landed.states).tobytes() == np.asarray(ticked.states).tobytes()


@pytest.mark.parametrize("engine", ["trbdf2", "pwl"])
def test_land_false_and_the_fixed_grid_keep_the_run(engine):
    kw = dict(dt=1e-6) if engine == "pwl" else {}
    plain = p.simulate(_rc(), T_END, engine=engine, **kw)
    lands = [False, True] if engine == "pwl" else [False]
    for land in lands:
        res = p.simulate(_rc(), T_END, engine=engine, recorders=[_rec(land)], **kw)
        assert np.asarray(res.times).tobytes() == np.asarray(plain.times).tobytes()
        assert np.asarray(res.states).tobytes() == np.asarray(plain.states).tobytes()
        r = res.recorded["s"]
        # the recorder takes a sample within 4 ulp of a requested time
        tt = np.asarray(res.times)
        on_step = np.array([np.min(np.abs(tt - tau)) <= 4 * np.finfo(float).eps * tau
                            for tau in TIMES])
        assert (r.interpolated == ~on_step).all()


def test_land_needs_keep_times():
    with pytest.raises(ValueError, match="land=True"):
        p.simulate(_rc(), T_END, engine="trbdf2",
                   recorders=[p.Recorder("s", ["v(out)"], land=True)])
