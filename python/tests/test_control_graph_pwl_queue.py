"""Control-graph ticks on the fixed engine from the run's event queue, on
the kernel object's route (add-unified-event-queue design D11, tasks
4.2.3 / 4.2.4): every pwl graph group is a source of the run's queue,
registered with Simulation.add_graph_tick; the five ways the parked first
attempt failed are the oracles here."""

from __future__ import annotations

import types
import warnings

import numpy as np
import pytest

import pulsim as p

T = 1e-5
DT = 5e-7
STATE = dict(control_tick="state", discontinuity_restart=True,
             enable_substep_state_correction=True)
# label time named: 'state' is the default since the number-changing release
LABEL = dict(control_tick="label")


def _loop(b=None):
    if b is None:
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", 10.0)
        b.add_switch("SH", "vin", "sw", 100.0, 1e-6)
        b.add_diode("D", "gnd", "sw", 100.0, 1e-6)
        b.add_inductor("L1", "sw", "out", 10e-6)
        b.add_capacitor("C1", "out", "gnd", 100e-6)
        b.add_resistor("R", "out", "gnd", 10.0)
    pi = p.PIController(Kp=0.05, Ki=200.0, output_min=0.0, output_max=1.0)
    return b, p.bind_pi_to_switch(b, pi=pi, measured="out", setpoint=5.0,
                                  switch="SH", freq=1.0 / T)


def _sim(b, t_end, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end, **kw)


def _graph_ticks(loop):
    return int(sum(loop.step_observer._cxx_chain.tick_counts()[1:]))


@pytest.mark.parametrize("mode", ["label", "state"])
def test_a_graph_ticks_itself_when_given_to_run_transient_after_simulate(mode):
    """design D11 3.: the queue-driven flag lives for one run. Before, a
    'state' run left it set, and the graph then ticked 0 times as a plain
    observer of run_transient; it ticks as a graph that never ran does."""
    def direct(b, loop):
        cache = p.PwlStateSpaceCache(b.graph, b.pool)
        cache.build_lazy(DT)
        opts = p.SimulationOptions()
        opts.t_end, opts.dt = 4 * T, DT
        n0 = _graph_ticks(loop)
        p.run_transient(cache, b.graph, b.pool, opts, switch_fn=loop.switch_fn,
                        step_observer=loop.step_observer)
        return _graph_ticks(loop) - n0

    # a label-time graph that ticks itself inside a run (no queue) takes the
    # run's control_tick, run_transient's default 'state' here, a fresh helper
    # and one after a 'label' or 'state' run alike (the call labelled t_n
    # ticks at t_n - dt): 0, T, 2T, 3T. In label time it also took the call
    # labelled 4T = t_end, a tick a run driven by simulate() does not serve
    # (update-3.0-follow-ups 13.17; ticked by hand outside a run it keeps
    # label time, test_closed_loop_helper.py)
    fresh = direct(*_loop())
    assert fresh == 4
    b, loop = _loop()
    _sim(b, 20 * T, dt=DT, engine="pwl", switch_fn=loop.switch_fn,
         closed_loops=[loop], **(STATE if mode == "state" else LABEL))
    assert not loop.step_observer._cxx_chain.queue_driven
    assert direct(b, loop) == 4


def test_the_queue_driven_flag_is_reset_when_the_run_throws():
    b, loop = _loop()

    def boom(t, x):
        if t > 5 * T:
            raise RuntimeError("observer failed")
    with pytest.raises(Exception, match="observer failed"):
        _sim(b, 20 * T, dt=DT, engine="pwl", switch_fn=loop.switch_fn,
             closed_loops=[loop], step_observer=boom, controller_period=T)
    assert not loop.step_observer._cxx_chain.queue_driven


def test_a_reused_loop_after_a_forward_gap_catches_up_one_tick_per_step():
    """design D11 4.: run [0, 5T), then [10T, 20T) with the same loop. The
    graph continues its grid: the five overdue instants 5T..9T fire one per
    step from 10T (Rate::catch_up), then 10T is due at the sixth step, then
    11T..19T on the grid: 15 ticks, the graph's index on the queue's (the
    parked attempt dropped the overdue instants: 10 ticks, its index 5
    behind), the largest lateness 10T - 5T."""
    b, loop = _loop()
    _sim(b, 5 * T, dt=DT, engine="pwl", switch_fn=loop.switch_fn,
         closed_loops=[loop], **LABEL)
    n1 = len(loop.duty_history)
    assert n1 == 5
    r = _sim(b, 20 * T, t_start=10 * T, dt=DT, engine="pwl",
             switch_fn=loop.switch_fn, closed_loops=[loop], **LABEL)
    assert list(r.control_tick_counts) == [15]
    t = np.asarray(list(loop.duty_history))[n1:, 0]
    want = np.r_[10 * T + np.arange(6) * DT, np.arange(11, 20) * T]
    np.testing.assert_allclose(t, want, rtol=0, atol=1e-9 * DT)
    assert loop.step_observer._cxx_chain.group_next_k(1) == 20
    assert r.control_tick_jitter_max == pytest.approx(5 * T, rel=1e-6)


def test_a_reused_state_loop_after_a_forward_gap_drops_the_overdue_ticks():
    """design D11 4. under 'state': the groups were queue sources before
    D11 and the queue drops the overdue instants (no catch-up): run [0, 5T),
    then [10T, 20T): 10 ticks labelled 10T..19T, as before. The graph's
    index is now the queue's (20 after the run; it stayed 15 before), so
    the reported lateness is the ticks' own (on the grid: 0), not the gap
    (5T before, read from the stale index)."""
    b, loop = _loop()
    _sim(b, 5 * T, dt=DT, engine="pwl", switch_fn=loop.switch_fn,
         closed_loops=[loop], **STATE)
    n1 = len(loop.duty_history)
    r = _sim(b, 20 * T, t_start=10 * T, dt=DT, engine="pwl",
             switch_fn=loop.switch_fn, closed_loops=[loop], **STATE)
    assert list(r.control_tick_counts) == [10]
    t = np.asarray(list(loop.duty_history))[n1:, 0]
    np.testing.assert_allclose(t, np.arange(10, 20) * T, rtol=0,
                               atol=1e-9 * DT)
    assert loop.step_observer._cxx_chain.group_next_k(1) == 20
    # a stale index reads the gap, 5T
    assert r.control_tick_jitter_max < 2 * DT


def _observer(seen):
    def obs(t, x):
        seen.append(t)
    return obs


@pytest.mark.parametrize("mode", ["label", "state"])
def test_a_closed_loop_resume_keeps_the_python_ticks_grid(mode):
    """design D11 5. (iii): the resume test of the object counts the sources
    that carry snapshot entries; counting the loop's group too restarted the
    Python observer at t_start (off its 3T grid)."""
    kw = dict(dt=DT, engine="pwl", controller_period=3 * T,
              **(STATE if mode == "state" else {}))
    full = []
    b, loop = _loop()
    _sim(b, 60 * T, switch_fn=loop.switch_fn, closed_loops=[loop],
         step_observer=_observer(full), **kw)
    b, loop = _loop()
    first, second = [], []
    r1 = _sim(b, 37.3 * T, switch_fn=loop.switch_fn, closed_loops=[loop],
              step_observer=_observer(first), **kw)
    _sim(b, 60 * T, t_start=37.3 * T, resume_from=r1.final_snapshot,
         switch_fn=loop.switch_fn, closed_loops=[loop],
         step_observer=_observer(second), **kw)
    # each on its grid point: the resumed grid's t_n differ from the full
    # run's by round-off only; a restart at t_start would miss by 1.7T
    assert len(first) + len(second) == len(full) == 20
    np.testing.assert_allclose(first + second, full, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", ["label", "state"])
def test_closed_loop_runs_record_currents_and_event_rows(mode):
    """design D11 1.: the runs with graph groups stay on the object's route,
    so record_currents=[...] and Recorder(event_rows=True) run ('state'
    runs refused both before)."""
    kw = dict(dt=DT, engine="pwl", **(STATE if mode == "state" else {}))
    b, loop = _loop()
    r = _sim(b, 20 * T, switch_fn=loop.switch_fn, closed_loops=[loop],
             record_currents=["C1"], **kw)
    assert list(r.control_tick_counts) == [20]
    assert np.asarray(r.i("C1")).shape == np.asarray(r.times).shape
    b, loop = _loop()
    r = _sim(b, 20 * T, switch_fn=loop.switch_fn, closed_loops=[loop],
             recorders=[p.Recorder("rec", ["v(out)"], event_rows=True)], **kw)
    assert list(r.control_tick_counts) == [20]
    assert "rec" in r.recorded


def _mixed(b, seen):
    """A closed-loop graph, a user graph with its own Rate and a Python
    loop ticking at 2T."""
    _b, loop = _loop(b)
    ch = p.MixedDomainBlockChain()
    ch.add("g", p.Gain(k=2.0), inputs=dict(x="node:out"), output="y",
           rate=p.Rate(4 * T))
    ch.record_channel("y")
    obs = ch.make_step_observer(b)
    py = types.SimpleNamespace(step_observer=_observer(seen), period=2 * T,
                               switch_fn=None)
    return loop, ch, obs, py


def _state_pwl_then_trbdf2():
    b, _ = _loop()
    seen = []
    loop, ch, obs, py = _mixed(b, seen)
    r1 = _sim(b, 24 * T, dt=DT, engine="pwl", switch_fn=loop.switch_fn,
              closed_loops=[loop, py], step_observer=obs, **STATE)
    n_loop, n_y, n_py = len(loop.duty_history), \
        len(ch._cxx_chain.get_recording_times()), len(seen)
    r2 = _sim(b, 44 * T, t_start=24 * T, resume_from=r1.final_snapshot,
              engine="trbdf2", switch_fn=loop.switch_fn,
              closed_loops=[loop, py], step_observer=obs)
    return (r1, r2, np.asarray(list(loop.duty_history))[n_loop:, 0],
            np.asarray(seen[n_py:]),
            np.asarray(ch._cxx_chain.get_recording_times())[n_y:])


def test_a_state_pwl_snapshot_lists_its_sources_in_the_trbdf2_order():
    """design D11 5. (ii): a 'state' pwl snapshot lists its sources in the
    variable-step engine's order (loop, Python loop, user graph), so a
    trbdf2 resume reads each entry as its own source. Before, the Python
    loop's entry came first: on trbdf2 it read the loop's (one step late)
    origin and ticked at 24T + dt, 26T + dt, ... instead of on its grid."""
    r1, r2, _tl, tp, _ty = _state_pwl_then_trbdf2()
    assert list(r1.final_snapshot.tick_next_k) == [24, 12, 6]
    assert list(r2.control_tick_counts) == [20, 10, 5]
    np.testing.assert_allclose(tp, np.arange(12, 22) * 2 * T, rtol=0,
                               atol=1e-12)


def test_a_state_pwl_snapshot_resumes_the_graphs_on_their_grid_on_trbdf2():
    """A 'state' pwl graph group's snapshot entry is its queue origin,
    t0 + offset + dt (the call labelled tau + dt serves tau); trbdf2 now
    reads the group's t0 from the graph (ControlPlan.resume_tick_origins).
    Before, it scheduled the group there: every tick dt late (24.05T, ..)."""
    _r1, _r2, tl, _tp, ty = _state_pwl_then_trbdf2()
    np.testing.assert_allclose(tl, np.arange(24, 44) * T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ty, np.arange(6, 11) * 4 * T, rtol=0, atol=1e-12)


def _ticks_after(e1, e2, split, offset, pickled=False):
    """The loop's, the Python loop's and the user graph's (Rate 4T, its
    offset) tick times after `split`: resumed from an `e1` 'state' run on
    `e2`, or (e1 None) one uninterrupted `e2` run."""
    import pickle

    def kw(engine):
        return dict(dt=DT, engine="pwl", **STATE) if engine == "pwl" \
            else dict(engine="trbdf2", control_tick="state")

    def parts():
        b, _ = _loop()
        _b, loop = _loop(b)
        ch = p.MixedDomainBlockChain()
        ch.add("g", p.Gain(k=2.0), inputs=dict(x="node:out"), output="y",
               rate=p.Rate(4 * T, offset=offset * T))
        ch.record_channel("y")
        seen = []
        py = types.SimpleNamespace(step_observer=_observer(seen), period=2 * T,
                                   switch_fn=None)
        return b, loop, ch, ch.make_step_observer(b), seen, py

    b, loop, ch, obs, seen, py = parts()
    loops = [loop] if pickled else [loop, py]
    common = lambda: dict(switch_fn=loop.switch_fn, closed_loops=loops,  # noqa: E731
                          step_observer=obs)
    if e1 is None:
        _sim(b, 44 * T, **kw(e2), **common())
    else:
        snap = _sim(b, split * T, **kw(e1), **common()).final_snapshot
        if pickled:   # a fresh process: the graphs come back from the snapshot
            snap = pickle.loads(pickle.dumps(snap))
            b, loop, ch, obs, seen, py = parts()
            loops = [loop]
        _sim(b, 44 * T, t_start=split * T, resume_from=snap, **kw(e2), **common())
    out = [np.asarray([d[0] for d in loop.duty_history]), np.asarray(seen),
           np.asarray(ch._cxx_chain.get_recording_times())]
    return [a[a > split * T + 1e-12] for a in out]


@pytest.mark.parametrize("e1, e2, split, offset, pickled", [
    ("pwl", "trbdf2", 24.0, 0.0, False),
    ("pwl", "trbdf2", 24.3, 1.0, False),
    ("pwl", "trbdf2", 24.3, 1.0, True),
    ("trbdf2", "pwl", 24.3, 0.0, False),
    ("trbdf2", "pwl", 24.3, 1.0, False),
])
def test_a_cross_engine_state_resume_ticks_where_the_uninterrupted_run_does(
        e1, e2, split, offset, pickled):
    """control_tick='state' resumed on the other engine: every source ticks
    at the uninterrupted `e2` run's instants (trbdf2 lands them exactly, pwl
    on its grid: round-off only; a late tick is dt = 5e-7 s off). Before:
    pwl -> trbdf2 ticked the graphs dt late (an offset counted twice: 1.05T
    late at offset T; off a tick the resume was refused by name), and a
    user graph after a trbdf2 run labelled its pwl ticks dt late (its step
    was never inferred: BlockChain::observe_fixed_step). trbdf2 -> pwl on a
    gate edge (24T here) is refused by name."""
    got = _ticks_after(e1, e2, split, offset, pickled)
    want = _ticks_after(None, e2, split, offset, pickled)
    for g, w in zip(got, want):
        assert len(g) == len(w)
        np.testing.assert_allclose(g, w, rtol=0, atol=1e-12)


def test_a_state_sweep_still_ticks_its_graphs_from_the_queue():
    """the runs that never use the object (sweep(circuit) replays) keep the
    list hand-off: every point ticks its loop from the queue, as the same
    simulate() call does."""
    b0, _ = _loop()
    seen = {}

    def kw():
        loop = seen.setdefault("loop", _loop(b0)[1])
        return dict(closed_loops=[loop], switch_fn=loop.switch_fn,
                    kpi_fn=lambda r, d: {
                        "n": float(r.control_tick_counts[0]),
                        "k": float(len(r.kernel_tick_counts))})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = p.sweep(b0.build(), params={"R.R": [5.0, 10.0]}, t_end=20 * T,
                    dt=DT, engine="pwl", verbose=False, **STATE, **kw())
    assert set(s.kpis["n"]) == {20.0}
    assert set(s.kpis["k"]) == {1.0}


def _object_run(splits, origin, catch, closed, t_end=20 * T):
    b, loop = _loop()
    sim = p.Simulation(b.build(), p.RunOptions(t_end, DT, "pwl"), True)
    sim.set_switch_fn(loop.switch_fn)
    cxx = loop.step_observer._cxx_chain
    cxx.set_solver_dt(DT)
    cxx.set_horizon(t_end)
    sim.set_step_observer(loop.step_observer)
    sim.add_graph_tick(cxx, 1, T, origin, 0 if catch else 2 ** 64 - 1,
                       closed, catch)
    for t in [*splits, t_end]:
        r = sim.run_until(t)
    return np.asarray([d[0] for d in loop.duty_history]), \
        np.asarray(r.states)[-1]


@pytest.mark.parametrize("origin", [float("nan"), 0.0])
@pytest.mark.parametrize("catch, closed", [(False, False), (True, False),
                                           (False, True)])
@pytest.mark.parametrize("splits", [[7 * T], [7.3 * T], [7 * T, 13.3 * T]])
def test_a_split_object_run_ticks_the_graph_as_one_run(origin, catch, closed,
                                                       splits):
    """Simulation.run_until continuations keep a graph group's grid (an
    origin NaN = the first call's t0) and take the graph's own next index:
    the registered k0 / catch_up serve the first call only. Before, a NaN
    origin restarted the grid at each split (21 ticks, at 7.3T, 8.3T, ..)
    and catch_up re-fired every instant from k0 at each split (27 / 41).
    Under the split (release default) a stop at 7T, an ulp above the grid point,
    read 3.510740 V against 3.511247 V until the cursor took the snapshot time
    (integration-10, test_simulation_object.py::test_split_run_until_off_grid_*)."""
    full_t, full_x = _object_run([], origin, catch, closed)
    t, x = _object_run(splits, origin, catch, closed)
    assert len(full_t) == len(t) == 20 + closed  # closed: the one at t_end
    np.testing.assert_allclose(t, full_t, rtol=0, atol=1e-12)
    np.testing.assert_allclose(x, full_x, rtol=1e-9, atol=1e-12)
