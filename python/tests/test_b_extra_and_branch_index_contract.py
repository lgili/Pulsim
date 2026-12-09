"""Two contracts the examples audit found misread, pinned so they cannot
drift silently (both are documented, not defects):

* ``b_extra`` adds to the residual F = J·x + b. On a voltage source's
  row an entry e gives v(+) − v(−) = V − e; three induction-motor
  scripts wrote +v and drove the machine with −v. On a node row it draws
  a current e out of the node.
* ``pool.branch_var_id_for_*`` returns ``num_nodes + k``: a node added
  afterwards moves it. The MMC dq script cached (26, 28, 30) before the
  build finished; the real slots were (28, 29, 30).
"""
from __future__ import annotations

import numpy as np
import pytest

import pulsim as p


def test_b_extra_is_a_residual_addend():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 0.0)
    b.add_resistor("Ra", "a", "gnd", 1.0)
    b.add_resistor("Rn", "n", "gnd", 1.0)
    n = b.pool.state_size(b.graph)
    ks = b.pool.branch_var_id_for_source(b.branch_id_of("V"), b.graph)
    kn = b.node_id_of("n")

    def bx(_t):
        out = [0.0] * n
        out[ks] = 10.0
        out[kn] = 2.0
        return out

    r = p.simulate(b, t_end=1e-5, dt=1e-6, b_extra_fn=bx)
    assert r.v("a")[-1] == pytest.approx(-10.0, abs=1e-9)
    assert r.v("n")[-1] == pytest.approx(-2.0, abs=1e-9)


def test_branch_index_moves_when_a_node_is_added():
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 1.0)
    b.add_inductor("L1", "a", "x", 1e-3)
    b.add_resistor("R1", "x", "gnd", 1.0)
    lid = b.branch_id_of("L1")
    early = b.pool.branch_var_id_for_inductor(lid, b.graph)
    assert early == b.graph.num_nodes + 1  # after the source's current
    b.add_resistor("R2", "y", "gnd", 1.0)  # one more node
    late = b.pool.branch_var_id_for_inductor(lid, b.graph)
    assert late == early + 1
    r = p.simulate(b, t_end=20e-3, dt=1e-5)
    assert r.states[-1][late] == pytest.approx(r.i("L1")[-1], rel=1e-9)
    assert r.i("L1")[-1] == pytest.approx(1.0, rel=1e-3)


def _per_step_output_seen_by_the_restart_window(declare=False, **kw):
    """A step_observer sets u = (its call count) every step, b_extra_fn applies
    u to a source over an L; L·di/dt reads the voltage each step applied. A
    pulse current edge at 0.8 ms into a separate RC opens a restart window.
    declare: the b_extra_fn carries `interpolate_between_steps = True`."""
    dt = 1e-5
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 0.0)
    b.add_resistor("R", "s", "a", 1e-3)
    b.add_inductor("L", "a", "gnd", 1e-3)
    b.add_capacitor("C", "w", "gnd", 1e-3)
    b.add_resistor("Rw", "w", "gnd", 1e4)
    b.add_pulse_current_source("T", "gnd", "w", 0.0, 1.5, 0.5e-3, 0.3e-3)
    src = b.pool.branch_var_id_for_source(b.branch_id_of("V"), b.graph)
    n = b.pool.state_size(b.graph)
    u, calls = [0.0], []

    def obs(_t, _x):
        u[0] = float(len(calls))
        calls.append(u[0])

    def bx(_t):
        out = [0.0] * n
        out[src] -= u[0]
        return out

    if declare:
        bx.interpolate_between_steps = True
    r = p.simulate(b, t_end=1e-3, dt=dt, step_observer=obs, b_extra_fn=bx, **kw)
    applied = [float(x) for x in (r.i("L")[1:] - r.i("L")[:-1]) * 1e-3 / dt]
    return applied[78:84]  # the steps ending at 0.79 ... 0.84 ms


def test_a_per_step_b_extra_reads_the_mean_of_two_outputs_without_the_restart_rule():
    got = _per_step_output_seen_by_the_restart_window(discontinuity_restart=False)
    assert got == pytest.approx([78.47 + k for k in range(6)], abs=0.01)


def test_an_undeclared_per_step_b_extra_reads_its_new_value_inside_a_restart_window():
    """The default reads b_extra_fn at each solve's time: a value the observer holds reads
    its new value for the whole restart step (right for a held value that jumps, as the M3C
    controller's; half a step early for a sampled ramp). The three restart steps after the
    edge apply 80.968 / 81.967 / 82.966 V; the plain steps the mean of two outputs."""
    got = _per_step_output_seen_by_the_restart_window()
    assert got == pytest.approx([78.47, 79.47, 80.968, 81.967, 82.966, 83.47], abs=0.01)


def test_a_declared_linear_b_extra_keeps_its_timing_inside_a_restart_window():
    """`b_extra_fn.interpolate_between_steps = True`: a read inside a step is the line between
    the step-end values, so the restart steps apply the mean of two outputs too (80.968 /
    81.967 / 82.966 V before; update-3.0-follow-ups 4.2)."""
    got = _per_step_output_seen_by_the_restart_window(declare=True)
    assert got == pytest.approx([78.47 + k for k in range(6)], abs=0.01)


def _sampled_sine_restart_errors(dt, declare):
    """A step_observer samples u = sin(w t) at each grid instant; b_extra_fn applies it to a
    source over 1 mH. Pulse edges every 50 us elsewhere open restart windows. Returns the
    largest error of the voltage each step applied (L·di/dt) against the continuous sine's
    mean over that step, over the steps inside a restart window."""
    w = 2 * np.pi * 2e3
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 0.0)
    b.add_resistor("R", "s", "a", 1e-6)
    b.add_inductor("L", "a", "gnd", 1e-3)
    b.add_capacitor("C", "y", "gnd", 1e-6)
    b.add_resistor("Ry", "y", "gnd", 10.0)
    b.add_pulse_voltage_source("P", "z", "gnd", 0.0, 1.0, 10e-6, 25e-6, period=50e-6)
    b.add_resistor("Rz", "z", "y", 10.0)
    src = b.pool.branch_var_id_for_source(b.branch_id_of("V"), b.graph)
    n = b.pool.state_size(b.graph)
    u = [0.0]

    def obs(t, _x):
        u[0] = np.sin(w * t)

    def bx(_t):
        out = np.zeros(n)
        out[src] = -u[0]
        return out

    if declare:
        bx.interpolate_between_steps = True
    r = p.simulate(b, t_end=4e-4, dt=dt, step_observer=obs, b_extra_fn=bx)
    t = np.asarray(r.times)
    applied = np.diff(np.asarray(r.i("L"))) * 1e-3 / dt
    exact = (np.cos(w * t[:-1]) - np.cos(w * t[1:])) / (w * dt)
    # the restart steps: the three after each pulse edge (an edge at 10 + 25k us)
    edge = np.floor((t[:-1] - 10e-6) / 25e-6 + 1e-9)
    after = t[:-1] - (10e-6 + 25e-6 * edge)
    win = (edge >= 0) & (after < 3 * dt - 1e-12) & (t[:-1] > 0)
    assert win.sum() >= 30
    return np.abs(applied - exact)[win].max()


def test_a_declared_linear_b_extra_is_second_order_inside_restart_windows():
    """Refinement study (update-3.0-follow-ups 4.1): on the restart steps the undeclared
    read is first order (the new sample for the whole step, off by about u'·dt/2), the
    declared line second order (its error falls about 4x per halving)."""
    dts = (2e-6, 1e-6, 5e-7)
    lin = [_sampled_sine_restart_errors(dt, True) for dt in dts]
    held = [_sampled_sine_restart_errors(dt, False) for dt in dts]
    for e0, e1 in zip(lin, lin[1:]):
        assert e1 <= e0 / 3.0, lin
    for e0, e1 in zip(held, held[1:]):
        assert e0 / 2.6 <= e1 <= e0 / 1.6, held
    assert lin[-1] <= held[-1] / 100.0, (lin, held)


def test_a_linear_b_extra_cannot_also_declare_jumps():
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    b.add_capacitor("C", "a", "gnd", 1e-6)
    n = b.pool.state_size(b.graph)

    def bx(_t):
        return [0.0] * n

    bx.interpolate_between_steps = True
    bx.next_jump_after = lambda t: float("inf")
    with pytest.raises(p.UnsupportedError, match="interpolate_between_steps"):
        p.simulate(b, t_end=1e-5, dt=1e-6, b_extra_fn=bx)


def _per_step_output_applied(declare, split=False, resume=False, **kw):
    """As _per_step_output_seen_by_the_restart_window: a step_observer sets u = its call count,
    b_extra_fn applies u over 1 mH, L·di/dt reads what each step applied (steps 76..85).
    split: the event is a diode whose current crosses zero inside the step ending at 0.81 ms
    (a split step, then restart steps) instead of the pulse edge. resume: the run stops at
    0.5 ms and goes on from its final snapshot (resume_from), the callables kept."""
    import warnings
    dt = 1e-5

    def mk():
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "s", "gnd", 0.0)
        b.add_resistor("R", "s", "a", 1e-3)
        b.add_inductor("L", "a", "gnd", 1e-3)
        if split:
            b.add_sine_voltage_source("Vs", "x", "gnd", 0.0, 1.0, 1 / (2 * 0.8035e-3))
            b.add_diode("D", "x", "y", 1e3, 1e-9)
            b.add_resistor("Ry", "y", "gnd", 10.0)
        else:
            b.add_capacitor("C", "w", "gnd", 1e-3)
            b.add_resistor("Rw", "w", "gnd", 1e4)
            b.add_pulse_current_source("T", "gnd", "w", 0.0, 1.5, 0.5e-3, 0.3e-3)
        return b
    b = mk()
    src = b.pool.branch_var_id_for_source(b.branch_id_of("V"), b.graph)
    n = b.pool.state_size(b.graph)
    u, calls = [0.0], []

    def obs(_t, _x):
        u[0] = float(len(calls))
        calls.append(u[0])

    def bx(_t):
        out = [0.0] * n
        out[src] -= u[0]
        return out

    if declare:
        bx.interpolate_between_steps = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if resume:
            r1 = p.simulate(b, t_end=0.5e-3, dt=dt, step_observer=obs, b_extra_fn=bx, **kw)
            r = p.simulate(mk(), t_start=r1.final_snapshot.t, t_end=1e-3, dt=dt, step_observer=obs,
                           b_extra_fn=bx, resume_from=r1.final_snapshot, **kw)
            i = np.concatenate([np.asarray(r1.i("L")), np.asarray(r.i("L"))[1:]])
        else:
            r = p.simulate(b, t_end=1e-3, dt=dt, step_observer=obs, b_extra_fn=bx, **kw)
            i = np.asarray(r.i("L"))
    return (i[1:] - i[:-1]) * 1e-3 / dt, r


@pytest.mark.parametrize("case", ["split", "resume"])
def test_a_declared_linear_b_extra_keeps_its_timing_in_split_steps_and_after_a_resume(case):
    """The declaration reaches a split step's pieces (a diode turning off inside a step) and a
    resumed run's restart steps: each step applies the mean of two outputs, one more each step
    (step-to-step change 0.999 V measured); undeclared, the split / restart steps read the new
    value (changes up to 1.5 V). A resumed run's first step reads by calls (nothing to
    interpolate from yet); its restart window here is 30 steps later."""
    kw = dict(split=case == "split", resume=case == "resume")
    lin, r = _per_step_output_applied(True, **kw)
    held, _ = _per_step_output_applied(False, **kw)
    if case == "split":
        assert r.n_split_steps >= 1
    assert np.allclose(np.diff(lin[76:86]), 1.0, atol=0.01), lin[76:86]
    assert np.abs(np.diff(held[76:86]) - 1.0).max() >= 0.3, held[76:86]


def _declared_b(n):
    def bx(_t):
        return [0.0] * n
    bx.interpolate_between_steps = True
    return bx


def _rl():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 1.0)
    b.add_resistor("R", "s", "a", 1.0)
    b.add_inductor("L", "a", "gnd", 1e-3)
    return b


def _source_term_warnings(fn):
    """The SourceTermWarnings fn emits; each is attributed to this file (the caller)."""
    import warnings
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        fn()
    got = [w for w in wl if issubclass(w.category, p.SourceTermWarning)]
    assert all(w.filename == __file__ for w in got), [w.filename for w in got]
    return [str(w.message) for w in got]


@pytest.mark.parametrize("hook_declares", [False, True])
def test_a_declaration_summed_with_an_undeclared_part_is_reported(hook_declares):
    """A composed b_extra (a step hook's, an M3C's, a control graph's sources) keeps the
    declaration only when every part declares it; dropping it says so (SourceTermWarning)."""
    b = _rl()
    n = b.pool.state_size(b.graph)
    hb = _declared_b(n) if hook_declares else (lambda _t: [0.0] * n)
    got = _source_term_warnings(lambda: p.simulate(
        b, t_end=1e-5, dt=1e-6, b_extra_fn=_declared_b(n), on_cache=lambda _c: (None, hb)))
    if hook_declares:
        assert got == []
    else:
        assert len(got) == 1 and "summed with a part that does not declare it" in got[0], got


@pytest.mark.parametrize("engine", ["trbdf2", "dsed"])
def test_a_declaration_on_another_engine_is_reported(engine):
    b = _rl()
    n = b.pool.state_size(b.graph)
    kw = dict(allow_implicit_segments=True) if engine == "dsed" else {}
    got = _source_term_warnings(lambda: p.simulate(
        b, t_end=1e-5, dt=1e-6, engine=engine, b_extra_fn=_declared_b(n), **kw))
    assert len(got) == 1 and f"engine='{engine}'" in got[0], got


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_the_simulation_object_reports_a_declaration_it_does_not_apply(engine):
    """Simulation.set_source_term: the declaration is applied on 'pwl' (its run_until chunks
    each start a run whose first step reads by calls), reported on 'trbdf2'."""
    b = _rl()
    n = b.pool.state_size(b.graph)
    sim = p.Simulation(b.build(), p.RunOptions(t_end=1e-5, dt=1e-6, engine=engine))
    got = _source_term_warnings(lambda: sim.set_source_term(_declared_b(n)))
    if engine == "pwl":
        assert got == []
    else:
        assert len(got) == 1 and "pwl only" in got[0], got
    sim.run()


def test_run_fra_reports_a_base_declaration_it_sums_with_its_injection():
    """run_fra adds its sine injection to base_b_extra_fn; the sum is not linear between the
    grid instants, so the declaration is dropped, and now said so once."""
    from pulsim.fra import run_fra
    b = _rl()
    n = b.pool.state_size(b.graph)
    a = b.node_id_of("a")
    got = _source_term_warnings(lambda: run_fra(
        b, frequencies=[1e3], injection_state_idx=a, injection_amplitude=1e-3,
        measurements=[a], periods_settle=1, periods_measure=1, base_b_extra_fn=_declared_b(n)))
    assert len(got) == 1 and "run_fra" in got[0], got
