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

import math
import pickle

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


def _per_step_output_seen_by_the_restart_window(**kw):
    """A step_observer sets u = (its call count) every step, b_extra_fn applies
    u to a source over an L; L·di/dt reads the voltage each step applied. A
    pulse current edge at 0.8 ms into a separate RC opens a restart window."""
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

    r = p.simulate(b, t_end=1e-3, dt=dt, step_observer=obs, b_extra_fn=bx, **kw)
    applied = [float(x) for x in (r.i("L")[1:] - r.i("L")[:-1]) * 1e-3 / dt]
    return applied[78:84]  # the steps ending at 0.79 ... 0.84 ms


def test_a_per_step_b_extra_reads_the_mean_of_two_outputs_without_the_restart_rule():
    got = _per_step_output_seen_by_the_restart_window(discontinuity_restart=False)
    assert got == pytest.approx([78.47 + k for k in range(6)], abs=0.01)


def test_a_per_step_b_extra_keeps_its_timing_inside_a_restart_window():
    got = _per_step_output_seen_by_the_restart_window()
    assert got == pytest.approx([78.47 + k for k in range(6)], abs=0.01)


@pytest.mark.parametrize("with_observer", [False, True])
def test_smooth_analytical_b_extra_is_second_order_across_restart_windows(with_observer):
    """A smooth analytical b_extra_fn(t) keeps 2nd-order convergence across
    discontinuity_restart=True restart windows, with or without a step_observer."""
    w = 2.0 * math.pi * 1000.0
    tau_rc = 1e-3
    t_end = 1e-3
    v_exact = (
        10.0 / (1.0 + (w * tau_rc) ** 2)
        * (math.sin(w * t_end) - w * tau_rc * math.cos(w * t_end)
           + w * tau_rc * math.exp(-t_end / tau_rc))
    )
    errs = []
    for dt in (4e-5, 2e-5, 1e-5):
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "s", "gnd", 0.0)
        b.add_resistor("R", "s", "a", 1e3)
        b.add_capacitor("C", "a", "gnd", 1e-6)
        b.add_capacitor("Cw", "w", "gnd", 1e-3)
        b.add_resistor("Rw", "w", "gnd", 1e4)
        b.add_pulse_current_source("T", "gnd", "w", 0.0, 1.5, 0.2e-3, 0.3e-3)
        src = b.pool.branch_var_id_for_source(b.branch_id_of("V"), b.graph)
        n = b.pool.state_size(b.graph)

        def bx(t, src=src, n=n):
            out = [0.0] * n
            out[src] = -10.0 * math.sin(w * t)
            return out

        obs = (lambda _t, _x: None) if with_observer else None
        r = p.simulate(b, t_end=t_end, dt=dt, step_observer=obs, b_extra_fn=bx,
                       discontinuity_restart=True)
        assert r.n_restart_steps >= 6
        errs.append(abs(float(r.v("a")[-1]) - v_exact))
    assert errs[0] / errs[1] > 3.8
    assert errs[1] / errs[2] > 3.8


def test_declared_b_extra_jump_stays_zoh_exact():
    """Declared jumps (ControlGraph drive_source and b_extra_next_jump) must
    never be interpolated with the previous step's value."""
    ts = 1e-4
    a = math.exp(-0.1)
    pp = a - 2.0 * (1.0 - a)
    v10_ref = (2.0 / 3.0) * (1.0 - pp ** 10)

    b = p.CircuitBuilder()
    ch = p.MixedDomainBlockChain(rate=p.Rate(ts))
    ch.add("err", p.Subtract(), inputs=dict(a=1.0, b="v"), output="e")
    ch.add("kp", p.Gain(k=2.0), inputs=dict(x="channel:e"), output="u")
    ch.drive_source(b, "u", ("v", "u", "gnd"))
    b.add_resistor("R", "u", "v", 1e3)
    b.add_capacitor("C", "v", "gnd", 1e-6)
    obs = ch.make_step_observer(b, dt=1e-7)
    r = p.simulate(b, 21 * ts, engine="pwl", dt=1e-7, step_observer=obs,
                   discontinuity_restart=True)
    t = np.asarray(r.times)
    i10 = int(np.argmin(np.abs(t - 10 * ts)))
    assert float(r.v("v")[i10]) == pytest.approx(v10_ref, abs=1e-9)

    # Also a custom step_observer + b_extra_fn with next_jump_after
    tau = 5e-4
    b2 = p.CircuitBuilder()
    b2.add_voltage_source("Vu", "u", "gnd", 0.0)
    b2.add_resistor("R", "u", "v", 1e3)
    b2.add_capacitor("C", "v", "gnd", 1e-6)
    n2 = int(b2.pool.state_size(b2.graph))
    row = int(b2.pool.branch_var_id_for_source(int(b2.branch_id_of("Vu")), b2.graph))

    def bex(t):
        out = np.zeros(n2)
        out[row] = -(1.0 if t >= tau else 0.0)
        return out

    bex.next_jump_after = lambda t: tau if t < tau else math.inf
    r2 = p.simulate(b2, 1e-3, dt=1e-6, b_extra_fn=bex,
                    step_observer=lambda _t, _x: None, discontinuity_restart=True)
    t2 = np.asarray(r2.times)
    exact = np.where(t2 >= tau, 1.0 - np.exp(-(t2 - tau) / 1e-3), 0.0)
    assert np.max(np.abs(np.asarray(r2.v("v")) - exact)) < 1e-7


def test_mid_restart_window_snapshot_resume_parity():
    """Stopping mid-restart-window and resuming (in memory or via pickle)
    must match the uninterrupted run bit-for-bit when a step_observer-driven
    b_extra_fn is active."""
    dt = 1e-5

    def build_and_run(t_start=0.0, t_end=1e-3, **kw):
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "s", "gnd", 0.0)
        b.add_resistor("R", "s", "a", 1e-3)
        b.add_inductor("L", "a", "gnd", 1e-3)
        b.add_capacitor("C", "w", "gnd", 1e-3)
        b.add_resistor("Rw", "w", "gnd", 1e4)
        b.add_pulse_current_source("T", "gnd", "w", 0.0, 1.5, 0.5e-3, 0.3e-3)
        src = b.pool.branch_var_id_for_source(b.branch_id_of("V"), b.graph)
        n = b.pool.state_size(b.graph)
        u = [0.0]

        def obs(t, _x):
            u[0] = float(round(t / dt))

        def bx(_t):
            out = [0.0] * n
            out[src] -= u[0]
            return out

        return p.simulate(b, t_start=t_start, t_end=t_end, dt=dt,
                          step_observer=obs, b_extra_fn=bx,
                          discontinuity_restart=True, **kw)

    full = build_and_run()
    t_split = 0.81e-3  # 1 step into the 0.80 ms restart window: 2 restart steps left
    head = build_and_run(t_end=t_split)
    snap = head.final_snapshot
    assert snap.restart_steps_left == 2
    assert len(snap.b_extra_prev) > 0

    k = int(np.argmin(np.abs(np.asarray(full.times) - t_split)))
    for res_snap in (snap, pickle.loads(pickle.dumps(snap))):
        tail = build_and_run(t_start=float(res_snap.t), resume_from=res_snap)
        np.testing.assert_allclose(
            np.asarray(tail.states),
            np.asarray(full.states)[k:],
            rtol=0.0,
            atol=1e-12,
        )


def test_per_step_b_extra_keeps_timing_through_a_split_gate_edge():
    """With event splitting on, a gate edge inside a step keeps the per-step
    b_extra_fn linear ramp across the split pieces."""
    dt = 1e-5
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 0.0)
    b.add_resistor("R", "s", "a", 1e-3)
    b.add_inductor("L", "a", "gnd", 1e-3)
    b.add_voltage_source("Vw", "vw", "gnd", 1.0)
    b.add_switch("Sw", "vw", "w", 100.0, 1e-6)
    b.add_capacitor("Cw", "w", "gnd", 1e-6)
    b.add_resistor("Rw", "w", "gnd", 1e3)
    sw_idx = b.switch_index_of("Sw")
    n_sw = b.graph.num_switches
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

    def sw(t):
        m = p.SwitchStateMask(n_sw)
        m.set(sw_idx, t >= 0.804e-3)
        return m

    r = p.simulate(b, t_end=1e-3, dt=dt, switch_fn=sw,
                   step_observer=obs, b_extra_fn=bx,
                   discontinuity_restart=True,
                   enable_substep_state_correction=True)
    assert r.n_split_steps == 1
    applied = [float(x) for x in (r.i("L")[1:] - r.i("L")[:-1]) * 1e-3 / dt]
    assert applied[78:84] == pytest.approx([78.47 + k for k in range(6)], abs=0.01)


def test_non_b_extra_snapshot_layout_unchanged():
    """Circuits without b_extra_fn emit no b_extra_prev field on SolverSnapshot."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "c", 10.0)
    b.add_capacitor("C", "c", "gnd", 1e-6)
    snap = p.simulate(b, t_end=1e-5, dt=1e-7, engine="pwl").final_snapshot
    assert snap.b_extra_prev == []
    assert len(snap.__getstate__()) == 19


def test_periodic_switching_continuous_b_extra_with_passive_observer_stays_second_order():
    """Under periodic 50 kHz switching (many restart windows) with a passive
    logging step_observer, a continuous b_extra_fn(t) (linear ramp and sine)
    must remain 2nd order (not degrade to 1st order via theta^2 scaling)."""
    f_sw = 50e3
    t_sw = 1.0 / f_sw
    t_end = 1.0e-3
    tau_rc = 1.0e-3
    w = 2.0 * math.pi * 1000.0

    # Exact solutions on RC (R=1k, C=1u -> tau_rc=1ms) with v(0)=0:
    # 1) ramp u(t) = 10 * (t / 1e-3): v(t) = 10 * (t/tau - 1 + exp(-t/tau))
    v_ramp_exact = 10.0 * (t_end / tau_rc - 1.0 + math.exp(-t_end / tau_rc))
    # 2) sine u(t) = 10 * sin(w*t)
    v_sine_exact = (
        10.0 / (1.0 + (w * tau_rc) ** 2)
        * (math.sin(w * t_end) - w * tau_rc * math.cos(w * t_end)
           + w * tau_rc * math.exp(-t_end / tau_rc))
    )

    for kind, v_exact in (("ramp", v_ramp_exact), ("sine", v_sine_exact)):
        errs = []
        for dt in (4e-6, 2e-6, 1e-6):
            b = p.CircuitBuilder()
            b.add_voltage_source("V", "s", "gnd", 0.0)
            b.add_resistor("R", "s", "a", 1e3)
            b.add_capacitor("C", "a", "gnd", 1e-6)
            # Separate 50 kHz switching leg opening a restart window every edge
            b.add_voltage_source("Vw", "vw", "gnd", 5.0)
            b.add_switch("Sw", "vw", "w", 100.0, 1e-6)
            b.add_capacitor("Cw", "w", "gnd", 1e-6)
            b.add_resistor("Rw", "w", "gnd", 1e3)
            sw_idx = b.switch_index_of("Sw")
            n_sw = b.graph.num_switches
            src = b.pool.branch_var_id_for_source(b.branch_id_of("V"), b.graph)
            n = b.pool.state_size(b.graph)

            def sw(t, sw_idx=sw_idx, n_sw=n_sw):
                m = p.SwitchStateMask(n_sw)
                m.set(sw_idx, (t % t_sw) < 0.5 * t_sw)
                return m

            def bx(t, kind=kind, src=src, n=n):
                out = [0.0] * n
                if kind == "ramp":
                    out[src] = -10.0 * (t / 1e-3)
                else:
                    out[src] = -10.0 * math.sin(w * t)
                return out

            log = []
            r = p.simulate(b, t_end=t_end, dt=dt, switch_fn=sw,
                           step_observer=lambda t, _x, log=log: log.append(t),
                           b_extra_fn=bx, discontinuity_restart=True)
            assert r.n_restart_steps >= 150
            errs.append(abs(float(r.v("a")[-1]) - v_exact))
        assert errs[0] / errs[1] > 3.8, (kind, errs)
        assert errs[1] / errs[2] > 3.8, (kind, errs)
