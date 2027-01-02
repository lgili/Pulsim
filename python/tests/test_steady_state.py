"""Periodic steady state by shooting on the monodromy map (F.2).

Getting a converter to steady state costs a long transient today
— and you must guess how long. The one-period map is affine while
the switching pattern holds, so the periodic orbit is ONE linear
solve, `(I - Phi) h* = c`, with no shooting iteration.

Two things this file pins that were learned by measuring:

* The map's state is the COMPANION HISTORY, not the MNA vector.
  A monodromy built on `x` converges to the fixed point of a
  different dynamical system — one that resets its history every
  period. It is stable to 1e-15 across six periods and still
  0.14% wrong, which is precisely what makes it dangerous.
* A gate schedule whose duty edge lands on a different STEP in
  different periods makes the system not T-periodic at all, so
  no exact orbit exists. The one-period residual cannot see it
  (that period is self-consistent); the multi-period drift can,
  and it is reported by name rather than returned as a number.
"""

import time

import numpy as np
import pytest

import pulsim as p
from pulsim.steady_state import _linear_history

T = 1e-5          # 100 kHz
DT = 2e-8         # 500 steps per period
NSTEP = int(round(T / DT))
NON = int(round(0.42 * NSTEP))


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_switch("Q1", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, V_th=0.7)
    b.add_inductor("L1", "sw", "vout", 220e-6)
    b.add_capacitor("Cout", "vout", "gnd", 220e-6)
    b.add_resistor("R_L", "vout", "gnd", 8.0)
    return b


def _grid_gate(b):
    """A duty edge pinned to a STEP INDEX: exactly T-periodic."""
    n = b.graph.num_switches
    q = b.switch_index_of("Q1")

    def sf(t):
        m = p.SwitchStateMask(n)
        m.set(q, (int(round(t / DT)) % NSTEP) < NON)
        return m

    return sf


def _float_gate(b):
    """The common idiom, whose edge jitters by a step."""
    n = b.graph.num_switches
    q = b.switch_index_of("Q1")

    def sf(t):
        m = p.SwitchStateMask(n)
        m.set(q, (t / T) % 1.0 < 0.42)
        return m

    return sf


def test_orbit_is_a_fixed_point_and_stays_one():
    b = _buck()
    # probe_scale=0.1: the period map is affine, so a probe well above the
    # restart engine's per-period round-off gives the exact columns (measured
    # residual 2.0e-11; the default 1e-4 probe: 1.9e-8, finding F-6-1 below)
    # release: the grid gate flips at round(t/DT), i.e. mid-step; the default event split
    # locates that flip by bisection, where round-half-even of t/DT differs period to period
    # (drift 4.13e-9 split, 8.7e-13 unsplit): the gate is T-periodic only for an engine that
    # samples it on the grid, so the restart rule runs unsplit here (named). The default's
    # orbit: test_the_split_makes_the_float_gate_periodic
    rule = dict(discontinuity_restart=True, enable_substep_state_correction=False)
    r = p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b), probe_scale=0.1, **rule)
    assert r.residual < 1e-10
    assert r.drift < 1e-10
    assert 0.0 < r.floquet_radius < 1.0     # a stable orbit
    # 100 periods from it must not move.
    far = p.simulate(b, t_end=r.snapshot.t + 100 * T, dt=DT,
                      switch_fn=_grid_gate(b),
                      resume_from=r.snapshot, **rule)
    h_far = _linear_history(far.final_snapshot)
    assert np.abs(h_far - r.history).max() < 1e-10


def test_the_default_probe_finds_the_orbit_to_1e_8():
    b = _buck()
    r = p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b))
    assert r.residual < 1e-8
    assert r.drift < 1e-8


def test_brute_force_converges_toward_the_orbit():
    """The honest comparison. Settling is SLOW here — the Floquet
    radius is 0.997, a 350-period time constant — so a transient
    of any affordable length has not arrived yet. What can be
    asserted is that it keeps moving toward `h*`, which is also
    the argument that `h*` is the better answer: the full 80 ms
    reference (10 s of compute, 8000 periods) lands on
    5.03897 .. 5.03973, and `h*` = 5.03929 sits inside it.
    """
    b = _buck()
    t0 = time.perf_counter()
    r = p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b))
    t_ss = time.perf_counter() - t0
    v_star = r.history[2]                    # v_prev of Cout

    gaps = []
    for t_end in (2e-3, 4e-3, 8e-3):
        ref = p.simulate(_buck(), t_end=t_end, dt=DT,
                          switch_fn=_grid_gate(b))
        vv = np.asarray(ref.v("vout"))
        gaps.append(abs(float(vv[-1]) - v_star))
    assert gaps[0] > gaps[1] > gaps[2]        # converging toward it
    assert gaps[2] < 0.05                      # and getting close

    # And it costs a handful of one-period runs, not thousands.
    assert r.n_period_runs < 20
    print(f"steady_state: {t_ss:.3f} s")       # printed, never asserted (load)


def test_the_snapshot_starts_a_run_in_steady_state():
    b = _buck()
    r = p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b))
    run = p.simulate(b, t_end=r.snapshot.t + 5 * T, dt=DT,
                      switch_fn=_grid_gate(b),
                      resume_from=r.snapshot)
    v = np.asarray(run.v("vout"))
    t = np.asarray(run.times)
    first = v[t < t[0] + T]
    last = v[t > t.max() - T]
    # No settling: the first period's band already equals the
    # last's, which is the whole point.
    assert abs(first.mean() - last.mean()) < 1e-6


def test_a_schedule_that_is_not_grid_periodic_is_named():
    """The one-period residual is tiny and the answer is still
    wrong, because the SYSTEM is not T-periodic. Silence here
    would be a confident wrong number."""
    b = _buck()
    with pytest.raises(ValueError, match="not exactly"):
        # the premise is the on-grid sampling of the restart-less step (named since the
        # release); under the default split the edge is located: the test below
        p.steady_state(b, period=T, dt=DT, switch_fn=_float_gate(b),
                       discontinuity_restart=False)


def test_the_split_makes_the_float_gate_periodic():
    """Release default (restart + split): the float gate's edge at 0.42 T is
    located inside its step, so the system is T-periodic and the orbit is
    the grid gate's on the unsplit restart rule (the same edge, at step 210):
    measured residual / drift 2.8e-12, orbits equal to 1.9e-12 of 5.04."""
    b = _buck()
    f = p.steady_state(b, period=T, dt=DT, switch_fn=_float_gate(b))
    assert f.residual < 1e-10 and f.drift < 1e-10
    b = _buck()
    g = p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b), probe_scale=0.1,
                       discontinuity_restart=True, enable_substep_state_correction=False)
    np.testing.assert_allclose(f.history, g.history, rtol=0, atol=1e-10)


def test_the_one_period_answer_can_still_be_asked_for():
    b = _buck()
    r = p.steady_state(b, period=T, dt=DT,
                        switch_fn=_float_gate(b), verify=False)
    assert np.isfinite(r.history).all()
    assert np.isnan(r.drift)


def test_a_circuit_with_no_affine_orbit_is_refused():
    """A diode whose conduction window moves under the probe makes
    the one-period map non-affine, so there is no fixed point to
    find — and saying so is the only honest output."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "ac", "gnd", 0.0, 10.0,
                               1.0 / T, 0.0)
    b.add_diode("D", "ac", "out", 1e3, 1e-9, 0.7)
    b.add_capacitor("Co", "out", "gnd", 1e-6)
    b.add_resistor("Rl", "out", "gnd", 100.0)
    n = b.graph.num_switches

    def sf(t):
        return p.SwitchStateMask(n)

    # Under the release defaults the diode's commutations are reported
    # (the branch form always; the conductance form with the restart
    # rule), so the pattern check refuses first. The pre-release run
    # (conductance, restart-less) returned EMPTY `commutation_events`
    # and the residual backstop refused ("no periodic orbit": one
    # period from the "answer" moved it by 1.2).
    with pytest.raises(ValueError, match="switching pattern moved"):
        p.steady_state(b, period=T, dt=DT, switch_fn=sf,
                        probe_scale=50.0)


def test_argument_errors_name_what_is_wrong():
    b = _buck()
    with pytest.raises(ValueError, match="period must be"):
        p.steady_state(b, period=0.0, dt=DT)
    with pytest.raises(ValueError, match="dt must be"):
        p.steady_state(b, period=T, dt=0.0)
    with pytest.raises(ValueError, match="caricature"):
        p.steady_state(b, period=T, dt=T / 2)

    static = p.CircuitBuilder()
    static.add_voltage_source("V", "a", "gnd", 5.0)
    static.add_resistor("R", "a", "gnd", 1.0)
    # "linear" is load-bearing since the stateful-device refusal: a
    # circuit whose only dynamic device is a saturable inductor has a
    # periodic state, but not one this affine map can find.
    with pytest.raises(ValueError, match="no linear dynamic devices"):
        p.steady_state(static, period=T, dt=DT)


@pytest.mark.deprecated_surface
@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_a_pulsim_2_0_start_from_warns_once_here_and_finds_the_same_orbit(engine):
    """A start_from without dev_layout (a 2.0 pickle) is still read, through
    the 2.0 views pulsim reads nowhere else; the one warning is steady_state's
    own, at this caller. Measured gap to the same snapshot with its layout:
    pwl 5.7e-13 (the 2.0 payload has no grid), trbdf2 0."""
    import warnings
    from pulsim._pulsim import SolverSnapshot
    b = _buck()
    warm = p.simulate(b, t_end=T, dt=DT, switch_fn=_grid_gate(b),
                      engine=engine).final_snapshot
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        old = (warm.t, list(warm.x), list(warm.history), list(warm.mask),
               [], [], [], [], [], True, list(warm.stamped_mask),
               int(warm.restart_steps_left))
    legacy = SolverSnapshot.__new__(SolverSnapshot)
    legacy.__setstate__(old)
    assert list(legacy.dev_layout) == []
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        a = p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b),
                           start_from=legacy, engine=engine)
    dep = [w for w in got if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1 and "4.0" in str(dep[0].message), dep
    assert dep[0].filename == __file__
    c = p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b),
                       start_from=warm, engine=engine)
    np.testing.assert_allclose(a.history, c.history, rtol=0, atol=1e-9)


def _with(*adders):
    from tests.test_stateful_kinds_pairwise import _im, _pmsm, _tline
    kinds = {"im": _im, "pmsm": _pmsm, "line": _tline}
    b = p.CircuitBuilder()
    for k, name in enumerate(adders):
        kinds[name](b, f"k{k}")
    return b


def test_a_bergeron_line_is_refused_by_name_before_any_run():
    """It was refused only at the first resume, with run_transient's text
    ("the snapshot carries no transmission-line state")."""
    b = _with("line")
    with pytest.raises(p.UnsupportedError, match=r"Bergeron line\(s\) 'Tk0' .*model='pi'") as e:
        p.steady_state(b, period=1e-6, dt=1e-8)
    assert (e.value.feature, e.value.device) == ("transmission_line", "Tk0")


@pytest.mark.parametrize("kinds, named", [
    (("im",), "1 MNA induction machine"),
    (("pmsm", "im"), "1 MNA PMSM, 1 MNA induction machine"),
])
def test_the_mna_induction_machine_is_named_as_itself(kinds, named):
    """It shares the PMSM's state block and was refused as "1 MNA PMSM"."""
    b = _with(*kinds)
    with pytest.raises(ValueError) as e:
        p.steady_state(b, period=20e-6, dt=1e-7)
    assert f"this circuit has {named}, whose" in str(e.value)


@pytest.mark.deprecated_surface
def test_the_2_0_start_from_warning_is_once_per_location_under_the_default_filter():
    """steady_state's own catch_warnings used to reset the registry: 3 of 3."""
    import warnings
    from pulsim._pulsim import SolverSnapshot
    b = _buck()
    warm = p.simulate(b, t_end=T, dt=DT, switch_fn=_grid_gate(b)).final_snapshot
    old = (warm.t, list(warm.x), list(warm.history), list(warm.mask),
           [], [], [], [], [], True, list(warm.stamped_mask), int(warm.restart_steps_left))
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("default")
        for _ in range(3):
            legacy = SolverSnapshot.__new__(SolverSnapshot)
            legacy.__setstate__(old)
            p.steady_state(b, period=T, dt=DT, switch_fn=_grid_gate(b), start_from=legacy)
    # steady_state's own warning; the 2.0 __setstate__ above warns too (3.2,
    # once at its own line under this filter) and is not the subject here
    assert sum(issubclass(w.category, DeprecationWarning)
               and "start_from" in str(w.message) for w in got) == 1
