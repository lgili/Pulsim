"""engine='auto' is the DEFAULT, and it ROUTES.

v2.0 breaking change. `auto` does not mean "the variable-step
engine" — it means "pick the engine". The measurement that shaped
this: flipping the default to the variable engine outright broke
190 of the suite's tests (66 observers with no cadence, 51
`start_from_dc_op`, 15 nonlinear circuits, 13 MMC arms, …). With
routing, zero break.

The rule a user has to hold in their head is one line:

    dt given  ->  fixed step, exactly as before
    no dt     ->  the engine picks, and takes the variable-step
                  path whenever the circuit qualifies

so the new engine is opt-in by OMISSION, and `result.engine_used`
always says which one ran (plus `engine_route_reason` when `auto`
did not pick the variable one).
"""

import numpy as np
import pytest

import pulsim as p


def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 5.0)
    b.add_resistor("R", "in", "n1", 1e3)
    b.add_capacitor("C", "n1", "gnd", 1e-6)
    return b


def _rc_unsupported():
    """A circuit the variable-step engine genuinely cannot serve.

    NO DEVICE KIND blocks the router any more — see
    `test_no_device_kind_blocks_the_router` below. Nonlinear diodes
    and MOSFETs were always served (each stage becomes a Newton
    solve), and the five devices that carry state each have a
    derived BDF2 second stage now. The saturable inductor was the
    last holdout and used to sit here.

    What remains is structural rather than physical: a C BLOCK
    samples its `fn` on a fixed dt grid, so a variable step has no
    grid to fire it on. It is attached to the BUILDER, which is what
    lets it stand in for the old fixture.
    """
    b = _rc()

    def _tick(t, dt, inp, out, state):
        out[0] = 0.0

    p.add_c_block(b, inputs=[], outputs=[("i", "n1", "gnd")],
                  dt=1e-4, fn=_tick)
    return b


def test_default_is_auto():
    import inspect
    sig = inspect.signature(p.simulate)
    assert sig.parameters["engine"].default == "auto"


def test_no_dt_linear_takes_the_variable_engine():
    res = p.simulate(_rc(), t_end=1e-3)      # no engine, no dt
    assert res.engine_used == "trbdf2"
    assert res.engine_route_reason is None
    t = np.asarray(res.times)
    ref = 5.0 * (1.0 - np.exp(-t / 1e-3))
    assert np.abs(np.asarray(res.v("n1")) - ref).max() < 1e-3


def test_explicit_dt_still_means_fixed_step():
    """The rule that keeps every existing script's answer.

    Reading a user's dt as the variable engine's step CEILING
    changed answers silently — measured 4.985 -> 4.968 V on a
    closed-loop buck. An explicit dt is a request, not a hint.
    """
    res = p.simulate(_rc(), t_end=1e-3, dt=1e-6)
    assert res.engine_used == "pwl"
    assert "explicit dt" in res.engine_route_reason
    # bit-identical to naming the engine outright
    ref = p.simulate(_rc(), t_end=1e-3, dt=1e-6, engine="pwl")
    assert np.array_equal(np.asarray(res.states),
                           np.asarray(ref.states))


def test_nonlinear_devices_are_served_not_routed_away():
    """Newton per stage: a real diode no longer sends a run to the
    fixed engine."""
    from pulsim import _pulsim as _k
    b = _rc()
    b.add_nonlinear_diode("D", "n1", "gnd", _k.IdealDiodeParams(), allow_non_passive=True)
    res = p.simulate(b, t_end=1e-3)          # no dt
    assert res.engine_used == "trbdf2"


def test_unsupported_circuit_routes_and_says_why():
    res = p.simulate(_rc_unsupported(), t_end=1e-3, dt=1e-6)
    assert res.engine_used == "pwl"
    assert "C block" in res.engine_route_reason


def test_unsupported_and_no_dt_asks_for_one():
    with pytest.raises(ValueError) as e:
        p.simulate(_rc_unsupported(), t_end=1e-3)
    msg = str(e.value)
    assert "C block" in msg            # the blocker, named
    assert "pass dt=" in msg           # and what to do about it


def test_trbdf2_refuses_where_auto_routes():
    """Naming the engine means you want to KNOW."""
    # (C blocks no longer qualify: trbdf2 runs them since task 9.3)
    with pytest.raises(ValueError, match="max_dt_halvings"):
        p.simulate(_rc(), t_end=1e-3, dt=1e-6, engine="trbdf2",
                   max_dt_halvings=4)


def test_no_device_kind_blocks_the_router():
    """The statement the fixture above no longer makes. Every device
    that carries state has a derived TR-BDF2 second stage, so no
    CIRCUIT routes away from the variable engine — only kwargs and
    builder-level features do. A device blocker creeping back would
    silently cost that device's users the adaptive engine, which is
    exactly the kind of regression nothing else here would catch."""
    from pulsim import _pulsim as _k
    b = _rc()
    b.add_saturable_inductor("Lsat", "n1", "gnd", L_0=1e-3,
                              I_sat=2.0, L_residual=1e-4)
    b.add_nonlinear_diode("D", "n1", "gnd", _k.IdealDiodeParams(), allow_non_passive=True)
    b.add_lauritzen_diode("Dl", "n1", "gnd", tau=1e-7, T_M=1e-8)
    b.add_igbt_level1("Q", "in", "e", "g", 1.5, 0.05, 5.0,
                      tau_tail=1e-6, k_tail=0.3)
    b.add_resistor("Re", "e", "gnd", 1.0)
    b.add_voltage_source("Vg", "g", "gnd", 0.0)
    b.add_pmsm_mna("M", "ua", "ub", "uc", "nn", "w", "th",
                   R_s=0.5, L_d=1e-3, L_q=3e-3, psi_pm=0.05,
                   pole_pairs=4, J=1e-3, B=1e-4)
    res = p.simulate(b, t_end=1e-4)      # no dt — router's choice
    assert res.engine_used == "trbdf2", res.engine_route_reason


def test_trbdf2_reads_dt_as_the_step_ceiling():
    res = p.simulate(_rc(), t_end=1e-3, dt=1e-5, engine="trbdf2")
    assert res.engine_used == "trbdf2"
    assert np.diff(np.asarray(res.times)).max() <= 1e-5 * 1.001


def test_routed_run_refuses_kwargs_the_destination_ignores():
    """A kwarg the engine the run lands on cannot honour is refused by
    name (add-kernel-simulation-object; it was a warning, then ignored)."""
    with pytest.raises(p.UnsupportedError, match="rtol") as e:
        p.simulate(_rc(), t_end=1e-3, dt=1e-6, rtol=1e-6)
    assert (e.value.engine, e.value.feature) == ("pwl", "rtol")


def test_engine_used_is_stamped_on_every_path():
    assert p.simulate(_rc(), t_end=1e-3, dt=1e-6,
                       engine="pwl").engine_used == "pwl"
    assert p.simulate(_rc(), t_end=1e-3,
                       engine="trbdf2").engine_used == "trbdf2"
    assert p.simulate(_rc(), t_end=1e-3, rtol=1e-6,
                       engine="dsed").engine_used == "dsed"


def test_unknown_engine_lists_the_valid_ones():
    with pytest.raises(ValueError, match="trbdf2"):
        p.simulate(_rc(), t_end=1e-3, engine="bogus")


def _rc_run(engine, **kw):
    r = p.simulate(_rc(), t_end=1e-3, engine=engine, **kw)
    t = np.asarray(r.times)
    err = np.max(np.abs(np.asarray(r.v("n1")) - 5.0 * (1.0 - np.exp(-t / 1e-3))))
    return r, t, err


@pytest.mark.parametrize("name, kw, engine, grid", [
    ("pwl", dict(dt=1e-5), "pwl", p.GridKind.Uniform),
    ("trbdf2", {}, "trbdf2", p.GridKind.Accepted),
    ("exact", {}, "dsed", p.GridKind.Accepted),
    ("dsed", {}, "dsed", p.GridKind.Accepted),
    ("auto", dict(dt=1e-5), "pwl", p.GridKind.Uniform),   # dt given: the fixed step
    ("auto", {}, "trbdf2", p.GridKind.Accepted),          # no dt: the variable step (exact stays opt-in)
])
def test_each_engine_name_runs_its_own_strategy(name, kw, engine, grid):
    """refactor-unified-transient-stepper 16.2 (D11 as shipped: 'auto' keeps 3.x
    routing, AUTO_EXACT_ROUTE off). The route record (engine_used, res.stats.engine,
    res.grid) names the strategy, and the run shows it on RC = 1 ms from 0 V:
    the exact engine is the closed form to round-off (measured 4.4e-15 V), the
    trapezoid on dt = 1e-5 is off by its O(h^2) error (1.5e-5 V), TR-BDF2 at its
    default tolerances by 7.4e-8 V over 1003 accepted steps."""
    r, t, err = _rc_run(name, **kw)
    assert r.engine_used == engine and r.stats.engine == engine and r.grid == grid
    if engine == "dsed":
        assert r.stats.n_exact_steps > 0 and r.stats.n_solves == 0
        assert err <= 1e-12
    elif engine == "pwl":
        np.testing.assert_allclose(np.diff(t), 1e-5, rtol=1e-9)
        assert 1e-6 < err < 1e-4
    else:
        assert r.stats.n_accept == len(t) - 1 and r.stats.n_exact_steps == 0
        assert 1e-9 < err < 1e-6


def test_auto_runs_the_same_code_as_the_engine_it_names():
    """'auto' only picks: its run is bit-identical to the named engine's."""
    for kw, named in ((dict(dt=1e-5), "pwl"), ({}, "trbdf2")):
        a, b = p.simulate(_rc(), t_end=1e-3, **kw), p.simulate(_rc(), t_end=1e-3, engine=named, **kw)
        assert np.array_equal(np.asarray(a.times), np.asarray(b.times))
        assert np.array_equal(np.asarray(a.states), np.asarray(b.states))


def test_dsed_and_exact_are_one_code_path_bit_identical():
    """'exact' is rewritten to 'dsed' at the top of simulate() (one code path), so
    the two names give the same bits: an RC and an ideal DCM buck with a located
    diode turn-off every period (times, states, events and records)."""
    import warnings

    def buck():
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", 24.0)
        b.add_ideal_switch("S", "vin", "sw", 0.0, 0.0)
        b.add_diode("D1", "gnd", "sw", None, 0.0, 0.0, 0.0, form="branch", R_on=0.0)
        b.add_inductor("L", "sw", "vout", 100e-6)
        b.add_capacitor("C", "vout", "gnd", 47e-6)
        b.add_resistor("R", "vout", "gnd", 50.0)
        return b

    for make, t_end, sw in ((_rc, 1e-3, False), (buck, 2e-2, True)):
        runs = []
        for name in ("dsed", "exact"):
            b = make()
            fn = p.make_pwm_switch_fn(1e5, 0.3, b.switch_index_of("S"), b.graph.num_switches) if sw else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                runs.append(p.simulate(b, t_end=t_end, engine=name, switch_fn=fn))
        d, e = runs
        assert d.engine_used == e.engine_used == "dsed"
        assert np.array_equal(np.asarray(d.times), np.asarray(e.times))
        assert np.array_equal(np.asarray(d.states), np.asarray(e.states))
        assert np.array_equal(np.asarray(d.event_times), np.asarray(e.event_times))
        if sw:   # 2000 periods: two gate edges each, plus the located diode turn-offs once in DCM
            assert len(d.event_times) > 2 * 2000
        assert [(x.t, x.kind, x.dW) for x in d.reinit_records] == [(x.t, x.kind, x.dW) for x in e.reinit_records]
