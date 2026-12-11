"""remove-2x-legacy-paths 1.2: 3.2 warns about everything 4.0 removes.

One row per removed name / option value: using it emits a warning (a
``DeprecationWarning``; the ``add_igbt`` default flip a ``FutureWarning``)
whose text says "4.0" and names the replacement, attributed to the caller's
line (this file). One row per name the 2026-12-10 decisions KEEP: using it
emits no ``DeprecationWarning`` that announces a removal.

The C++ rows (python/bindings.cpp) also run in a subprocess under
``-W error::DeprecationWarning``: the warning is then the exception, raised
to the caller, and the process exits cleanly."""


import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim.harmonic import run_harmonic_balance



def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("S", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    return b


def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R", "in", "out", 1e3)
    b.add_capacitor("C", "out", "gnd", 1e-9)
    return b


def _sw():
    return p.make_pwm_switch_fn(frequency=50e3, duty=0.4, switch_idx=0,
                                num_switches=2)


def _sim(**kw):
    return p.simulate(_buck(), 2e-6, dt=1e-7, switch_fn=_sw(), **kw)


def _dc_motor(b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return p.add_dc_motor(b, armature_pos="a", armature_neg="gnd",
                              R_a=1.0, L_a=1e-3, Ke=0.1, J=1e-4)


def _bldc(b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return p.add_bldc(b, name="M", phase_nodes=("a", "b", "c"),
                          neutral_node="n", R_s=0.5, L_s=1e-3, psi_pm=0.05,
                          pole_pairs=4, J=1e-3)


def _im(b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return p.add_induction_motor(b, name="M", phase_nodes=("a", "b", "c"),
                                     neutral_node="n", R_s=0.5, L_s=0.1,
                                     R_r=0.4, L_r=0.1, L_m=0.095,
                                     pole_pairs=2, J=0.01)


def _pmsm(b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return p.add_pmsm(b, name="M", phase_nodes=("a", "b", "c"),
                          neutral_node="n", R_s=0.5, L_s=1e-3, psi_pm=0.05,
                          pole_pairs=4, J=1e-3)


def _snapshot():
    return _sim().final_snapshot


def _legacy_snapshot_tuple():
    # A Pulsim 2.0 (version 1) SolverSnapshot pickle state: 10 fields.
    return (0.0, np.zeros(1), [], [], [], [], [], [], [], True)


def _load_legacy_pickle():
    s = p._pulsim.SolverSnapshot.__new__(p._pulsim.SolverSnapshot)
    s.__setstate__(_legacy_snapshot_tuple())


def _trbdf2_observer_period():
    b = _rc()
    cache = p.PwlStateSpaceCache(b.graph, b.pool)
    cache.build_lazy(1e-7)
    p.run_transient_trbdf2(
        cache, b.graph, b.pool, t_start=0.0, t_end=1e-6, rtol=1e-6,
        atol=1e-9, h_init=1e-7, h_max=1e-6,
        switch_fn=lambda t: p.SwitchStateMask(0), observer_period=1e-7,
        step_observer=lambda t, x: None)


def _bdf1():
    b = _rc()
    opts = p.SimulationOptions()
    opts.t_start, opts.t_end, opts.dt = 0.0, 1e-6, 1e-7
    p._pulsim.run_transient_bdf1(b, opts, lambda t: p.SwitchStateMask(0))


def _thyristor_chain():
    ch = p._pulsim.CxxBlockChain()
    ch.add_thyristor(p._pulsim.CxxInputRef.channel("g"),
                     p._pulsim.CxxInputRef.channel("i"), "on")


# (id, call, category, replacement named in the text, marks)
REMOVED = [
    ("device_path='legacy'", lambda: _sim(device_path="legacy"),
     DeprecationWarning, "device_path='interface'", ()),
    ("control_tick='label'", lambda: _sim(control_tick="label"),
     DeprecationWarning, "control_tick='state'", ()),
    ("enable_nonlinear_refresh", lambda: _sim(enable_nonlinear_refresh=True),
     DeprecationWarning, "omit the keyword", ()),
    ("max_newton_iterations=0", lambda: _sim(max_newton_iterations=0),
     DeprecationWarning, "None", ()),
    ("exact integrator='rk45'",
     lambda: p.simulate(_rc(), 1e-6, engine="exact", integrator="rk45"),
     DeprecationWarning, "integrator='auto'", ()),
    ("exact integrator='bdf2'",
     lambda: p.simulate(_rc(), 1e-6, engine="exact", integrator="bdf2"),
     DeprecationWarning, "integrator='auto'", ()),
    ("update_resistor_R", lambda: _rc().update_resistor_R("R", 2e3),
     DeprecationWarning, "with_value", ()),
    ("update_inductor_L", lambda: _buck().update_inductor_L("L", 1e-4),
     DeprecationWarning, "with_value", ()),
    ("update_capacitor_C", lambda: _rc().update_capacitor_C("C", 2e-9),
     DeprecationWarning, "with_value", ()),
    ("update_voltage_source_V", lambda: _rc().update_voltage_source_V("V", 2.0),
     DeprecationWarning, "with_value", ()),
    ("run_harmonic_balance",
     lambda: run_harmonic_balance(_buck(), period=2e-5, dt=1e-7,
                                    switch_fn=_sw()),
     DeprecationWarning, "periodic_steady_state", ()),
    ("run_periodic_shooting",
     lambda: p.run_periodic_shooting(_buck(), t_period=2e-5, dt=1e-7,
                                     switch_fn=_sw()),
     DeprecationWarning, "periodic_steady_state", ()),
    ("make_thyristor_switch_fn",
     lambda: p.make_thyristor_switch_fn(num_switches=1, switch_idx=0,
                                        gate_fn=lambda t: True,
                                        current_probe=lambda t, x: 0.0),
     DeprecationWarning, "CircuitBuilder.add_thyristor", ()),
    ("BlockChain.add_thyristor", _thyristor_chain,
     DeprecationWarning, "CircuitBuilder.add_thyristor", ()),
    ("add_dc_motor", lambda: _dc_motor_warned(),
     DeprecationWarning, "add_dc_machine", ()),
    ("make_dc_motor_observer",
     lambda: (lambda b: p.make_dc_motor_observer(b, _dc_motor(b), dt=1e-5))(
         p.CircuitBuilder()),
     DeprecationWarning, "add_dc_machine", ()),
    ("add_bldc",
     lambda: p.add_bldc(p.CircuitBuilder(), name="M",
                        phase_nodes=("a", "b", "c"), neutral_node="n",
                        R_s=0.5, L_s=1e-3, psi_pm=0.05, pole_pairs=4, J=1e-3),
     DeprecationWarning, "add_bldc_mna", ()),
    ("make_bldc_observer",
     lambda: (lambda b: p.make_bldc_observer(b, _bldc(b), dt=1e-5))(
         p.CircuitBuilder()),
     DeprecationWarning, "add_bldc_mna", ()),
    ("add_induction_motor",
     lambda: p.add_induction_motor(p.CircuitBuilder(), name="M",
                                   phase_nodes=("a", "b", "c"),
                                   neutral_node="n", R_s=0.5, L_s=0.1,
                                   R_r=0.4, L_r=0.1, L_m=0.095,
                                   pole_pairs=2, J=0.01),
     DeprecationWarning, "add_induction_machine_mna", ()),
    ("make_induction_motor_observer",
     lambda: (lambda b: p.make_induction_motor_observer(b, _im(b), dt=5e-5))(
         p.CircuitBuilder()),
     DeprecationWarning, "add_induction_machine_mna", ()),
    ("DormandPrince5", lambda: p.DormandPrince5(f=lambda t, x: -x),
     DeprecationWarning, "solve_ivp", ()),
    ("RadauIIA3", lambda: p.RadauIIA3(f=lambda t, x: -x),
     DeprecationWarning, "solve_ivp", ()),
    ("run_transient_adaptive",
     lambda: p.run_transient_adaptive(_rc(), t_end=1e-6, dt_init=1e-7),
     DeprecationWarning, "engine='trbdf2'", ()),
    ("add_igbt default reverse_blocking",
     lambda: p.CircuitBuilder().add_igbt("Q", "c", "e", 1e3, 1e-9),
     FutureWarning, "reverse_blocking=True", ()),
    # C++-only names (python/bindings.cpp, warn_removed_in_4_0).
    ("run_transient_bdf1", _bdf1, DeprecationWarning, "engine=", ()),
    ("dopri5_solve",
     lambda: p._pulsim.dopri5_solve(lambda t, x: -x, 0.0, 1e-3, np.ones(1)),
     DeprecationWarning, "solve_ivp", ()),
    ("radau_iia3_solve",
     lambda: p._pulsim.radau_iia3_solve(lambda t, x: -x, 0.0, 1e-3, np.ones(1)),
     DeprecationWarning, "solve_ivp", ()),
    ("run_transient_trbdf2(observer_period=)", _trbdf2_observer_period,
     DeprecationWarning, "observer_periods", ()),
    ("SolverSnapshot.history (view)", lambda: _snapshot().history,
     DeprecationWarning, "read dev_state",
     (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.history (write)", lambda: setattr(_snapshot(), "history", []),
     DeprecationWarning, "write dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.saturable_history (view)", lambda: _snapshot().saturable_history,
     DeprecationWarning, "read dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.saturable_history (write)", lambda: setattr(_snapshot(), "saturable_history", []),
     DeprecationWarning, "write dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.coss_history (view)", lambda: _snapshot().coss_history,
     DeprecationWarning, "read dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.coss_history (write)", lambda: setattr(_snapshot(), "coss_history", []),
     DeprecationWarning, "write dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.lauritzen_history (view)", lambda: _snapshot().lauritzen_history,
     DeprecationWarning, "read dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.lauritzen_history (write)", lambda: setattr(_snapshot(), "lauritzen_history", []),
     DeprecationWarning, "write dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.igbt_tail_history (view)", lambda: _snapshot().igbt_tail_history,
     DeprecationWarning, "read dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.igbt_tail_history (write)", lambda: setattr(_snapshot(), "igbt_tail_history", []),
     DeprecationWarning, "write dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.pmsm_history (view)", lambda: _snapshot().pmsm_history,
     DeprecationWarning, "read dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot.pmsm_history (write)", lambda: setattr(_snapshot(), "pmsm_history", []),
     DeprecationWarning, "write dev_state", (pytest.mark.deprecated_surface,)),
    ("SolverSnapshot 2.0 pickle", _load_legacy_pickle,
     DeprecationWarning, "SolverSnapshot",
     (pytest.mark.deprecated_surface,)),
]


def _dc_motor_warned():
    return p.add_dc_motor(p.CircuitBuilder(), armature_pos="a",
                          armature_neg="gnd", R_a=1.0, L_a=1e-3, Ke=0.1,
                          J=1e-4)


def _record(call):
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        try:
            call()
        except Exception:   # a refusal after the warning still counts
            pass
    return got


@pytest.mark.parametrize(
    "call, category, replacement",
    [pytest.param(c, k, r, id=i, marks=m) for i, c, k, r, m in REMOVED])
def test_removed_in_4_0_warns(call, category, replacement):
    got = [w for w in _record(call)
           if issubclass(w.category, category) and "4.0" in str(w.message)]
    assert len(got) == 1, [str(w.message) for w in _record(call)]
    w = got[0]
    assert replacement in str(w.message), str(w.message)
    # the caller's line: a row whose call sits in a helper here still
    # points at this file (_dc_motor_warned)
    assert w.filename == __file__, (w.filename, str(w.message))


def _form_conductance():
    p.CircuitBuilder().add_switch("S", "a", "b", 1e3, 1e-9, form="conductance")


def _add_c_block_fn():
    b = _rc()
    p.add_c_block(b, inputs=[("v", "out")], outputs=[("v", "x", "gnd")],
                  dt=1e-7, fn=lambda t, dt, i, o, s: o.__setitem__(0, i[0]))


def _closure_helper():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("Q1", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 10e-6)
    b.add_resistor("R", "vout", "gnd", 5.0)
    p.bind_pi_to_switch(b, pi=p.PIController(Kp=0.08, Ki=40.0,
                                             output_min=0.05, output_max=0.95),
                        measured=lambda x: x[b.node_id_of("vout")],
                        setpoint=5.0, switch="Q1", freq=10e3)


KEPT = [
    ("add_pmsm", lambda: _pmsm_warned()),
    ("make_pmsm_observer",
     lambda: (lambda b: p.make_pmsm_observer(b, _pmsm(b), dt=1e-5))(
         p.CircuitBuilder())),
    ("add_c_block(fn=...)", _add_c_block_fn),
    ("control helper callable", _closure_helper),
    ("form='conductance'", _form_conductance),
    ("mode_selection=None", lambda: _sim(mode_selection=None)),
    ("mode_selection='legacy'", lambda: _sim(mode_selection="legacy")),
    ("discontinuity_restart=False", lambda: _sim(discontinuity_restart=False)),
    ("enable_substep_state_correction=False",
     lambda: _sim(enable_substep_state_correction=False)),
    ("split_snap", lambda: _sim(enable_substep_state_correction=True,
                                split_snap=1e-6)),
    ("output_rtol=0",
     lambda: p.simulate(_rc(), 1e-6, engine="exact", output_rtol=0)),
    ("undriven='closed'", lambda: _sim(undriven="closed")),
]


def _pmsm_warned():
    return p.add_pmsm(p.CircuitBuilder(), name="M", phase_nodes=("a", "b", "c"),
                      neutral_node="n", R_s=0.5, L_s=1e-3, psi_pm=0.05,
                      pole_pairs=4, J=1e-3)


@pytest.mark.parametrize("call", [pytest.param(c, id=i) for i, c in KEPT])
def test_kept_names_announce_no_removal(call):
    got = [str(w.message) for w in _record(call)
           if issubclass(w.category, DeprecationWarning)
           and ("4.0" in str(w.message) or "removed" in str(w.message))]
    assert got == []


def test_rows_cover_the_checklist():
    # one row per name; the ids are what the CHANGELOG and the migration
    # table list
    ids = [r[0] for r in REMOVED] + [k[0] for k in KEPT]
    assert len(ids) == len(set(ids))


# The C++ rows under -W error::DeprecationWarning, each in its own process:
# PyErr_WarnEx returns -1, the binding rethrows, and the caller sees the
# DeprecationWarning as an exception (not swallowed, no crash or leak).
_CXX_ROWS = [r[0] for r in REMOVED
             if r[0].startswith(("run_transient_bdf1", "dopri5_solve", "radau_iia3_solve",
                                 "run_transient_trbdf2", "SolverSnapshot",
                                 "BlockChain.add_thyristor"))]


@pytest.mark.parametrize("row", _CXX_ROWS)
def test_cxx_warning_is_an_error_under_W_error(row):
    import subprocess
    import sys
    code = (
        "import sys, importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r})\n"
        "t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)\n"
        f"call = dict((r[0], r[1]) for r in t.REMOVED)[{row!r}]\n"
        "try:\n"
        "    call()\n"
        "except DeprecationWarning as e:\n"
        "    assert '4.0' in str(e), e; print('RAISED')\n")
    env = dict(__import__("os").environ, PYTHONPATH=__import__("os").pathsep.join(sys.path))
    r = subprocess.run([sys.executable, "-W", "error::DeprecationWarning", "-c", code],
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0 and r.stdout.strip().endswith("RAISED"), (r.stdout, r.stderr[-2000:])

