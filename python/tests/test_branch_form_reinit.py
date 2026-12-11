"""add-branch-form-ideal-switch group 5 on `pwl`: dependent modes re-initialised
by the SDIRK x3 restart (design D4), recorded, and refused without the rule.

Oracle: `oracles/ideal_switch_reference.py` (the prototype, 40-digit probe
`probes/sdirk_restart_ideal.out`): the inductor cut-set at h = tau/20 records
49.3120 mJ from the run's own i_L(t-) = 9.93096483 A; the capacitor loop
lands both capacitors on 4.000000 V moving 6.0 uC and removing 24.0 uJ.
"""
import math
import warnings

import numpy as np
import pytest

import pulsim as p
from tests.oracles import ideal_switch_reference as ref

from tests._esdirk43_param import generate, trbdf2_integrator  # noqa: E402,F401

# the variable-step event tests also run on integrator='esdirk43'
# (add-high-order-stiff-integrator 4.3; see tests/_esdirk43_param.py)
pytestmark = pytest.mark.usefixtures("trbdf2_integrator")


def pytest_generate_tests(metafunc):
    generate(metafunc)

RULE = dict(discontinuity_restart=True)
TAU = 1e-3


def _cutset_builder():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_ideal_switch("S", "vin", "a", 0.0, 0.0)
    b.add_resistor("R", "a", "b", 1.0)
    b.add_inductor("L", "b", "gnd", 1e-3)
    return b


def _cutset(open_at=100, steps=106, **kw):
    b = _cutset_builder()
    h = TAU / 20
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(1)
        m.set(k, t < open_at * h - 1e-3 * h)
        return m
    with warnings.catch_warnings():
        if kw.get("on_impulse") != "warn":
            warnings.simplefilter("ignore")
        return p.simulate(b, t_end=steps * h + 1e-3 * h, dt=h, engine="pwl",
                          switch_fn=fn, **kw), h


def test_cutset_without_the_rule_is_refused_by_name():
    with pytest.raises(p.UnsupportedError) as ei:
        _cutset(discontinuity_restart=False)   # legacy subject: the restart-less fixed step
    e = ei.value
    assert (e.engine, e.feature, e.device, e.kind) == ("pwl", "dependent_states", "S", "Switch")
    assert "discontinuity_restart=True" in str(e)


def test_cutset_is_reinitialised_and_recorded():
    # rule alone (split named off): the gate edge at 99.999 h is taken at the nearer grid
    # point, 100 h; record there, pulse sample 101. With the split (the release default)
    # the record is at the located edge: test_cutset_is_recorded_at_the_located_edge
    r, h = _cutset(**RULE, enable_substep_state_correction=False)
    t = np.asarray(r.times)
    iL, va = np.asarray(r.i("L")), np.asarray(r.v("a"))
    k0 = int(np.argmin(abs(t - 100 * h)))          # the sample at the opening
    o = ref.cutset("sdirk3", N=20, steps=106, open_at=100)
    # The engine starts with its own restart (the prototype with the
    # trapezoid: 9.93096483 A); it lands nearer the exact 9.93262053 A. The
    # record is checked against the run's own i_L(t-).
    assert iL[k0] == pytest.approx(10 * (1 - math.exp(-5)), rel=1e-5)
    assert abs(iL[k0] - 9.93262053) < abs(o["iL_minus"] - 9.93262053)
    assert np.all(iL[k0 + 1:] == 0.0)                              # exactly, from step 1
    assert np.max(np.abs(va[k0 + 2:])) <= 1e-9                     # no +-397 V
    assert len(r.reinit_records) == 1
    rec = r.reinit_records[0]
    assert rec.kind == "cut_set" and list(rec.devices) == ["S"] and list(rec.states) == ["L"]
    assert rec.t == pytest.approx(100 * h, rel=1e-12)
    assert abs(rec.lambda_) == pytest.approx(1e-3 * iL[k0], rel=1e-12)
    assert rec.dW == pytest.approx(0.5 * 1e-3 * iL[k0] ** 2, rel=1e-9)
    assert rec.dW == pytest.approx(49.3291e-3, rel=1e-5)   # prototype's run: 49.3120 mJ
    assert rec.projection_gap == 0.0
    assert rec.sample == k0 + 1                                    # the pulse sample
    # the pulse sample is REGULAR (restart line, item C): the impulse is the
    # record's; after the cut i_L = 0 and v_a = 0 (KCL at a: no current, R to
    # ground). It carried the SDIRK projection's residue, about
    # -L*i/(h*(1-gamma)) = 959 V (the prototype's first-step sample).
    assert abs(va[k0 + 1]) <= 1e-9


def test_cutset_is_recorded_at_the_located_edge():
    """The release default (rule + split): the oracle-less edge at 99.999 h is bisected
    (1000 split_snap from the boundary: not snapped) and the record is taken there
    (F-Z-1, e09405a1): t = 99.999 h, i_L(t_e-) = |lambda|/L against the closed form
    10(1 - e^-t/tau) to the run's trapezoid error (rel 2e-5, ~7e-6 at h = tau/20), the
    first sample after the cut (100 h, sample 100) and every later one at i_L = 0. Before
    F-Z-1 the record read t = 99 h and i_L(99 h)."""
    r, h = _cutset(**RULE)
    t, iL, va = np.asarray(r.times), np.asarray(r.i("L")), np.asarray(r.v("a"))
    assert r.counters["n_gate_events_bisected"] == 1
    (rec,) = r.reinit_records
    assert rec.kind == "cut_set" and list(rec.devices) == ["S"] and list(rec.states) == ["L"]
    assert rec.t == pytest.approx(99.999 * h, abs=1e-6 * h)
    i_minus = abs(rec.lambda_) / 1e-3
    assert i_minus == pytest.approx(10 * (1 - math.exp(-rec.t / TAU)), rel=2e-5)
    assert rec.dW == pytest.approx(0.5 * 1e-3 * i_minus ** 2, rel=1e-9)
    assert rec.dW == pytest.approx(49.3291e-3, rel=1e-5)   # measured 49.32913 mJ
    k0 = int(np.argmin(abs(t - 100 * h)))
    assert rec.sample == k0 == 100
    assert np.all(iL[k0:] == 0.0) and iL[k0 - 1] > 9.9
    assert np.max(np.abs(va[k0:])) <= 1e-9


def test_on_impulse_error_names_the_switch_and_the_inductor():
    with pytest.raises(p.UnsupportedError) as ei:
        _cutset(on_impulse="error", **RULE)
    assert (ei.value.feature, ei.value.device) == ("impulse", "S")
    assert "'S' makes L dependent" in str(ei.value)


def test_on_impulse_warn():
    b = _cutset_builder()
    with pytest.warns(UserWarning, match="impulsive re-initialisation"):
        r, _ = _cutset(on_impulse="warn", **RULE)
    assert len(r.reinit_records) == 1
    with pytest.raises(ValueError, match="on_impulse"):
        p.simulate(b, t_end=2e-4, dt=TAU / 20, engine="pwl", on_impulse="ignore",
                   switch_fn=lambda t: p.SwitchStateMask(1), **RULE)


def _caploop(h=1e-7, steps=5):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, 10.0)
    b.add_capacitor("C2", "y", "gnd", 3e-6, 2.0)
    b.add_ideal_switch("S", "x", "y", 0.0, 1e-9)
    m = p.SwitchStateMask(1)
    m.set(0, True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # no preflight leak to ground (it would drain the pair at 3e-9 A)
        return p.simulate(b, t_end=steps * h + 1e-3 * h, dt=h, engine="pwl",
                          switch_fn=lambda t: m, auto_regularize=False, **RULE)


def test_capacitor_loop_is_reinitialised_and_recorded():
    r = _caploop()
    v1, v2 = np.asarray(r.v("x")), np.asarray(r.v("y"))
    assert v1[0] == 10.0 and v2[0] == 2.0
    assert np.max(np.abs(v1[1:] - 4.0)) <= 1e-12
    assert np.max(np.abs(v2[1:] - 4.0)) <= 1e-12
    iS = np.asarray(r.i("S"))
    assert np.max(np.abs(iS[2:])) < 1e-9
    o = ref.capacitor_loop("sdirk3", h=1e-7, steps=5)
    np.testing.assert_allclose(v1[1:], o[:, 0], rtol=0, atol=1e-12)
    (rec,) = r.reinit_records
    assert rec.kind == "capacitor_loop" and list(rec.devices) == ["S"]
    assert sorted(rec.states) == ["C1", "C2"]
    assert abs(rec.lambda_) == pytest.approx(6.0e-6, rel=1e-9)
    assert rec.dW == pytest.approx(24.0e-6, rel=1e-9)
    assert rec.t == 0.0 and rec.sample == 1


def test_a_consistent_dcm_turn_off_records_nothing():
    """An ideal diode turning off at i = 0 in a DCM buck: the cut-set it makes
    (switch and diode open around the inductor) is consistent."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_ideal_switch("S", "vin", "sw", 0.0, 0.0)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=0.0)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6, ref.VC_REF)   # on the DCM orbit
    b.add_resistor("RL", "vout", "gnd", 50.0)
    T = 1e-5
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(k, (t / T) % 1.0 < 0.3 - 1e-9)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=20 * T, dt=T / 100, engine="pwl", switch_fn=fn,
                       **RULE)
    iL = np.asarray(r.i("L"))
    assert np.min(iL) >= -1e-12                     # the diode blocks
    sw = np.asarray(r.switch_states)
    idle = ~sw.any(axis=1)                           # switch and diode off
    assert idle.sum() > 300                          # DCM: idle intervals exist
    assert np.all(iL[idle] == 0.0)
    assert len(r.reinit_records) == 0


def test_trbdf2_runs_a_cutset_open_from_the_start():
    """Task 5.5: the cut-set entered at t = 0 with i_L = 0 is consistent (no record); the
    impulsive cases are in test_branch_form_trbdf2.py."""
    b = _cutset_builder()
    r = p.simulate(b, t_end=1e-3, engine="trbdf2",
                   switch_fn=lambda t: p.SwitchStateMask(1))
    assert len(r.reinit_records) == 0
    assert np.all(np.asarray(r.i("L")) == 0.0)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2", "dsed", "exact", "auto"])
def test_on_impulse_value_checked_on_every_engine(engine):
    with pytest.raises(ValueError, match="on_impulse"):
        p.simulate(_cutset_builder(), t_end=1e-4, engine=engine, on_impulse="bogus")


# F-Z-1: with the event split the cut-set record is taken AT the located
# edge: its time, and i_L(t_e-) from the run (closed form 10(1 - e^{-t/tau}),
# the run's own trapezoid error ~7e-6 rel at h = tau/20), not t_prev and
# i_L(t_prev). An edge within split_snap (1e-6 h) of a boundary is taken
# at the nearer one. Without the split the edge goes to the nearer grid point.
@pytest.mark.parametrize("off", [1e-7, 0.001, 0.25, 0.5, 0.75, 0.999, 1 - 1e-7])
def test_split_cutset_record_at_the_located_edge(off):
    b = _cutset_builder()
    h = TAU / 20
    k = b.switch_index_of("S")
    te = (99 + off) * h

    def fn(t):
        m = p.SwitchStateMask(1)
        m.set(k, t < te)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=106 * h + 1e-3 * h, dt=h, engine="pwl", switch_fn=fn,
                       discontinuity_restart=True, enable_substep_state_correction=True)
    t, iL = np.asarray(r.times), np.asarray(r.i("L"))
    snapped = off < 1e-6 or off > 1 - 1e-6
    t_cut = round(99 + off) * h if snapped else te
    assert len(r.reinit_records) == 1
    rec = r.reinit_records[0]
    assert rec.kind == "cut_set" and list(rec.states) == ["L"]
    assert abs(rec.t - t_cut) <= 1e-6 * h
    i_minus = abs(rec.lambda_) / 1e-3
    assert i_minus == pytest.approx(10 * (1 - math.exp(-t_cut / TAU)), rel=2e-5)
    assert rec.dW == pytest.approx(0.5 * 1e-3 * i_minus ** 2, rel=1e-9)
    k_post = int(np.searchsorted(t, t_cut + 1e-9 * h))   # the first sample after the cut
    assert rec.sample == k_post
    assert np.all(iL[k_post:] == 0.0) and iL[k_post - 1] > 9.9
