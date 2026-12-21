"""Release group C2: the mode of an edge under the restart rule, and the jumps the rule
still misses (openspec/changes/update-number-changing-release/fixes/group-c2.md)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p


def _igbt_gate(t_off, fall, **kw):
    """F-5-1's IGBT (100 A in 1 mH) with its free-wheeling diode, which cannot carry this
    current's direction: the gate falls 15 -> 0 V at t_off in `fall` (0: a source jump)."""
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("Vg", "g", "gnd", 15.0, 0.0, t_start=t_off, pulse_width=1.0,
                               period=10.0, rise_time=fall, fall_time=0.0)
    b.add_inductor("L", "sw", "gnd", 1e-3, i0=-100.0)
    b.add_igbt_level1("QL", "sw", "gnd", "g", 1.5, 0.05, 5.0, with_fwd=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=12e-9, dt=1e-9, engine="pwl", discontinuity_restart=True,
                          **kw)


def _assert_cut_recorded(r, t_rec, tol=1e-15):
    """Truth: no path for i_L < 0, so i_L -> 0 by an impulse of 1/2 L i^2 = 5 J."""
    t, i = np.asarray(r.times), np.asarray(r.i("L"))
    recs = list(r.reinit_records)
    assert len(recs) == 1 and list(recs[0].states) == ["L"], recs
    assert recs[0].t == pytest.approx(t_rec, abs=tol)
    assert recs[0].dW == pytest.approx(5.0, rel=1e-5)
    assert np.max(np.abs(i[t > t_rec + 1e-9])) < 1e-2, i


@pytest.mark.parametrize("t_off", [5.6e-9, 5.95e-9])
def test_a_gate_jump_inside_a_restart_step_is_landed_by_the_release_profile(monkeypatch, t_off):
    """A source jump in (t_from + gamma h, t] of a restart step: the release resolves the
    split ON with the rule (`_plan.DEFAULT_SUBSTEP_STATE_CORRECTION`), so the jump is a
    landing (a split event at t_off) and the restart starts AT it: recorded at t_off."""
    monkeypatch.setattr(p._plan, "DEFAULT_SUBSTEP_STATE_CORRECTION", True)
    _assert_cut_recorded(_igbt_gate(t_off, 0.0), t_off)


@pytest.mark.xfail(strict=True, reason=(
    "release group C2, task 3 (explicit split off): without the split a source jump in "
    "(t_from + gamma h, t] of a restart step is not a landing; the step is solved from t_from, "
    "the probe's moved reading stops at the jump's left limit and the frozen one never "
    "reaches it: no record, i_L -> +0.478 A held by the FWD (truth 0, 5 J). The release "
    "turns the split on with the rule (test above); this configuration opts out of landings. "
    "docs/known-limitations.md, 'Non-default configurations: open marks', row 'Restart rule on, split off (release group C2, task 3)'"))
@pytest.mark.parametrize("t_off", [5.6e-9, 5.95e-9])
def test_a_gate_jump_inside_a_restart_step_without_the_split(t_off):
    _assert_cut_recorded(_igbt_gate(t_off, 0.0, enable_substep_state_correction=False), t_off)


@pytest.mark.xfail(strict=True, reason=(
    "release group C2, task 3, split OFF (an opt-out of the release profile): a CONTINUOUS "
    "1 ps gate fall in (t1, t] of a restart step (here window step 2 of the zero start) turns "
    "the IGBT level 1 off inside the step; without the split the gate ramp is not sub-stepped "
    "and a smooth Newton device's region change is no event: no record, i_L -> +0.478 A "
    "(truth 0), 4.97 J of the 5 J booked nowhere. With the split the cut is resolved in the "
    "devices (test below). "
    "docs/known-limitations.md, 'Non-default configurations: open marks', row 'Restart rule on, split off (release group C2, task 3)'"))
def test_a_continuous_gate_fall_inside_a_restart_step_without_the_split():
    # the release's behaviour (no record, the devices carry the cut): the current is cut
    r = _igbt_gate(1.5e-9, 1e-12, enable_substep_state_correction=False)
    assert abs(float(np.asarray(r.i("L"))[-1])) < 1e-9


@pytest.mark.parametrize("t_off,fall", [(1.5e-9, 1e-12), (1.5e-9, 1e-10), (5.6e-9, 1e-12)])
def test_a_continuous_gate_fall_inside_a_restart_step_is_cut_in_the_devices(t_off, fall):
    """The same fall with the split (the release): the gate ramp's pieces are sub-stepped
    (test_restart_newton_gate_ramp.py), the IGBT and its FWD's off-state conductance carry
    the cut, so there is no record and the 5 J is their conduction energy. Truth: trbdf2 at
    rtol 1e-8 (Q 0.06536 / 2.85714 J, FWD 4.93465 / 2.14286 J at 1 ps / 100 ps). Measured at
    the default cap (6 halvings): i_L 1e-15 A, 5 J - booked = -0.010 J (1 ps) / +0.044 J
    (100 ps); the IGBT's share -0.8 % / -2.1 % (that file's second-order residual of the
    pieces). Bounds: 2x those."""
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("Vg", "g", "gnd", 15.0, 0.0, t_start=t_off, pulse_width=1.0,
                               period=10.0, rise_time=fall, fall_time=0.0)
    b.add_inductor("L", "sw", "gnd", 1e-3, i0=-100.0)
    b.add_igbt_level1("QL", "sw", "gnd", "g", 1.5, 0.05, 5.0, with_fwd=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for d in ("QL", "QL_fwd"):
            b.set_device_losses(d, Tj=25.0)
        r = p.simulate(b, t_end=12e-9, dt=1e-9, engine="pwl", discontinuity_restart=True,
                       enable_substep_state_correction=True)
    e_q, e_d = (r.device_energy(d)["E_cond_electrical"] for d in ("QL", "QL_fwd"))
    q_truth = 0.06536 if fall == 1e-12 else 2.85714
    assert list(r.reinit_records) == []
    assert abs(float(np.asarray(r.i("L"))[-1])) < 1e-9
    assert abs(5.0 - e_q - e_d) < 0.09
    assert e_q == pytest.approx(q_truth, rel=0.045)
