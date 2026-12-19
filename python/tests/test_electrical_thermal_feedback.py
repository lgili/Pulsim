"""Task 4.2 — online electrothermal electrical feedback (V_on -> V_f, g_on).

Verifies that when ``electrical_feedback=True`` on ``set_device_losses``:
- two paralleled devices with unequal R_th share current equally with feedback
  off and unequally with feedback on (positive TC: hotter device takes less
  current; negative TC: hotter device takes more current);
- tests pass under both Pulsim 3.0.0 defaults (``discontinuity_restart=True``,
  ``device_path='interface'``) and legacy mode (``discontinuity_restart=False``,
  ``device_path='legacy'``);
- ``electrical_refreshes`` is reported on ``DeviceLossRecord`` and in
  ``res.device_energy()``;
- ``dT_refresh`` governs when parametric refactoring triggers;
- the caller's ``CircuitBuilder`` is never mutated across repeated runs;
- snapshot / resume (both memory and pickle) preserves the feedback state;
- ``diode_states(res)`` and probes work with time-varying ``V_f`` / ``g_on`` arrays;
- non-feedback runs remain bit-identical;
- invalid configurations and engines without online feedback (``trbdf2``,
  ``dsed``, ``bdf1``) are refused cleanly by name.
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

import pulsim as p

T_AMB = 25.0


def _const_mask(bits: list[bool]):
    m = p.SwitchStateMask(len(bits))
    for k, val in enumerate(bits):
        m.set(k, val)
    return p.make_constant_switch_fn(m)


def _parallel_switches(*, feedback: bool, tc: float = 0.01,
                       dT_refresh: float = 5.0,
                       conduction: str = "electrical",
                       with_sense_resistors: bool = False):
    """Two identical paralleled switches (10 S at 25 C) sharing 20 A with
    unequal thermal resistances: S1 on 1 K/W, S2 on 5 K/W."""
    b = p.CircuitBuilder()
    b.add_current_source("I", "a", "gnd", 20.0)
    if with_sense_resistors:
        b.add_resistor("Rs1", "a", "n1", 1e-3)
        b.add_switch("S1", "n1", "gnd", 10.0, 1e-9)
        b.add_resistor("Rs2", "a", "n2", 1e-3)
        b.add_switch("S2", "n2", "gnd", 10.0, 1e-9)
    else:
        b.add_switch("S1", "a", "gnd", 10.0, 1e-9)
        b.add_switch("S2", "a", "gnd", 10.0, 1e-9)
    b.add_voltage_source("Vamb", "amb", "gnd", T_AMB)
    b.add_resistor("Rth1", "tj1", "amb", 1.0)
    b.add_capacitor("Cth1", "tj1", "amb", 5e-3)
    b.add_resistor("Rth2", "tj2", "amb", 5.0)
    b.add_capacitor("Cth2", "tj2", "amb", 1e-3)

    # V_on(i, Tj) = 0.1 * (1 + tc * (Tj - 25)) * i
    r25 = 0.1
    r125 = 0.1 * (1.0 + tc * 100.0)
    v_on = p.ConductionTable(
        [0.0, 10.0, 20.0], [25.0, 125.0],
        [0.0, 0.0, 10.0 * r25, 10.0 * r125, 20.0 * r25, 20.0 * r125],
    )
    for dev, junc in (("S1", "tj1"), ("S2", "tj2")):
        b.set_device_losses(
            dev,
            junction=junc,
            V_on=v_on,
            conduction=conduction,
            electrical_feedback=feedback,
            dT_refresh=dT_refresh,
        )
    all_on = _const_mask([True, True])
    return b, all_on


def _parallel_diodes(*, feedback: bool, dT_refresh: float = 2.0):
    """Two identical paralleled PWL diodes with negative TC sharing 20 A
    through unequal thermal paths (1 K/W vs 5 K/W)."""
    b = p.CircuitBuilder()
    b.add_current_source("I", "a", "gnd", 20.0)
    b.add_resistor("Rs1", "a", "n1", 1e-3)
    b.add_diode("D1", "n1", "gnd", 20.0, 1e-9, 0.8, 0.8)
    b.add_resistor("Rs2", "a", "n2", 1e-3)
    b.add_diode("D2", "n2", "gnd", 20.0, 1e-9, 0.8, 0.8)
    b.add_voltage_source("Vamb", "amb", "gnd", T_AMB)
    b.add_resistor("Rth1", "tj1", "amb", 1.0)
    b.add_capacitor("Cth1", "tj1", "amb", 5e-3)
    b.add_resistor("Rth2", "tj2", "amb", 5.0)
    b.add_capacitor("Cth2", "tj2", "amb", 1e-3)

    # Negative TC: V_f drops 0.8 V -> 0.6 V, R_on drops 0.05 -> 0.03 Ohm at 125 C
    # PLECS-style V(0)=0, V(10)=V_f + 10*R, V(20)=V_f + 20*R
    v_on = p.ConductionTable(
        [0.0, 10.0, 20.0], [25.0, 125.0],
        [0.0, 0.0, 0.8 + 0.5, 0.6 + 0.3, 0.8 + 1.0, 0.6 + 0.6],
    )
    for dev, junc in (("D1", "tj1"), ("D2", "tj2")):
        b.set_device_losses(
            dev,
            junction=junc,
            V_on=v_on,
            conduction="electrical",
            electrical_feedback=feedback,
            dT_refresh=dT_refresh,
        )
    return b


_MODE_PARAMS = [
    pytest.param({}, id="v3-defaults"),
    pytest.param(
        {
            "discontinuity_restart": False,
            "enable_substep_state_correction": False,
            "device_path": "legacy",
        },
        id="legacy-no-restart",
    ),
]


@pytest.mark.parametrize("sim_kw", _MODE_PARAMS)
@pytest.mark.parametrize("with_sense", [False, True])
def test_paralleled_switches_positive_tc_unequal_rth(sim_kw, with_sense):
    """Task 4.2: identical paralleled switches with unequal R_th share current
    equally when electrical_feedback=False, and unequally (hotter device takes
    LESS current for positive TC) when electrical_feedback=True."""
    b_off, fn = _parallel_switches(feedback=False, with_sense_resistors=with_sense)
    r_off = p.simulate(b_off, 0.03, dt=1e-4, switch_fn=fn, **sim_kw)
    i1_off = float(r_off.i("S1")[-1])
    i2_off = float(r_off.i("S2")[-1])
    assert i1_off == pytest.approx(i2_off, rel=1e-6)   # equal sharing; round-off differs by platform
    assert i1_off == pytest.approx(10.0, rel=1e-9)
    assert r_off.device_energy("S1")["electrical_refreshes"] == 0
    assert r_off.device_energy("S2")["electrical_refreshes"] == 0
    assert r_off._device_losses[0].electrical_refreshes == 0

    b_on, fn_on = _parallel_switches(feedback=True, with_sense_resistors=with_sense)
    r_on = p.simulate(b_on, 0.03, dt=1e-4, switch_fn=fn_on, **sim_kw)
    i1_on = float(r_on.i("S1")[-1])
    i2_on = float(r_on.i("S2")[-1])
    # KCL holds even for conductance-form switches reconstructed via res.i()
    assert i1_on + i2_on == pytest.approx(20.0, rel=1e-9)
    assert float(r_on["i(S1)"][-1]) == pytest.approx(i1_on, rel=1e-12)
    assert float(r_on["i(S2)"][-1]) == pytest.approx(i2_on, rel=1e-12)
    if with_sense:
        assert i1_on == pytest.approx(float(r_on.i("Rs1")[-1]), rel=1e-12)
        assert i2_on == pytest.approx(float(r_on.i("Rs2")[-1]), rel=1e-12)
        assert float(r_on["p(S1)"][-1]) == pytest.approx(
            float(r_on.v("n1")[-1]) * i1_on, rel=1e-12
        )
    # Device 2 has 5x higher R_th -> hotter -> higher R_on -> less current
    assert float(r_on.v("tj2")[-1]) > float(r_on.v("tj1")[-1]) + 10.0
    assert i1_on > i2_on + 1.0
    e1 = r_on.device_energy("S1")
    e2 = r_on.device_energy("S2")
    assert e1["electrical_refreshes"] > 0
    assert e2["electrical_refreshes"] > 0
    assert e2["electrical_refreshes"] >= e1["electrical_refreshes"]
    # Energy balance closes within 1e-12
    assert r_on.heat_injected + r_on.heat_pending == pytest.approx(
        e1["E_cond_electrical"] + e2["E_cond_electrical"], rel=1e-12
    )
    # Re-running the same CircuitBuilder is reproducible (builder not mutated)
    r_on2 = p.simulate(b_on, 0.03, dt=1e-4, switch_fn=fn_on, **sim_kw)
    assert np.array_equal(r_on2.v("tj1"), r_on.v("tj1"))
    assert np.array_equal(r_on2.v("tj2"), r_on.v("tj2"))
    assert r_on2.device_energy("S2") == e2


@pytest.mark.parametrize("sim_kw", _MODE_PARAMS)
def test_paralleled_diodes_negative_tc_and_diode_states(sim_kw):
    """Negative-TC paralleled diodes: feedback shifts V_f and g_on so the
    hotter diode carries MORE current (thermal current crowding), and
    diode_states(res) handles time-varying V_f / g_on arrays cleanly."""
    b_off = _parallel_diodes(feedback=False)
    r_off = p.simulate(b_off, 0.03, dt=1e-4, **sim_kw)
    i1_off = float(r_off.i("D1")[-1])
    i2_off = float(r_off.i("D2")[-1])
    assert i1_off == pytest.approx(i2_off, rel=1e-6)   # equal sharing; round-off differs by platform
    assert r_off.device_energy("D1")["electrical_refreshes"] == 0
    assert r_off.device_energy("D2")["electrical_refreshes"] == 0

    b_on = _parallel_diodes(feedback=True, dT_refresh=2.0)
    r_on = p.simulate(b_on, 0.03, dt=1e-4, **sim_kw)
    i1_on = float(r_on.i("D1")[-1])
    i2_on = float(r_on.i("D2")[-1])
    assert i1_on == pytest.approx(float(r_on.i("Rs1")[-1]), rel=1e-12)
    assert i2_on == pytest.approx(float(r_on.i("Rs2")[-1]), rel=1e-12)
    assert i1_on + i2_on == pytest.approx(20.0, rel=1e-9)
    # Hotter D2 has lower V_f and lower R_on -> crowds MORE current
    assert float(r_on.v("tj2")[-1]) > float(r_on.v("tj1")[-1]) + 20.0
    assert i2_on > i1_on + 1.0
    assert r_on.device_energy("D1")["electrical_refreshes"] > 0
    assert r_on.device_energy("D2")["electrical_refreshes"] > 0

    # diode_states(res) works seamlessly with time-varying V_f / g_on arrays
    from pulsim._diode_state import diode_state_traces

    traces = diode_state_traces(b_on, r_on)
    d1_bid = b_on.branch_id_of("D1")
    d2_bid = b_on.branch_id_of("D2")
    tr1, tr2 = traces[d1_bid], traces[d2_bid]
    assert isinstance(tr1.V_f, np.ndarray)
    assert isinstance(tr2.V_f, np.ndarray)
    assert tr1.n_rule_violations == 0
    assert tr2.n_rule_violations == 0
    assert tr1.max_violation_V == 0.0
    assert tr2.max_violation_V == 0.0
    assert float(tr1.current[-1]) == pytest.approx(i1_on, rel=1e-12)
    assert float(tr2.current[-1]) == pytest.approx(i2_on, rel=1e-12)
    assert float(tr1.current_start[-1]) == pytest.approx(i1_on, rel=1e-12)
    assert tr1.conducting[-1]
    assert tr2.conducting[-1]


def test_dt_refresh_threshold_governs_refresh_count():
    """A threshold larger than ΔTj performs zero refreshes; tighter thresholds
    trigger more refreshes."""
    b_big, fn = _parallel_switches(feedback=True, dT_refresh=500.0)
    r_big = p.simulate(b_big, 0.03, dt=1e-4, switch_fn=fn)
    assert r_big.device_energy("S1")["electrical_refreshes"] == 0
    assert r_big.device_energy("S2")["electrical_refreshes"] == 0
    assert abs(float(r_big.i("S1")[-1]) - float(r_big.i("S2")[-1])) < 1e-12

    b_coarse, fn_c = _parallel_switches(feedback=True, dT_refresh=15.0)
    b_fine, fn_f = _parallel_switches(feedback=True, dT_refresh=2.0)
    r_coarse = p.simulate(b_coarse, 0.03, dt=1e-4, switch_fn=fn_c)
    r_fine = p.simulate(b_fine, 0.03, dt=1e-4, switch_fn=fn_f)
    assert (r_fine.device_energy("S2")["electrical_refreshes"]
            > r_coarse.device_energy("S2")["electrical_refreshes"] > 0)


@pytest.mark.parametrize("via_pickle", [False, True])
@pytest.mark.parametrize("sim_kw", _MODE_PARAMS)
def test_electrical_feedback_resume_matches_uninterrupted(via_pickle, sim_kw):
    """Splitting and resuming a run with electrical_feedback=True (both in
    memory and via pickle) preserves refreshed parameters, T_ref, and counts."""
    b, fn = _parallel_switches(feedback=True, dT_refresh=5.0,
                               with_sense_resistors=True)
    full = p.simulate(b, 0.03, dt=1e-4, switch_fn=fn, **sim_kw)
    seg1 = p.simulate(b, 0.015, dt=1e-4, switch_fn=fn, **sim_kw)
    snap = (pickle.loads(pickle.dumps(seg1.final_snapshot))
            if via_pickle else seg1.final_snapshot)
    seg2 = p.simulate(b, 0.03, t_start=0.015, dt=1e-4, switch_fn=fn,
                      resume_from=snap, **sim_kw)
    assert float(seg2.v("tj1")[-1]) == pytest.approx(float(full.v("tj1")[-1]), rel=1e-11)
    assert float(seg2.v("tj2")[-1]) == pytest.approx(float(full.v("tj2")[-1]), rel=1e-11)
    assert float(seg2.i("Rs1")[-1]) == pytest.approx(float(full.i("Rs1")[-1]), rel=1e-11)
    assert float(seg2.i("Rs2")[-1]) == pytest.approx(float(full.i("Rs2")[-1]), rel=1e-11)
    assert float(seg2.i("S1")[-1]) == pytest.approx(float(full.i("S1")[-1]), rel=1e-11)
    assert float(seg2.i("S2")[-1]) == pytest.approx(float(full.i("S2")[-1]), rel=1e-11)
    assert seg2.device_energy("S1")["electrical_refreshes"] == full.device_energy("S1")["electrical_refreshes"]
    assert seg2.device_energy("S2")["electrical_refreshes"] == full.device_energy("S2")["electrical_refreshes"]


def test_non_feedback_bit_identity():
    """With electrical_feedback=False, waveforms and electrical energies are
    bit-identical to omitting V_on / electrical_feedback, and snapshots stay
    below version 3 (version 2 here: the restart rule's carried heat power,
    3.0.1)."""
    b1, fn1 = _parallel_switches(feedback=False, with_sense_resistors=True)
    b2, fn2 = _parallel_switches(feedback=False, with_sense_resistors=True)
    b_no_von = p.CircuitBuilder()
    b_no_von.add_current_source("I", "a", "gnd", 20.0)
    b_no_von.add_resistor("Rs1", "a", "n1", 1e-3)
    b_no_von.add_switch("S1", "n1", "gnd", 10.0, 1e-9)
    b_no_von.add_resistor("Rs2", "a", "n2", 1e-3)
    b_no_von.add_switch("S2", "n2", "gnd", 10.0, 1e-9)
    b_no_von.add_voltage_source("Vamb", "amb", "gnd", T_AMB)
    b_no_von.add_resistor("Rth1", "tj1", "amb", 1.0)
    b_no_von.add_capacitor("Cth1", "tj1", "amb", 5e-3)
    b_no_von.add_resistor("Rth2", "tj2", "amb", 5.0)
    b_no_von.add_capacitor("Cth2", "tj2", "amb", 1e-3)
    for dev, junc in (("S1", "tj1"), ("S2", "tj2")):
        b_no_von.set_device_losses(dev, junction=junc, conduction="electrical")

    r1 = p.simulate(b1, 0.03, dt=1e-4, switch_fn=fn1)
    r2 = p.simulate(b2, 0.03, dt=1e-4, switch_fn=fn2)
    r_no_von = p.simulate(b_no_von, 0.03, dt=1e-4, switch_fn=fn1)
    assert np.array_equal(r1.states, r_no_von.states)
    assert r1.device_energy("S1")["E_cond_electrical"] == r_no_von.device_energy("S1")["E_cond_electrical"]
    assert r1.device_energy("S2")["E_cond_electrical"] == r_no_von.device_energy("S2")["E_cond_electrical"]
    s1 = r1.final_snapshot.__getstate__()
    s2 = r2.final_snapshot.__getstate__()
    assert s1[17][0] == 2.0
    assert s1[17] == s2[17]
    assert pickle.dumps(r1.final_snapshot) == pickle.dumps(r2.final_snapshot)


def test_electrical_feedback_validation_refusals():
    """Invalid electrical_feedback specs are refused at set_device_losses by name."""
    b = p.CircuitBuilder()
    b.add_current_source("I", "a", "gnd", 10.0)
    b.add_switch("S1", "a", "gnd", 10.0, 1e-9)
    b.add_voltage_source("Vamb", "amb", "gnd", T_AMB)
    b.add_resistor("Rth", "tj", "amb", 1.0)
    b.add_capacitor("Cth", "tj", "amb", 1e-3)
    v_on = p.ConductionTable([0.0, 10.0], [25.0, 125.0], [0.0, 0.0, 1.0, 2.0])

    with pytest.raises(ValueError, match="S1.*V_on"):
        b.set_device_losses("S1", junction="tj", electrical_feedback=True)
    with pytest.raises(ValueError, match="S1.*junction"):
        b.set_device_losses("S1", Tj=25.0, V_on=v_on, electrical_feedback=True)
    for bad_dt in (0.0, -5.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="dT_refresh"):
            b.set_device_losses("S1", junction="tj", V_on=v_on,
                                electrical_feedback=True, dT_refresh=bad_dt)
    with pytest.raises(p.OptionsError, match="dT_refresh") as ei:
        b.set_device_losses("S1", junction="tj", V_on=v_on,
                            electrical_feedback=True, dT_refresh=True)
    assert ei.value.option == "dT_refresh"


@pytest.mark.parametrize("engine", ["trbdf2", "dsed", "bdf1"])
def test_non_pwl_engines_refuse_electrical_feedback_by_name(engine):
    """Engines without online electrical feedback refuse it with UnsupportedError
    naming the engine, feature='electrical_feedback', and device."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_switch("S1", "in", "o", 10.0, 1e-9)
    b.add_resistor("RL", "o", "gnd", 1.0)
    b.add_voltage_source("Vamb", "amb", "gnd", T_AMB)
    b.add_resistor("Rth", "tj", "amb", 1.0)
    b.add_capacitor("Cth", "tj", "gnd", 1e-3, T_AMB)
    v_on = p.ConductionTable([0.0, 10.0], [25.0, 125.0], [0.0, 0.0, 1.0, 2.0])
    b.set_device_losses("S1", junction="tj", V_on=v_on, electrical_feedback=True)
    fn = _const_mask([True])

    with pytest.raises(p.UnsupportedError) as ei:
        if engine == "bdf1":
            p._pulsim.run_transient_bdf1(
                b,
                p._pulsim.SimulationOptions(t_start=0.0, t_end=1e-4, dt=1e-6),
                fn,
            )
        else:
            p.simulate(b, 1e-4, engine=engine, switch_fn=fn)
    assert (ei.value.engine, ei.value.feature, ei.value.device) == (
        engine, "electrical_feedback", "S1",
    )


def test_auto_without_dt_and_yaml_electrical_feedback():
    """engine='auto' without dt refuses electrical_feedback cleanly (suggesting
    dt=), and YAML losses: accepts electrical_feedback / dT_refresh."""
    yaml_src = """
circuit:
  devices:
    - {type: current_source, name: I, from: a, to: gnd, I: 20.0}
    - {type: resistor, name: Rs1, from: a, to: n1, R: 1.0e-3}
    - type: switch
      name: S1
      from: n1
      to: gnd
      g_on: 10.0
      g_off: 1.0e-9
      losses:
        junction: tj1
        electrical_feedback: true
        dT_refresh: 5.0
        v_on: {i: [0.0, 10.0, 20.0], tj: [25.0, 125.0], v: [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]]}
    - {type: resistor, name: Rs2, from: a, to: n2, R: 1.0e-3}
    - type: switch
      name: S2
      from: n2
      to: gnd
      g_on: 10.0
      g_off: 1.0e-9
      losses:
        junction: tj2
        electrical_feedback: true
        dT_refresh: 5.0
        v_on: {i: [0.0, 10.0, 20.0], tj: [25.0, 125.0], v: [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]]}
    - {type: voltage_source, name: Vamb, from: amb, to: gnd, V: 25.0}
    - {type: resistor, name: Rth1, from: tj1, to: amb, R: 1.0}
    - {type: capacitor, name: Cth1, from: tj1, to: amb, C: 5.0e-3}
    - {type: resistor, name: Rth2, from: tj2, to: amb, R: 5.0}
    - {type: capacitor, name: Cth2, from: tj2, to: amb, C: 1.0e-3}
"""
    loaded = p.load_yaml_string(yaml_src)
    b = getattr(loaded, "builder", None) or loaded
    fn = _const_mask([True, True])
    with pytest.raises(p.UnsupportedError) as ei:
        p.simulate(b, 0.01, switch_fn=fn)
    assert ei.value.feature == "electrical_feedback"

    res = p.simulate(b, 0.03, dt=1e-4, switch_fn=fn)
    assert res.engine_used == "pwl"
    assert float(res.i("Rs1")[-1]) > float(res.i("Rs2")[-1]) + 1.0
    assert res.device_energy("S2")["electrical_refreshes"] > 0


def _law_current_branch_index(builder: p.CircuitBuilder, name: str) -> int:
    return int(builder.branch_id_of(name))


def test_summaries_agree_with_kernel_on_feedback_diodes():
    """device_loss_summary, device_thermal_summary, and _probes.law_current must
    handle array-valued V_f/g_on on feedback-refreshed diodes without crashing
    and match kernel E_cond_electrical, sense-resistor i_rms, and T_j."""
    from pulsim import _probes
    from pulsim._diode_state import diode_state_traces

    b = _parallel_diodes(feedback=True, dT_refresh=2.0)
    res = p.simulate(b, 0.03, dt=1e-4)
    assert res.device_energy("D1")["electrical_refreshes"] > 0
    assert res.device_energy("D2")["electrical_refreshes"] > 0

    loss_sum = {e["name"]: e for e in p.device_loss_summary(b, res)}
    thermal_specs = {
        "D1": {"stages": [p.FosterStage(1.0, 5e-3)], "T_ambient_C": T_AMB},
        "D2": {"stages": [p.FosterStage(5.0, 5e-3)], "T_ambient_C": T_AMB},
    }
    th_sum = {
        e["name"]: e
        for e in p.device_thermal_summary(b, res, thermal_specs=thermal_specs)
    }

    traces = diode_state_traces(b, res)
    span = float(res.times[-1] - res.times[0])
    for dev, rs, junc in (("D1", "Rs1", "tj1"), ("D2", "Rs2", "tj2")):
        e_kern = res.device_energy(dev)["E_cond_electrical"]
        assert math.isclose(loss_sum[dev]["E_total"], e_kern, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(
            th_sum[dev]["P_cond_avg"] * span, e_kern, rel_tol=1e-9, abs_tol=1e-12
        )
        assert math.isclose(loss_sum[dev]["i_rms"], loss_sum[rs]["i_rms"], rel_tol=1e-7)
        assert math.isclose(
            float(th_sum[dev]["T_j_trace"][-1]),
            float(res.v(junc)[-1]),
            rel_tol=5e-3,
            abs_tol=0.25,
        )
        bid = _law_current_branch_index(b, dev)
        d_cond = traces[bid].conducting
        i_law = _probes.law_current(
            b, dev, bid, res.states, res.times, d_cond, result=res
        )
        np.testing.assert_allclose(i_law, res.i(rs), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("variant", ["conductance", "branch_finite", "branch_ideal"])
def test_summaries_and_law_current_on_feedback_switches_conductance_and_branch(variant):
    """device_loss_summary, device_thermal_summary, and _probes.law_current must
    use feedback-refreshed (g_on, V_f) on paralleled switches for conductance-form,
    finite-g_on branch-form, and g_on=inf conduction='table' ideal branch-form."""
    from pulsim import _probes

    if variant == "conductance":
        b, fn = _parallel_switches(
            feedback=True, conduction="electrical", with_sense_resistors=True
        )
    else:
        b = p.CircuitBuilder()
        b.add_current_source("I", "a", "gnd", 20.0)
        b.add_resistor("Rs1", "a", "n1", 1e-3)
        if variant == "branch_finite":
            b.add_switch("S1", "n1", "gnd", 10.0, 1e-9, form="branch")
            b.add_resistor("Rs2", "a", "n2", 1e-3)
            b.add_switch("S2", "n2", "gnd", 10.0, 1e-9, form="branch")
            conduction = "electrical"
        else:
            b.add_ideal_switch("S1", "n1", "gnd", R_on=0.0, g_off=1e-9)
            b.add_resistor("Rs2", "a", "n2", 1e-3)
            b.add_ideal_switch("S2", "n2", "gnd", R_on=0.0, g_off=1e-9)
            conduction = "table"
        b.add_voltage_source("Vamb", "amb", "gnd", T_AMB)
        b.add_resistor("Rth1", "tj1", "amb", 1.0)
        b.add_capacitor("Cth1", "tj1", "amb", 5e-3)
        b.add_resistor("Rth2", "tj2", "amb", 5.0)
        b.add_capacitor("Cth2", "tj2", "amb", 1e-3)

        r25 = 0.1
        r125 = 0.1 * (1.0 + 0.01 * 100.0)
        v_on = p.ConductionTable(
            [0.0, 10.0, 20.0], [25.0, 125.0],
            [0.0, 0.0, 10.0 * r25, 10.0 * r125, 20.0 * r25, 20.0 * r125],
        )
        for dev, junc in (("S1", "tj1"), ("S2", "tj2")):
            b.set_device_losses(
                dev,
                junction=junc,
                V_on=v_on,
                conduction=conduction,
                electrical_feedback=True,
                dT_refresh=5.0,
            )
        fn = _const_mask([True, True])

    res = p.simulate(b, 0.03, dt=1e-4, switch_fn=fn)
    assert res.device_energy("S1")["electrical_refreshes"] > 0
    assert res.device_energy("S2")["electrical_refreshes"] > 0

    loss_sum = {e["name"]: e for e in p.device_loss_summary(b, res, switch_fn=fn)}
    thermal_specs = {
        "S1": {"stages": [p.FosterStage(1.0, 5e-3)], "T_ambient_C": T_AMB},
        "S2": {"stages": [p.FosterStage(5.0, 5e-3)], "T_ambient_C": T_AMB},
    }
    th_sum = {
        e["name"]: e
        for e in p.device_thermal_summary(
            b, res, thermal_specs=thermal_specs, switch_fn=fn
        )
    }

    span = float(res.times[-1] - res.times[0])
    closed = np.ones(len(res.times), dtype=bool)
    for dev, rs, junc in (("S1", "Rs1", "tj1"), ("S2", "Rs2", "tj2")):
        e_kern = res.device_energy(dev)["E_cond_electrical"]
        assert math.isclose(loss_sum[dev]["E_total"], e_kern, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(
            th_sum[dev]["P_cond_avg"] * span, e_kern, rel_tol=1e-9, abs_tol=1e-12
        )
        assert math.isclose(loss_sum[dev]["i_rms"], loss_sum[rs]["i_rms"], rel_tol=1e-7)
        if variant != "branch_ideal":
            assert math.isclose(
                float(th_sum[dev]["T_j_trace"][-1]),
                float(res.v(junc)[-1]),
                rel_tol=5e-3,
                abs_tol=0.25,
            )
        bid = _law_current_branch_index(b, dev)
        i_law = _probes.law_current(b, dev, bid, res.states, res.times, closed, result=res)
        np.testing.assert_allclose(i_law, res.i(rs), rtol=1e-9, atol=1e-9)



def test_the_docs_example_runs_and_prints_what_the_page_shows():
    """docs/losses-and-thermal.md, "Electrical-thermal feedback": the page
    is not in test_doc_snippets' list, so its example is run here."""
    import contextlib
    import io
    import re
    from pathlib import Path
    page = (Path(__file__).resolve().parents[2] / "docs"
            / "losses-and-thermal.md").read_text(encoding="utf-8")
    sec = page[page.index("### Electrical-thermal feedback"):]
    code = sec.split("```python\n", 1)[1].split("```", 1)[0]
    shown = sec.split("```text\n", 1)[1].split("```", 1)[0]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "losses-and-thermal.md", "exec"), {})
    num = re.compile(r"-?\d+\.?\d*")
    got, want = out.getvalue().split(), shown.split()
    assert [num.sub("#", w) for w in got] == [num.sub("#", w) for w in want]
    for g, w in zip(num.findall(out.getvalue()), num.findall(shown)):
        unit = 10.0 ** -len(w.partition(".")[2])   # one unit of the last digit
        assert abs(float(g) - float(w)) <= 1.01 * unit
