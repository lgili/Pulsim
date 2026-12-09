"""Pins the heat delivered to tutorial 11's thermal network under the restart rule.

The fixed engine injects each step's loss heat as a constant power over the next step and
relies on the trapezoidal carry. The restart steps after an edge read no carry; before the
cure (update-3.0-follow-ups task 12.3) they dropped part of it, so about 0.114 W of 30.69 W
never reached the network at dt = 1e-6 and the junction temperature converged at first
order in dt (71.0137 C). A restart stage now injects (2/3)(E/h + S/2), S the power the
last commit carried, so the network receives the booked heat however restart and
trapezoidal steps are chained. Diagnosis and derivation:
``openspec/changes/update-3.0-follow-ups/design.md`` ("Junction temperature: first order
under the restart rule").
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

TUTORIAL = (Path(__file__).resolve().parents[2] / "docs" / "tutorials"
            / "11-electrothermal-plecs-buck.md")
T_END = 0.02
T_AMB = 40.0


def _load_tutorial(tmp_path, monkeypatch):
    blocks = re.findall(r"```python\n(.*?)```", TUTORIAL.read_text(encoding="utf-8"), re.S)
    ns: dict = {}
    monkeypatch.chdir(tmp_path)
    exec(compile(blocks[0], "tutorial11_block0", "exec"), ns)
    exec(compile(blocks[1], "tutorial11_block1", "exec"), ns)
    return ns


def _run(tmp_path, monkeypatch, dt, rule, engine="pwl", duty=None):
    """Runs the tutorial's setup blocks (its XML goes to tmp_path), then the closed loop
    (or, with ``duty``, the same circuit at a fixed duty)."""
    ns = _load_tutorial(tmp_path, monkeypatch)
    b, sw_fn = ns["b_closed"], ns["sw_fn"]
    if duty is not None:
        sw_fn = p.make_pwm_switch_fn(ns["F_SW"], duty, b.switch_index_of("Q1"),
                                     b.graph.num_switches)
    res = p.simulate(b, T_END, dt=dt, engine=engine, switch_fn=sw_fn,
                     discontinuity_restart=rule)
    return res, ns["chain"]


def _balance(res, chain):
    """Network intake minus (booked energy - heat still pending), and the booked energy (J).

    Intake = the Cauer capacitors' energy change plus the integral of the R1 current to
    ambient, as in probes/tj_restart_heat_balance.py.
    """
    (_, r1), (c0, c1) = chain.R, chain.second  # Cauer: second = C per stage
    t = np.asarray(res.times)
    tj, n1 = np.asarray(res.v("Tj_Q1")), np.asarray(res.v("Th_Q1_n1"))
    out = np.sum(np.diff(t) * 0.5 * (n1[1:] + n1[:-1] - 2 * T_AMB) / r1)
    intake = c0 * (tj[-1] - T_AMB) + c1 * (n1[-1] - T_AMB) + out
    e = res.device_energy("Q1")
    booked = e["E_on"] + e["E_off"] + e["E_cond_table"]
    return intake - (booked - res.heat_pending), booked


@pytest.mark.parametrize("dt", [1e-6, 2e-7])
def test_restart_rule_delivers_the_booked_heat(tmp_path, monkeypatch, dt):
    res, chain = _run(tmp_path, monkeypatch, dt, rule=True)
    err, booked = _balance(res, chain)
    assert abs(err) <= 1e-6 * booked


def test_restart_rule_junction_temperature(tmp_path, monkeypatch):
    res, _ = _run(tmp_path, monkeypatch, 1e-6, rule=True)
    t = np.asarray(res.times)
    tj = p.time_average(t, np.asarray(res.v("Tj_Q1")), t_from=T_END - 1e-3, t_to=T_END)
    assert abs(tj - 71.1456) <= 0.01


@pytest.mark.parametrize("dt", [1e-6, 2e-7])
def test_rule_off_delivers_the_booked_heat(tmp_path, monkeypatch, dt):
    # Measured 2026-12-05 on macOS: 1.2e-12 (dt 1e-6) and 8.1e-13 (dt 2e-7) relative; the
    # 1e-6 band is the acceptance of the cure, so the control holds to it too.
    res, chain = _run(tmp_path, monkeypatch, dt, rule=False)
    err, booked = _balance(res, chain)
    assert abs(err) <= 1e-6 * booked



def test_trbdf2_delivers_the_booked_heat(tmp_path, monkeypatch):
    res, chain = _run(tmp_path, monkeypatch, 1e-6, rule=False, engine="trbdf2")
    err, booked = _balance(res, chain)
    assert abs(err) <= 1e-6 * booked
    ledger = res.heat_injected + res.heat_pending
    assert abs(ledger - booked) <= 1e-10 * booked


def test_split_substep_edge_delivers_the_booked_heat(tmp_path, monkeypatch):
    # duty=0.37 puts turn-off at 18.5 us + k*50 us, splitting [18 us, 19 us]
    # into a 0.5 us trapezoidal piece and a 0.5 us restart piece.
    res, chain = _run(tmp_path, monkeypatch, 1e-6, rule=True, duty=0.37)
    err, booked = _balance(res, chain)
    assert abs(err) <= 1e-6 * booked
    ledger = res.heat_injected + res.heat_pending
    assert abs(ledger - booked) <= 1e-10 * booked


def test_midrun_snapshot_resume_parity_under_restart(tmp_path, monkeypatch):
    ns = _load_tutorial(tmp_path, monkeypatch)
    b, sw_fn = ns["b_closed"], ns["sw_fn"]
    dt = 1e-6
    t_mid = 0.0100015  # mid-restart-window after the 10 ms edge

    full = p.simulate(b, T_END, dt=dt, switch_fn=sw_fn, discontinuity_restart=True)
    seg1 = p.simulate(b, t_mid, dt=dt, switch_fn=sw_fn, discontinuity_restart=True)
    snap = pickle.loads(pickle.dumps(seg1.final_snapshot))
    seg2 = p.simulate(b, T_END, dt=dt, switch_fn=sw_fn, discontinuity_restart=True,
                      resume_from=snap)

    assert np.array_equal(seg2.states[-1], full.states[-1])
    assert seg2.heat_injected == full.heat_injected
    assert seg2.heat_pending == full.heat_pending
    assert seg2.device_energy("Q1") == full.device_energy("Q1")
    (_, r1), (c0, c1) = ns["chain"].R, ns["chain"].second
    t1, t2 = np.asarray(seg1.times), np.asarray(seg2.times)
    n1_1 = np.asarray(seg1.v("Th_Q1_n1"))
    tj2, n1_2 = np.asarray(seg2.v("Tj_Q1")), np.asarray(seg2.v("Th_Q1_n1"))
    out = (
        np.sum(np.diff(t1) * 0.5 * (n1_1[1:] + n1_1[:-1] - 2 * T_AMB) / r1)
        + np.sum(np.diff(t2) * 0.5 * (n1_2[1:] + n1_2[:-1] - 2 * T_AMB) / r1)
    )
    intake = c0 * (tj2[-1] - T_AMB) + c1 * (n1_2[-1] - T_AMB) + out
    e = seg2.device_energy("Q1")
    booked = e["E_on"] + e["E_off"] + e["E_cond_table"]
    assert abs(intake - (booked - seg2.heat_pending)) <= 1e-6 * booked

# ---- task 12.3 / 12.4: by kind of heat, a Foster chain, two devices on one node ----

R0, R1, C0, C1 = 0.4, 0.6, 0.002, 0.005


def _rig(tmp_path, monkeypatch, kind, foster=False, shared=None):
    """Tutorial 11's buck and part, with a hand-built two-stage chain on node ``tj``.

    ``kind``: "conduction" (no E_on / E_off), "switching" (a zero V_on table) or "both".
    ``foster``: R // C per stage instead of the Cauer ladder. ``shared``: the diode D1
    deposits its own V_on heat too, on a DCM load (RL = 200 ohm, so neither device conducts
    in the step that ends the run: no carried heat at the end, and D1's natural turn-off
    splits steps), into Q1's junction ("node") or into its own junction stage ``tjd`` on
    Q1's heatsink node ``n1`` ("heatsink").
    """
    blocks = re.findall(r"```python\n(.*?)```", TUTORIAL.read_text(encoding="utf-8"), re.S)
    ns: dict = {}
    monkeypatch.chdir(tmp_path)
    exec(compile(blocks[0], "tutorial11_block0", "exec"), ns)
    part = ns["part"]
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 400.0)
    b.add_switch("Q1", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, 0.0, 0.7)
    b.add_inductor("L", "sw", "vout", 1e-3, 10.0)
    b.add_capacitor("Cout", "vout", "gnd", 100e-6, 200.0)
    b.add_resistor("RL", "vout", "gnd", 200.0 if shared else 20.0)
    if shared == "heatsink":
        b.add_resistor("R0d", "tjd", "n1", R0)
        b.add_capacitor("C0d", "tjd", "gnd", C0, T_AMB)
    b.add_voltage_source("Vamb", "amb", "gnd", T_AMB)
    b.add_resistor("R0", "tj", "n1", R0)
    b.add_resistor("R1", "n1", "amb", R1)
    if foster:
        b.add_capacitor("C0", "tj", "n1", C0)
        b.add_capacitor("C1", "n1", "amb", C1)
    else:
        b.add_capacitor("C0", "tj", "gnd", C0, T_AMB)
        b.add_capacitor("C1", "n1", "gnd", C1, T_AMB)
    i_ax, tj_ax, v = part.conduction["v_on"]
    v = np.asarray(v, float).ravel() * (0.0 if kind == "switching" else 1.0)
    von = p.ConductionTable(np.asarray(i_ax, float).tolist(),
                            np.asarray(tj_ax, float).tolist(), v.tolist())
    sw = kind != "conduction"
    b.set_device_losses("Q1", junction="tj", V_on=von, conduction="table",
                        E_on=part.loss_tables["Eon"] if sw else None,
                        E_off=part.loss_tables["Eoff"] if sw else None)
    devices = ["Q1"]
    if shared:
        b.set_device_losses("D1", junction="tjd" if shared == "heatsink" else "tj",
                            V_on=von, conduction="table")
        devices.append("D1")
    fn = p.make_pwm_switch_fn(20e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)
    return b, fn, devices


def _rig_balance(res, devices, foster, shared=None):
    """Network intake minus (booked - pending), and booked (J). The chain is in series, so a
    Foster chain's intake is what its last stage passed (C1's charge plus R1's integral);
    a Cauer chain's is every capacitor's charge plus R1's integral."""
    t = np.asarray(res.times)
    tj, n1 = np.asarray(res.v("tj")), np.asarray(res.v("n1"))
    out = np.sum(np.diff(t) * 0.5 * (n1[1:] + n1[:-1] - 2 * T_AMB) / R1)
    stored = (C1 * (n1[-1] - T_AMB) if foster
              else C0 * (tj[-1] - T_AMB) + C1 * (n1[-1] - T_AMB))
    if shared == "heatsink":
        stored += C0 * (np.asarray(res.v("tjd"))[-1] - T_AMB)
    booked = 0.0
    for d in devices:
        e = res.device_energy(d)
        booked += e["E_on"] + e["E_off"] + e["E_cond_table"]
    return stored + out - (booked - res.heat_pending), booked


@pytest.mark.parametrize("rule", [True, False])
@pytest.mark.parametrize("dt", [1e-6, 2e-7])
@pytest.mark.parametrize("kind,foster,shared", [
    ("conduction", False, None),
    ("switching", False, None),
    ("both", True, None),
    ("both", False, "node"),
    ("both", False, "heatsink"),
])
def test_heat_delivery_by_kind_and_network(tmp_path, monkeypatch, kind, foster, shared,
                                           dt, rule):
    # Rule on, dt = 1e-6 / 2e-7, relative, measured on macOS 2026-12-05. Before the cure
    # (3.0.0): conduction only -1.4e-2 / -3.2e-3, both on Foster -3.7e-3 / -8.2e-4, Q1 + D1 on
    # one node -3.4e-4 / +5.7e-7, on a shared heatsink -3.5e-4 / -2.3e-6; switching only
    # +1.6e-8 / +7.0e-10. After: at most 1.4e-8 (switching only at 1e-6); rule off ~1e-11.
    b, fn, devices = _rig(tmp_path, monkeypatch, kind, foster, shared)
    res = p.simulate(b, T_END, dt=dt, switch_fn=fn, discontinuity_restart=rule)
    assert (res.n_restart_steps > 0) == rule
    err, booked = _rig_balance(res, devices, foster, shared)
    assert booked > 0.0
    assert abs(err) <= 1e-6 * booked
