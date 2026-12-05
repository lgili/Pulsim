"""Pins the heat delivered to tutorial 11's thermal network under the restart rule.

The fixed engine injects each step's loss heat as a constant power over the next step and
relies on the trapezoidal carry; the restart steps after an edge drop part of that carry,
so under the restart rule part of the booked conduction heat never reaches the thermal
network (about 0.114 W of 30.69 W at dt = 1e-6) and the junction temperature converges at
first order in dt. The diagnosis is in ``openspec/changes/update-3.0-follow-ups/design.md``
("Junction temperature: first order under the restart rule"). The marked tests state the
acceptance of the cure and are expected failures today; removing the marks is the
acceptance of update-3.0-follow-ups task 12.3. The unmarked control (restart rule off)
passes today.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

TUTORIAL = (Path(__file__).resolve().parents[2] / "docs" / "tutorials"
            / "11-electrothermal-plecs-buck.md")
T_END = 0.02
T_AMB = 40.0


def _run(tmp_path, monkeypatch, dt, rule):
    """Runs the tutorial's setup blocks (its XML goes to tmp_path), then the closed loop."""
    blocks = re.findall(r"```python\n(.*?)```", TUTORIAL.read_text(encoding="utf-8"), re.S)
    ns: dict = {}
    monkeypatch.chdir(tmp_path)
    exec(compile(blocks[0], "tutorial11_block0", "exec"), ns)
    exec(compile(blocks[1], "tutorial11_block1", "exec"), ns)
    res = p.simulate(ns["b_closed"], T_END, dt=dt, switch_fn=ns["sw_fn"],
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "under the restart rule the restart steps after each edge drop part of the carried "
    "conduction heat: the thermal network receives 0.114 W less than the booked 30.69 W at "
    "dt = 1e-6 (3.7e-3 relative); update-3.0-follow-ups task 12.3"))
@pytest.mark.parametrize("dt", [1e-6, 2e-7])
def test_restart_rule_delivers_the_booked_heat(tmp_path, monkeypatch, dt):
    res, chain = _run(tmp_path, monkeypatch, dt, rule=True)
    err, booked = _balance(res, chain)
    assert abs(err) <= 1e-6 * booked


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "the heat the restart rule fails to deliver leaves tutorial 11's mean junction "
    "temperature at 71.0137 C at dt = 1e-6 against 71.1456 C; "
    "update-3.0-follow-ups task 12.3"))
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
