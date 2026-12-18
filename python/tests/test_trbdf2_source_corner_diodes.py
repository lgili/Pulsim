"""Row 38: a diode decided at a source corner that turns a Newton device off.

``buck_igbt.yaml`` with the PWM drive between gate and emitter (15 V): Q1 (``IgbtLevel1``) is
turned off by the PWM *source*, not by a gate edge. The variable-step engine landed on the
source corner and committed the post-corner probe with the freewheel diode D1 still OFF: sw at
-i_L/g_off (about -3.7e6 V) for one short step, which destroys a share h/(h + L*g_off) of the
inductor current at every turn-off. Measured before the cure (2026-12-18): average V(out) over
300-350 us 5.715 V (trbdf2) / 5.835 V (esdirk43) against 14.8537 V on pwl.

Oracle: pwl at dt 2e-8 (first order at the edges; dt 2e-7 reads 14.853595 V, 6e-6 relative
from dt 2e-8, so dt 2e-8 is good to about 6e-7). Measured after the cure: trbdf2 14.853691 V,
esdirk43 14.853682 V, pwl 14.853685 V (4e-7 / 2e-7 relative). Band 1e-5 relative: 10x the
oracle's own error, five orders under the defect (-61 %). min v(sw): pwl -0.06881 V; trbdf2
-0.06883 V; the defect -3.7e6 V; bound -0.1 V.
The fuzz plugin perturbs Rdcr, Rload and C1 here.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pulsim as p
import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path[:0] = [str(BENCH), str(BENCH / "tools")]

import v1_reader  # noqa: E402

pytest.importorskip("yaml")


def _run(engine, **kw):
    case = v1_reader.load(BENCH / "circuits/switching/buck/buck_igbt.yaml")
    vpwm = next(c for c in case._components if c["name"] == "Vpwm")
    vpwm.update({"nodes": ["ctrl", "sw"], "waveform": dict(vpwm["waveform"], v_high=15.0)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = case.run(engine, **kw)
    return r, [str(x.message) for x in w]


@pytest.fixture(scope="module")
def oracle():
    r, _ = _run("pwl", dt=2e-8)
    return r.avg("v(out)", 300e-6, 350e-6)


@pytest.mark.parametrize("kw", [{}, {"integrator": "esdirk43"}], ids=["trbdf2", "esdirk43"])
def test_a_source_corner_turn_off_decides_the_freewheel_diode(kw, oracle):
    r, msgs = _run("trbdf2", **kw)
    assert float(np.min(np.asarray(r.v("sw")))) >= -0.1
    assert not any("commutation rule forbids" in m for m in msgs), msgs
    assert r.avg("v(out)", 300e-6, 350e-6) == pytest.approx(oracle, rel=1e-5)


def _opening():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("L", "vin", "sw", 1e-3)
    b.add_switch("S", "sw", "gnd", 1e3, 1e-12)    # no freewheel path: a real megavolt
    return b


@pytest.mark.parametrize("engine", ["trbdf2", "pwl"])
@pytest.mark.parametrize("where", ["none", "on_node", "elsewhere"])
def test_the_implausible_voltage_text_names_a_held_diode(monkeypatch, where, engine):
    """The implausible-voltage warning said "Nothing in the solver is wrong" on row 38, where
    the opened path was D1 held OFF by the engine. A diode held on the flagged node is named as
    a possible cause; one held elsewhere is named without that claim (the old text blamed any
    held diode). The advice is an independent check: pwl at a fixed dt for trbdf2, dsed or a
    smaller dt for pwl (not pwl again). Held diodes stubbed: after the cure no known circuit
    pairs the two. pwl runs without the restart rule so the megavolt stays a stored row (with it
    the cut is an impulse record, another warning). The fuzz plugin cannot perturb this
    circuit (no R, no C)."""
    def held(builder, res):
        ends = set(range(len(builder.graph.nodes)))   # every node: certainly the flagged one
        return {"none": [], "on_node": [("D1", ends)], "elsewhere": [("D9", set())]}[where]
    monkeypatch.setattr(p, "_held_diodes", held)
    kw = (dict(engine="pwl", dt=1e-6, discontinuity_restart=False) if engine == "pwl"
          else dict(engine="trbdf2"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.simulate(_opening(), t_end=2e-4, switch_fn=p.make_pwm_switch_fn(1e4, 0.5, 0, 1), **kw)
    msg = next(str(x.message) for x in w if "largest voltage any source" in str(x.message))
    assert ("Nothing in the solver is wrong" in msg) == (where != "on_node"), msg
    assert ("held diode(s) 'D1', on this node" in msg) == (where == "on_node"), msg
    assert ("('D9'), not on this node" in msg) == (where == "elsewhere"), msg
    if where != "none":
        assert ("engine='pwl' and a fixed dt" in msg) == (engine == "trbdf2"), msg
        assert ("engine='dsed'" in msg) == (engine == "pwl"), msg


def test_pwl_runs_the_ground_referenced_igbt_buck(oracle):
    """``buck_igbt.yaml`` as shipped (PWM gate drive to ground, so V_GE = v(ctrl) - v(sw)):
    pwl aborted at 8e-6 s. At Q1's turn-off its Newton solve held the freewheel diode D1
    OFF; the only path left for i_L was Q1 as a source follower, and Newton two-cycled
    between cut-off (sw at -i_L/g_off) and saturation. A failed Newton solve now tries each
    OFF diode ON alone (as trbdf2's source corner). Measured: avg V(out) 14.853595 V at the
    file's dt 2e-7 (14.853685 V at dt 2e-8, trbdf2 14.853691 V), min v(sw) -0.0686 V. Band
    1e-5 relative of the dt 2e-8 oracle: the dt 2e-7 run's own first-order edge error is
    6e-6 (module docstring)."""
    case = v1_reader.load(BENCH / "circuits/switching/buck/buck_igbt.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run("pwl")
    assert float(np.min(np.asarray(r.v("sw")))) >= -0.1
    assert r.avg("v(out)", 300e-6, 350e-6) == pytest.approx(oracle, rel=1e-5)
