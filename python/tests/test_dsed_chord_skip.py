"""`engine='dsed'`, output rule: the second solve of a stored row's step (with the decaying
parts g, F-X-8) is skipped when g fails every probe the measured solve failed, read on the
failing row alone. The skip is exact: `PULSIM_TEST_CHORD_FULL_G_PASS` runs the pass whole
and the run must be the same to the bit (times, rows, events).

Run as a script (`python test_dsed_chord_skip.py`) it prints one line per situation of the
round-71b review (output instants on gate edges, odd output spacing, t_end on an edge, a
source corner at a gate edge, output_rtol 0 and 1e-7, a dt cap, closed loops): the hash of
times, rows and events, and the second-solve counters."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
CODE = (
    "import hashlib, sys, warnings\n"
    f"sys.path[:0] = {[str(BENCH / 'tools'), str(BENCH)]!r}\n"
    "import numpy as np, v1_reader, pulsim as p\n"
    "warnings.simplefilter('ignore')\n"
    "c = v1_reader.load(sys.argv[1])\n"
    "b, sfn, obs = c.build()\n"
    "kw = dict(engine='dsed', t_start=c.t_start, switch_fn=sfn) if sfn else dict(engine='dsed', t_start=c.t_start)\n"
    "x0 = None if c.uic else c._dc_start(b, sfn)\n"
    "if x0 is not None: kw['initial_state'] = x0\n"
    "r = p.simulate(b, c.t_end, **kw)  # no dt: the netlist's dt would turn the output rule off\n"
    "h = hashlib.md5()\n"
    "for a in (r.times, r.states, r.event_times):\n"
    "    h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())\n"
    "og = r.diagnostics['output_grid']\n"
    "print(len(r.times), h.hexdigest(), og['n_output_g_pass'], og['n_output_g_skipped'])\n")


def _child(args, full):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    env.pop("PULSIM_TEST_CHORD_FULL_G_PASS", None)
    if full:
        env["PULSIM_TEST_CHORD_FULL_G_PASS"] = "1"
    p = subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True,
                       timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout.strip().splitlines()


@pytest.mark.parametrize("rel", [
    "circuits/switching/basic/chopper_with_rc_snubber.yaml",  # 1.5x the engine time of 3.1.0 before
    "circuits/switching/isolated/psfb_full_bridge_zvs.yaml",    # capacitor loops, refined modes
    "circuits/switching/inverter/half_bridge_inverter_lc.yaml",  # a sinusoidal reference: g differs from z
])
def test_chord_skip_is_exact(rel):
    out = [_child(["-c", CODE, str(BENCH / rel)], full)[-1].split() for full in (False, True)]
    assert int(out[0][0]) > 100
    assert out[0][:2] == out[1][:2]
    # the same rule calls reach the pass: forced whole, every one of them runs it
    passes, skips = int(out[0][2]), int(out[0][3])
    assert int(out[1][3]) == 0
    assert int(out[1][2]) == passes + skips


def test_chord_skip_really_skips():
    """chopper_with_rc_snubber under the default output rule (no dt): the counters of
    diagnostics['output_grid'] (exact_chord_step's ChordWork). Measured 2026-12-30 (macOS):
    4732 stored rows; 6714 rule calls reached the second solve and all 6714 skipped it
    (0 ran whole), i.e. 1.4 solves per stored row saved. A skip that never fires (the pass
    run whole on every call, as before round 71b) reads 0 skipped; the bounds leave a factor
    of 4 for calls decided at round-off on other platforms."""
    rows, _, passes, skips = _child(
        ["-c", CODE, str(BENCH / "circuits/switching/basic/chopper_with_rc_snubber.yaml")],
        False)[-1].split()
    rows, passes, skips = int(rows), int(passes), int(skips)
    assert skips > rows / 3
    assert skips > 3 * passes


def test_chord_skip_is_exact_on_the_review_situations():
    """Every situation of the round-71b review: the skip and the forced full pass agree to
    the bit (times, rows, events; a refusal by its message)."""
    a, b = (_child([__file__], full) for full in (False, True))
    assert len(a) == len(b) >= 52
    diff = [(x, y) for x, y in zip(a, b) if x.split()[:3] != y.split()[:3]]
    assert not diff, diff[:4]


# ----------------------------------------------------------------- situations (child)
def _situations():
    import math

    import pulsim as p

    gon = 1e3

    def lld(goff=1e-9):
        b = p.CircuitBuilder()
        b.add_pulse_voltage_source("V", "s", "gnd", -100.0, 100.0, 0.0, 5e-6, 10e-6)
        b.add_resistor("Rs", "s", "x", 0.05)
        b.add_inductor("Llk", "x", "a", 1e-6)
        b.add_diode("D1", "a", "r", gon, goff)
        b.add_diode("D2", "gnd", "r", gon, goff)
        b.add_inductor("Lo", "r", "o", 20e-6)
        b.add_capacitor("C", "o", "gnd", 10e-6)
        b.add_resistor("R", "o", "gnd", 2.0)
        return b, None

    def buck_llk(goff=1e-9):
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "vin", "gnd", 200.0)
        b.add_switch("Q", "vin", "x", gon, goff)
        b.add_diode("D3", "gnd", "x", gon, goff)
        b.add_inductor("Llk", "x", "a", 2e-6)
        b.add_diode("D1", "a", "r", gon, goff)
        b.add_diode("D2", "gnd", "r", gon, goff)
        b.add_inductor("Lo", "r", "o", 50e-6)
        b.add_capacitor("C", "o", "gnd", 20e-6)
        b.add_resistor("R", "o", "gnd", 5.0)
        return b, p.make_pwm_switch_fn(50e3, 0.45, b.switch_index_of("Q"), b.graph.num_switches)

    def rect3(goff=1e-9):
        b = p.CircuitBuilder()
        for k, ph in enumerate("abc"):
            b.add_sine_voltage_source("V" + ph, "s" + ph, "gnd", 0.0, 325.0, 50.0,
                                      -2 * math.pi * k / 3)
            b.add_inductor("Ls" + ph, "s" + ph, ph, 0.5e-3)
            b.add_diode("Dp" + ph, ph, "p", gon, goff)
            b.add_diode("Dn" + ph, "n", ph, gon, goff)
        b.add_inductor("Ldc", "p", "q", 5e-3)
        b.add_capacitor("C", "q", "n", 1e-3)
        b.add_resistor("R", "q", "n", 20.0)
        b.add_resistor("Rg", "n", "gnd", 1e6)
        return b, None

    def rect1(goff=1e-9):
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("V", "s", "gnd", 0.0, 100.0, 1e3)
        b.add_inductor("Ls", "s", "a", 20e-6)
        for n, an, ca in (("D1", "a", "p"), ("D2", "gnd", "p"), ("D3", "n", "a"),
                          ("D4", "n", "gnd")):
            b.add_diode(n, an, ca, gon, goff)
        b.add_inductor("Ldc", "p", "q", 1e-3)
        b.add_capacitor("C", "q", "n", 100e-6)
        b.add_resistor("R", "q", "n", 10.0)
        return b, None

    def buck(r=10.0):
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", 24.0)
        b.add_switch("Q1", "vin", "sw", 1e3, 1e-9)
        b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
        b.add_inductor("L", "sw", "vout", 100e-6 if r < 50 else 10e-6)
        b.add_capacitor("C", "vout", "gnd", 47e-6)
        b.add_resistor("RL", "vout", "gnd", r)
        return b, p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)

    def buck_pulse():   # a load step exactly at a gate edge: an event and a source corner
        b, fn = buck()
        b.add_pulse_current_source("Iload", "vout", "gnd", 0.0, 1.0, 50e-6, 50e-6, 100e-6)
        return b, fn

    def neg_tank():     # a growing mode clamped by two diodes
        b = p.CircuitBuilder()
        b.add_inductor("L", "t", "gnd", 10e-6)
        b.add_capacitor("C", "t", "gnd", 1e-6)
        b.add_vccs("G", "gnd", "t", "t", "gnd", 0.02)
        b.add_diode("Dp", "t", "cp", gon, 1e-9)
        b.add_voltage_source("Vp", "cp", "gnd", 5.0)
        b.add_diode("Dn", "cn", "t", gon, 1e-9)
        b.add_voltage_source("Vn", "cn", "gnd", -5.0)
        b.add_resistor("Rb", "t", "gnd", 1e4)
        b.add_current_source("Ik", "gnd", "t", 1e-3)
        return b, None

    def hb_lc():
        b = p.CircuitBuilder()
        b.add_pwm_voltage_source("V", "s", "gnd", 100.0, -100.0, 20e3, 0.5)
        b.add_inductor("L", "s", "o", 200e-6)
        b.add_capacitor("C", "o", "gnd", 2e-6)
        b.add_diode("D", "o", "r", gon, 1e-9)
        b.add_resistor("R", "r", "gnd", 20.0)
        b.add_capacitor("Cr", "r", "gnd", 5e-6)
        return b, None

    def rlc_diode():
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "s", "gnd", 10.0)
        b.add_resistor("R", "s", "a", 1.0)
        b.add_inductor("L", "a", "b", 10e-6)
        b.add_capacitor("C", "b", "gnd", 1e-6)
        b.add_diode("D", "b", "c", gon, 1e-9)
        b.add_resistor("RL", "c", "gnd", 100.0)
        return b, None

    own = [
        ("lld_g9", lambda: lld(1e-9), 200e-6, {}),
        ("lld_g12", lambda: lld(1e-12), 200e-6, {}),
        ("lld_rule0", lld, 200e-6, {"output_rtol": 0}),
        ("lld_dtout", lld, 200e-6, {"dt_out": 1e-6}),
        ("lld_dtout_odd", lld, 200e-6, {"dt_out": 0.37e-6}),
        ("lld_tend_edge", lld, 195e-6, {}),
        ("lld_rtol7", lld, 200e-6, {"output_rtol": 1e-7}),
        ("buckllk_g9", lambda: buck_llk(1e-9), 300e-6, {}),
        ("buckllk_g12", lambda: buck_llk(1e-12), 300e-6, {}),
        ("buckllk_dtout", buck_llk, 300e-6, {"dt_out": 0.5e-6}),
        ("buckllk_dt", buck_llk, 300e-6, {"dt": 0.3e-6}),
        ("rect3_g9", lambda: rect3(1e-9), 40e-3, {}),
        ("rect3_g12", lambda: rect3(1e-12), 40e-3, {}),
        ("rect3_dtout", rect3, 40e-3, {"dt_out": 1e-4}),
        ("rect1_g9", lambda: rect1(1e-9), 5e-3, {}),
        ("rect1_g12", lambda: rect1(1e-12), 5e-3, {}),
        ("rect1_dtout_odd", rect1, 5e-3, {"dt_out": 3.3e-6}),
        ("buck", buck, 200e-6, {}),
        ("buck_dcm", lambda: buck(200.0), 300e-6, {}),
        ("buck_dtout_edge", buck, 200e-6, {"dt_out": 1e-6}),   # every edge on the output grid
        ("buck_dtout_odd", buck, 200e-6, {"dt_out": 0.7e-6}),
        ("buck_tend_edge", buck, 205e-6, {}),                    # t_end at a gate edge
        ("buck_tend_mid", buck, 203.3e-6, {}),
        ("buck_rule0", buck, 200e-6, {"output_rtol": 0}),
        ("buck_rtol7", buck, 200e-6, {"output_rtol": 1e-7}),
        ("buck_dt", buck, 200e-6, {"dt": 1e-6}),
        ("buck_pulse", buck_pulse, 200e-6, {}),
        ("buck_pulse_dtout", buck_pulse, 200e-6, {"dt_out": 5e-6}),
        ("neg_tank", neg_tank, 200e-6, {}),
        ("neg_tank_dtout", neg_tank, 200e-6, {"dt_out": 0.25e-6}),
        ("hb_lc", hb_lc, 500e-6, {}),
        ("hb_lc_dtout", hb_lc, 500e-6, {"dt_out": 2.5e-6}),
        ("rlc_diode", rlc_diode, 100e-6, {}),
        ("rlc_diode_rtol7", rlc_diode, 100e-6, {"output_rtol": 1e-7}),
    ]
    for name, make, t_end, kw in own:
        def run(make=make, t_end=t_end, kw=kw):
            b, fn = make()
            return p.simulate(b, t_end, engine="dsed", switch_fn=fn, **kw)
        yield name, run
    sys.path[:0] = [str(BENCH / "tools"), str(BENCH)]
    import v1_reader
    for rel in ("switching/basic/chopper_with_rc_snubber", "switching/isolated/psfb_full_bridge_zvs",
                "switching/inverter/half_bridge_inverter_lc", "closed_loop/cl_buck_pi",
                "closed_loop/cl_buck_aggressive_pi", "closed_loop/cl_boost_pi"):
        case = v1_reader.load(BENCH / "circuits" / f"{rel}.yaml")
        # without the netlist's dt (which is a sample spacing that turns the output rule off)
        # (output_rtol 1e-7 is covered above: on these it stores up to a million rows)
        for tag, kw in (("", {}), ("_rtol6", {"output_rtol": 1e-6}), ("_dt", {"dt": case.dt})):
            yield rel.split("/")[-1] + tag, (lambda case=case, kw=kw: _ref_run(case, kw))


def _ref_run(case, kw):
    import pulsim as p

    b, sfn, obs = case.build()
    args = dict(engine="dsed", t_start=case.t_start, **kw)
    if sfn is not None:
        args["switch_fn"] = sfn
    if obs is not None:
        args["step_observer"] = obs
    x0 = None if case.uic else case._dc_start(b, sfn)
    if x0 is not None:
        args["initial_state"] = x0
    return p.simulate(b, case.t_end, **args)


if __name__ == "__main__":
    import hashlib
    import warnings

    import numpy as np

    warnings.simplefilter("ignore")
    for name, run in _situations():
        try:
            r = run()
        except Exception as ex:   # a refusal is a situation too: compared by its message
            print(name, "refused", hashlib.md5(str(ex).encode()).hexdigest())
            continue
        h = hashlib.md5()
        for a in (r.times, r.states, r.event_times):
            h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
        og = (r.diagnostics or {}).get("output_grid") or {}
        print(name, len(r.times), h.hexdigest(), og.get("n_output_g_pass", "-"),
              og.get("n_output_g_skipped", "-"), flush=True)
