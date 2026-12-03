"""A probe never changes another probe's reading (in-loop recorders, fixed
engine).

Property: for every probe kind the recorder supports, adding that probe to a
recorder leaves every other probe of the recorder bit for bit what it was —
the kept rows and their times, the event rows, every window and period
statistic — and leaves the run's stored arrays untouched. Each probe is a
column of its own over the rows the engine hands the feed, so no summation
order is shared between probes and the bound is equality.

Checked on the C_oss buck of ``test_release_findings_de.py`` (a turn-off at
28 us whose restart step is cut at the diode clamp) and on a plain buck,
with the release's fixed-engine options passed explicitly and with today's
defaults.

Known exception (strict xfail below): a STATEFUL device's own current —
a nonlinear capacitor, a Lauritzen diode — is read from the committed
histories and has no value inside a step, so a feed holding one takes the
restart rule's steps whole instead of line by line, and every other probe
of the run's recorders (one feed) loses its lines: on the C_oss buck the
source's charge over the turn-off window moves by -8.18e-7 C at dt = 1e-7
(rule, no split; -7.83e-7 with the split, -1.69e-7 at 2.5e-8), and with the
split the recorder keeps two rows and three event rows fewer. The fix needs the engine to give
the stateful devices' currents at the line points as it does the linear
capacitors' (StepLines::c_*); see docs/known-limitations.md.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).resolve().parent))

_RULE = dict(discontinuity_restart=True, enable_substep_state_correction=True,
             control_tick="state", device_path="interface")
_OPTS = {"release": _RULE,
         "release_no_split": dict(_RULE, enable_substep_state_correction=False),
         "defaults": {}}


def _coss():
    from test_loss_port_seams import _stateful_with_loss
    b, fn = _stateful_with_loss(True, True)
    base = ["i(Vin)", "v(sw)", "v(vin,sw)", "i(L)", "i(RL)", "p(RL)", "v(out)*i(L)"]
    extra = ["v(out)", "v(sw,out)", "i(C)", "i(S)", "p(S)", "i(D)", "p(D)",
             "i(Vamb)", "i(Rth)", "v(vin)*i(Vin)"]
    return b, fn, 4e-5, 1e-7, [(2.7e-5, 3.2e-5), (1.9e-5, 2.5e-5)], base, extra


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 24.0)
    b.add_switch("S1", "in", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    b.add_current_source("Ik", "out", "gnd", -0.1)
    b.add_sine_current_source("Is", "out", "gnd", 0.0, 0.05, 3e3)
    b.add_resistor("Rx", "out", "x", 50.0)
    b.add_shockley_diode("Dx", "x", "gnd")
    fn = p.make_pwm_switch_fn(20e3, 0.4, b.switch_index_of("S1"), b.graph.num_switches)
    base = ["i(V)", "v(sw)", "i(L)", "v(out)", "p(R)", "v(in)*i(V)"]
    extra = ["v(in,sw)", "i(S1)", "p(S1)", "i(D1)", "i(C)", "p(C)", "i(R)",
             "i(Ik)", "i(Is)", "v(out)*i(Is)", "i(Dx)", "p(Dx)", "i(Rx)"]
    return b, fn, 4e-4, 1e-6, [(1.03e-4, 1.97e-4), (2.0e-4, 3.0e-4)], base, extra


_CIRCUITS = {"coss": _coss, "buck": _buck}


def _run(fac, opts, probes, own=False):
    """`own`: the last probe in a second recorder of the same run."""
    b, fn, t_end, dt, windows, _, _ = fac()
    recs = [p.Recorder("r", probes[:-1] if own else probes, windows=windows,
                       period=t_end / 4)]
    if own:
        recs.append(p.Recorder("own", probes[-1:], windows=windows))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end, switch_fn=fn, engine="pwl", dt=dt, **opts,
                         recorders=recs)
    assert res.recorder_feed["mode"] == "in-loop", res.recorder_feed
    return res


def _assert_same(a, b, probes):
    """Recording b's columns `probes` are recording a's, bit for bit."""
    ra, rb = a.recorded["r"], b.recorded["r"]
    np.testing.assert_array_equal(ra.times, rb.times)
    np.testing.assert_array_equal(ra.event_t, rb.event_t)
    np.testing.assert_array_equal(ra.event_t_right, rb.event_t_right)
    for q in probes:
        np.testing.assert_array_equal(ra.values[q], rb.values[q], err_msg=q)
        np.testing.assert_array_equal(ra.event_left[q], rb.event_left[q], err_msg=q)
        np.testing.assert_array_equal(ra.event_right[q], rb.event_right[q], err_msg=q)
        for f in ("integral", "avg", "rms", "min", "t_min", "max", "t_max"):
            np.testing.assert_array_equal(ra.windows[q][f], rb.windows[q][f], err_msg=(q, f))
            np.testing.assert_array_equal(ra.periods[q][f], rb.periods[q][f], err_msg=(q, f))
    # the probe never reaches the run itself
    np.testing.assert_array_equal(np.asarray(a.times), np.asarray(b.times))
    np.testing.assert_array_equal(np.asarray(a.states), np.asarray(b.states))


_BASE = {}


def _base(circ, opt):
    key = (circ, opt)
    if key not in _BASE:
        fac = _CIRCUITS[circ]
        _BASE[key] = _run(fac, _OPTS[opt], fac()[5])
    return _BASE[key]


@pytest.mark.parametrize("opt", sorted(_OPTS))
@pytest.mark.parametrize("circ", sorted(_CIRCUITS))
def test_an_added_probe_leaves_the_others_bit_identical(circ, opt):
    fac = _CIRCUITS[circ]
    base = fac()[5]
    a = _base(circ, opt)
    if opt != "defaults":
        assert a.n_restart_steps > 0     # the restart steps' lines are exercised
        assert a.recorder_feed["n_jumps"] > 0
    for q in fac()[6]:
        b = _run(fac, _OPTS[opt], base + [q])
        _assert_same(a, b, base)
        _assert_same(a, _run(fac, _OPTS[opt], base + [q], own=True), base)
        # and the other order: the added probe first
        c = _run(fac, _OPTS[opt], [q] + base)
        _assert_same(a, c, base)


@pytest.mark.parametrize("opt", ["defaults"])
def test_a_stateful_probe_leaves_the_others_bit_identical_without_restart_steps(opt):
    a = _base("coss", opt)
    b = _run(_coss, _OPTS[opt], _coss()[5] + ["i(Coss)", "p(Coss)"])
    _assert_same(a, b, _coss()[5])


@pytest.mark.xfail(strict=True, reason="a stateful device's reading has no value inside a "
                   "step: its feed takes restart steps whole and the others lose their lines")
@pytest.mark.parametrize("opt", ["release", "release_no_split"])
@pytest.mark.parametrize("where", ["same_recorder", "own_recorder"])
def test_a_stateful_probe_leaves_the_others_bit_identical(opt, where):
    a = _base("coss", opt)
    b = _run(_coss, _OPTS[opt], _coss()[5] + ["i(Coss)"], where == "own_recorder")
    _assert_same(a, b, _coss()[5])
