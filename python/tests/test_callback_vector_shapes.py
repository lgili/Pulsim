"""A user callback whose vector has the wrong length or is not numbers is refused by
name, on every engine and entry point; 3.1.0 crashed (SIGSEGV) on an empty b_extra_fn
vector, read past a short one and ignored a long one.

Each bad call runs in a subprocess: a crash must show as a failed test, not kill the
run. The child prints the error's type and message; the test asserts the return code
is not a signal, the type, and that the message names the callable."""

import json
import os
import re
import subprocess
import sys
import textwrap

import pytest

_CHILD = textwrap.dedent('''
    import json, sys
    import numpy as np
    import pulsim as p
    entry, shape = sys.argv[1], sys.argv[2]
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "o", 1e3)
    b.add_capacitor("C", "o", "gnd", 1e-6, 0.0)
    n = len(b.state_var_names())
    bad = {"empty": [], "short": [0.0], "long": [0.0] * (n + 7), "none": None,
           "float": 1.0, "text": ["a"] * n, "column": np.zeros((n, 1)),
           "nan": [0.0] * (n - 1) + [float("nan")], "inf": [float("inf")] * n}[shape]
    # right until 3 us, then bad: the error must come from the first wrong call
    def fn(t):
        return [0.0] * n if t < 3e-6 else bad
    try:
        if entry in ("pwl", "trbdf2", "auto"):
            kw = {"dt": 1e-6} if entry == "pwl" else {}
            p.simulate(b, 1e-5, engine=entry, b_extra_fn=fn, **kw)
        elif entry == "simulation":
            sim = p.Simulation(b.build(), p.RunOptions(t_end=1e-5, dt=1e-6, engine="pwl"))
            sim.set_source_term(fn)
            sim.run()
        elif entry == "bdf1":
            opts = p._pulsim.SimulationOptions(t_start=0.0, t_end=1e-5, dt=1e-6)
            p._pulsim.run_transient_bdf1(b, opts, lambda t: p.SwitchStateMask(0), fn)
        elif entry == "ac_sweep":
            from pulsim.ac_analysis import run_ac_sweep
            run_ac_sweep(b, freqs=[1e5], excite_fn=lambda t, e, f: fn(t), output_idx=1,
                         dt=1e-6, cycles_per_point=1, settling_cycles=1, verbose=False)
        print(json.dumps(["returned", ""]))
    except Exception as e:
        # ValueError or a subclass (OptionsError): the type the caller catches
        print(json.dumps(["ValueError" if isinstance(e, ValueError) else type(e).__name__,
                          str(e)]))
''')

_NAME = {"ac_sweep": "excite_fn"}


# "column": an (n, 1) array is not a vector on any entry (the control-graph merge and
# run_ac_sweep refused it, the engines took it); "nan" / "inf": pwl returned an all-NaN
# run and trbdf2 called the circuit singular.
@pytest.mark.parametrize("shape", ["empty", "short", "long", "none", "float", "text",
                                   "column", "nan", "inf"])
@pytest.mark.parametrize("entry", ["pwl", "trbdf2", "auto", "simulation", "bdf1",
                                   "ac_sweep"])
def test_a_bad_b_extra_vector_is_refused_by_name(entry, shape):
    r = subprocess.run([sys.executable, "-c", _CHILD, entry, shape], env=dict(os.environ),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])   # < 0: killed by a signal
    kind, msg = json.loads(r.stdout.strip().splitlines()[-1])
    assert kind == "ValueError", (kind, msg)
    assert _NAME.get(entry, "b_extra_fn") in msg, msg
    if shape in ("empty", "short", "long", "nan", "inf"):
        # the first wrong call (fn turns bad at 3 us; trbdf2's grid is not on 1 us)
        t = float(re.search(r"at t = ([0-9.e+-]+) s", msg).group(1))
        assert 3e-6 <= t < 4e-6, msg


def test_a_c_block_part_of_the_wrong_length_is_refused_by_name():
    """The control-graph path sums b_extra_fn with the graph's parts in numpy: a short
    vector used to broadcast over the sum."""
    import pulsim as p
    from pulsim._control_plan import ControlPlan

    plan = ControlPlan()
    plan.b_extra_fn = lambda t: [0.0, 0.0, 0.0]
    total = plan.merge_b_extra(lambda t: [1.0])
    with pytest.raises(ValueError, match="b_extra_fn returned"):
        total(0.0)
    total = plan.merge_b_extra(lambda t: None)
    with pytest.raises(ValueError, match="b_extra_fn returned NoneType"):
        total(0.0)
    assert p is not None


_SWITCH_CHILD = textwrap.dedent('''
    import json, sys
    import pulsim as p
    engine, shape = sys.argv[1], sys.argv[2]
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "o", 1e3)
    b.add_switch("S", "o", "m", 1e-3, 1e6)
    b.add_resistor("R2", "m", "gnd", 1e3)
    bad = {"none": None, "list": [1], "float": 1.0, "wide": p.SwitchStateMask(5)}[shape]
    kw = {"dt": 1e-6} if engine == "pwl" else {}
    try:
        p.simulate(b, 1e-5, engine=engine, switch_fn=lambda t: bad, **kw)
        print(json.dumps(["returned", ""]))
    except Exception as e:
        # ValueError or a subclass (OptionsError): the type the caller catches
        print(json.dumps(["ValueError" if isinstance(e, ValueError) else type(e).__name__,
                          str(e)]))
''')


@pytest.mark.parametrize("shape", ["none", "list", "float", "wide"])
@pytest.mark.parametrize("engine", ["pwl", "trbdf2", "auto"])
def test_a_switch_fn_that_returns_no_mask_of_the_circuit_width_is_refused_by_name(engine,
                                                                                    shape):
    r = subprocess.run([sys.executable, "-c", _SWITCH_CHILD, engine, shape],
                       env=dict(os.environ), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    kind, msg = json.loads(r.stdout.strip().splitlines()[-1])
    assert kind == "ValueError", (kind, msg)
    assert "switch_fn" in msg, msg
