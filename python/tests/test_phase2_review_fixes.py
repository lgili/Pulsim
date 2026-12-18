"""Regression guards for the adversarial review of PRs #100-#105.

30 findings survived refutation, clustering into ten defects. These
pin the ones with user-visible behaviour; the C++-only ones (the
saturable-inductor dt mismatch, the sub-step breach accounting, the
undefined shift) are pinned by their own kernel guards and by the
comments at those sites.
"""

import warnings

import numpy as np
import pytest

import pulsim as p


def _rect(vpk=400.0, kappa=100.0, cap=True):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "ac", "gnd", 0.0, vpk, 60.0)
    q = p.IdealDiodeParams()
    q.kappa = kappa
    b.add_nonlinear_diode("D", "ac", "vout", q, allow_non_passive=True)
    b.add_resistor("R", "vout", "gnd", 50.0)
    if cap:
        b.add_capacitor("C", "vout", "gnd", 100e-6)
    return b


# The 400 V / kappa 100 / 100 uF rectifier converges without a retry since the 32-halving
# backtrack; the cap-less 400 V / kappa 20 one still needs it (and aborts without it), the
# cap-less 170 V one no longer since the 32 halvings follow a failed search only.
_LEGACY = dict(vpk=400.0, kappa=20.0, cap=False)


# --- A: a Python callback's exception is not a step-size problem ---

def test_a_callback_error_is_not_retried_or_relabelled():
    """The retry caught every std::exception, which includes
    pybind11::error_already_set from the user's switch_fn — and that
    type's constructor CLEARS the Python error indicator, so a
    KeyboardInterrupt was swallowed and the run continued. A
    deterministic error was re-invoked up to 126 times and surfaced
    stripped of its type."""
    calls = {"n": 0}

    class Boom(RuntimeError):
        pass

    def exploding_switch(t):
        calls["n"] += 1
        if calls["n"] > 3:
            raise Boom("from the user's switch_fn")
        return p.SwitchStateMask(0)

    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 12.0)
    b.add_resistor("R", "vin", "vout", 1.0)
    b.add_capacitor("C", "vout", "gnd", 1e-6)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Boom):        # the ORIGINAL type, intact
            p.simulate(b, t_end=1e-4, dt=1e-6,
                        switch_fn=exploding_switch)
    # And it was not re-invoked a hundred more times looking for a
    # smaller step that could never help.
    assert calls["n"] < 20, calls["n"]


# --- F/G/L: the detectors have to be able to speak -----------------

def test_the_retry_says_it_happened():
    """The one new diagnostic that was recorded and never surfaced.
    Its own documentation says the user is entitled to know."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # The restart-less step is the trigger (the release rule converges this
        # rectifier without a retry): pinned legacy.
        res = p.simulate(_rect(**_LEGACY), t_end=1.7e-2, dt=2e-4,
                          enable_nonlinear_refresh=True, discontinuity_restart=False)
    assert len(res.dt_retries) >= 1
    hits = [w for w in caught if "re-taken at a smaller step"
            in str(w.message)]
    assert len(hits) == 1
    assert "dt_retries" in str(hits[0].message)


@pytest.mark.parametrize("rule, msg", [
    (False, "largest voltage"),                  # restart-less (2.1.0's default, named): the stored kV row
    (None, r"'S' cut the .* current of 'L'"),    # the release default (restart rule): the cut is named (F-Z-8)
])
def test_the_voltage_check_survives_warnings_as_errors(rule, msg):
    """The detector sat inside `except Exception: pass`, so under
    -W error its own warning became an exception and was swallowed —
    no warning AND no attribute. The user who asked for warnings to
    be fatal is the last one who should be spared this."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("L", "vin", "sw", 1e-3)
    b.add_switch("S", "sw", "gnd", 1e3, 1e-12)

    def sw(t, T=1e-4):
        m = p.SwitchStateMask(1)
        m.set(0, (t % T) < 0.5 * T)
        return m

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match=msg):
            p.simulate(b, t_end=1e-3, dt=1e-8, switch_fn=sw, discontinuity_restart=rule)


def test_the_voltage_factor_is_reachable():
    """The bound is a judgement, so it has to be tunable from the
    entry point users actually call — not only from the binding."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("L", "vin", "sw", 1e-3)
    b.add_switch("S", "sw", "gnd", 1e3, 1e-12)

    def sw(t, T=1e-4):
        m = p.SwitchStateMask(1)
        m.set(0, (t % T) < 0.5 * T)
        return m

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p.simulate(b, t_end=1e-3, dt=1e-8, switch_fn=sw,
                    voltage_sanity_factor=1e9)
    assert [w for w in caught
            if "largest voltage" in str(w.message)] == []
    # F-Z-15 (integration e2d82ed5): under the restart rule the cut is judged by
    # |lambda|/dt = 2.4e-3 V*s / 1e-8 s = 2.4e5 V = 5000 x 48 V < 1e9 x 48 V, so
    # the factor silences the voltage check too; the release's impulse-energy
    # warning still reports the cut (10 cuts, 0.0288 J against 0.00288 J stored)
    assert not any("cut the" in str(w.message) and "'L'" in str(w.message)
                   and "instantaneous current cut" not in str(w.message) for w in caught)
    assert sum("instantaneous current cut(s) of 'L'" in str(w.message) for w in caught) == 1


# --- D: a dependent source defeats the bound -----------------------

def test_an_op_amp_circuit_is_not_falsely_accused():
    """`add_op_amp_ideal` is a VCVS at gain 1e5. Its output is a
    function of the circuit, so the bound built from independent
    sources alone would be ~1e5 times too small and every op-amp
    circuit would trip. The check declines to have an opinion
    instead."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 1.0)
    b.add_resistor("R1", "vin", "vm", 1e3)
    b.add_resistor("Rf", "vm", "vout", 100e3)
    b.add_vcvs("A1", "vout", "gnd", "gnd", "vm", 1e5)
    b.add_resistor("Rl", "vout", "gnd", 10e3)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=1e-4, dt=1e-7)
    assert [w for w in caught
            if "largest voltage" in str(w.message)] == []
    assert getattr(res, "_implausible_voltage", None) is None
    assert np.isfinite(np.asarray(res.states)).all()


# --- J: the wreckage gets the same handles as the survivors --------

def test_the_partial_trace_can_resolve_names():
    """`e.partial` is a fresh pybind object with none of simulate()'s
    side-table attributes, so every name-based accessor failed with a
    message telling the user to do what they had already done."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.SimulationAborted) as exc:
            # The restart-less step's Newton failure is the trigger (the release
            # rule converges): pinned legacy.
            p.simulate(_rect(**_LEGACY), t_end=1.7e-2, dt=2e-4,
                        enable_nonlinear_refresh=True,
                        max_dt_halvings=0, discontinuity_restart=False)
    partial = exc.value.partial
    v = np.asarray(partial.v("vout"))
    assert len(v) == partial.num_steps()
    assert np.isfinite(v).all()


# Forward converter with no reset winding (benchmarks forward_converter.yaml, DIAG8 row 45):
# each turn-off drives the full primary current (3.56 A) through SW's g_off = 1e-6 S, a 3.6 MV
# spike decaying in L_m g_off = 2e-10 s. Measured 2026-12-18 over 2 ms against the run's own
# energy balance: pwl voltages converge at every dt, but at T/200 and T/1000 the rectifier's
# 1.12 W is booked to SW (total right, 8.176 W) and at T/5000 2.17 W of 8.18 W is missing;
# trbdf2 closes the balance to 1e-3 W. The implausible-voltage warning does not fire at T/200;
# the impulse-energy warning fires at every dt, so it carries the losses sentence (pwl only).
# synchronous_flyback (control): its cuts jump one node, and pwl books S_pri as dsed and
# trbdf2 do over 2 ms (0.0081901 / 0.0081909 / 0.008171 J): the cut is named, no sentence.
@pytest.mark.parametrize("circuit,engine,said", [("forward_converter", "pwl", True),
                                                 ("forward_converter", "trbdf2", False),
                                                 ("synchronous_flyback", "pwl", False)])
def test_an_unreset_forward_converter_warns_that_pwl_losses_are_not_reliable(circuit, engine,
                                                                             said):
    import sys
    from pathlib import Path
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench), str(bench / "tools")]
    import v1_reader
    case = v1_reader.load(bench / f"circuits/switching/isolated/{circuit}.yaml")
    b, sfn, _ = case.build()
    kw = dict(dt=20e-6 / 200) if engine == "pwl" else {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        p.simulate(b, 3 * 20e-6, switch_fn=sfn, engine=engine, **kw)
    msgs = [str(w.message) for w in rec]
    if engine == "pwl":
        (m,) = [x for x in msgs if "instantaneous current cut" in x]
    if said:
        assert "Device losses of such a run are not reliable on pwl" in m
        assert "engine='trbdf2'" in m and "'SW'" in m
    assert said == any("Device losses of such a run" in x for x in msgs)
