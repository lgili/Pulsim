"""dsed: the C++ chatter give-up reaches Python typed, and a resume keeps its count.

No circuit reaches the chatter guard (33 re-fires of one diode with no resolvable time
advance) deterministically any more: the 500 MHz rectifier that did is a real ring, each
fire 1 ns after the last. Here the guard's no-advance floor is raised to 2 ns
(``_dsed_dispatch.CHATTER_FLOOR``, the test knob core/tests uses), so that rectifier's
fires count as no advance: the run stops at the 33rd fire in a row, through the C++
``ConvergenceFailure`` and the translator (bindings.cpp), as ``pulsim.ConvergenceError``
with ``kind`` / ``device`` / ``t_failed``. The burst count travels in the snapshot: a run
resumed mid-burst stops at the same fire as the run in one piece.
"""
import pytest

import pulsim as p
import pulsim._dsed_dispatch as D


def _rectifier_500mhz():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "s", "gnd", 0.0, 10.0, 5e8, 0.0)
    b.add_diode("D1", "s", "o", 1e3, 1e-9, 0.0)
    b.add_resistor("R", "o", "gnd", 1e3)
    b.add_capacitor("C", "o", "gnd", 1e-15)
    return b


def _refusal(**kw):
    with pytest.raises(p.ConvergenceError) as ei:
        p.simulate(_rectifier_500mhz(), engine="dsed", **kw)
    return ei.value


def test_a_chattering_diode_is_refused_typed_and_a_resume_keeps_the_burst(monkeypatch):
    monkeypatch.setattr(D, "CHATTER_FLOOR", 2e-9)
    e = _refusal(t_end=1e-6)
    assert e.kind == "chatter"
    assert e.device.startswith("D1")
    assert f"{e.device} is chattering at t = " in str(e)
    assert "commutated 32 times in a row with no time advance" in str(e)
    # one fire per ns (0.999, 2.0, 2.999 ns, ...): the 33rd in a row at 33.0 ns (a guard
    # that never counts runs to 1 us); bound: three fires either side
    assert 30e-9 < e.t_failed < 36e-9, e.t_failed
    # resumed after 10 of the fires: the count goes on from the snapshot, the same instant
    # (a resume that restarted it would stop 10 fires, 10 ns, later)
    a = p.simulate(_rectifier_500mhz(), t_end=10.3e-9, engine="dsed")
    e2 = _refusal(t_end=1e-6, resume_from=a.final_snapshot)
    assert e2.kind == "chatter" and e2.device == e.device
    assert abs(e2.t_failed - e.t_failed) <= 2e-10, (e2.t_failed, e.t_failed)


def test_the_default_floor_does_not_refuse_that_ring():
    # the knob's default: the same circuit is never the chatter give-up (a real ring;
    # its end-of-run law check is test_convergence_failure_typed.py's business)
    assert D.CHATTER_FLOOR is None
    try:
        p.simulate(_rectifier_500mhz(), t_end=1e-7, engine="dsed")
    except p.ConvergenceError as e:
        raise AssertionError(f"refused as {e.kind}: {e}") from e
    except p._pulsim.DiodeModeInconsistentError:
        pass


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 0.0, -1e-9,
                                 "1e-9", True, 1e300, 2e-8])
def test_a_floor_that_is_no_finite_positive_time_is_refused_by_name(monkeypatch, bad):
    # NaN used to read as the default and inf refused the real ring above as chatter:
    # the knob takes a finite time > 0 or None. A string gave a raw TypeError, True read
    # as 1 s, and a floor above the run's length (1e300, or 2e-8 s on this 1e-8 s run)
    # refuses every ring as infinity does: all refused by the option's name.
    monkeypatch.setattr(D, "CHATTER_FLOOR", bad)
    with pytest.raises(p.OptionsError) as ei:
        p.simulate(_rectifier_500mhz(), t_end=1e-8, engine="dsed")
    assert ei.value.option == "chatter_floor"
    assert "chatter_floor must be a finite time > 0" in str(ei.value)
