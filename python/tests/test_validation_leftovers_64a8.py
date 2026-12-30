"""Round 64a-8, item 5: the validation leftovers of round 7.

* every switch-function factory that takes a frequency refuses one that is <= 0 or not finite
  (two did; the others built a flat or NaN-edged schedule without a word), and a phase, dead
  time or modulation index that is no number;
* a PwmGenerator block with a negative or non-finite frequency is refused when the graph is
  built (0 stays its "no carrier");
* the Simulation object refuses a dt longer than the run as simulate() does, and a
  run_until(t) that stops inside a step continues from the grid point it reached (it
  relabelled that state as t: every later row late by the remainder, silently).
"""
import math
import warnings

import numpy as np
import pytest

import pulsim as p

LEGS = p.ThreePhaseLegIndices(0, 1, 2, 3, 4, 5)
FACTORIES = {
    "pwm": lambda f: p.make_pwm_switch_fn(f, 0.5, 0, 1, 0.0),
    "dead_time_pair": lambda f: p.make_dead_time_pwm_pair_fn(f, 0.5, 0, 1, 2, 1e-7),
    "spwm_carrier": lambda f: p.make_spwm_pair_fn(f, 50.0, 0.8, 0, 1, 2, 1e-7),
    "phase_shift_full_bridge": lambda f: p.make_phase_shift_full_bridge_fn(f, 1.0, 0, 1, 2, 3, 4, 1e-7),
    "three_phase_carrier": lambda f: p.make_three_phase_spwm_fn(f, 50.0, 0.8, LEGS, 6, 1e-7),
}


@pytest.mark.parametrize("factory", list(FACTORIES))
@pytest.mark.parametrize("bad", [0.0, -1e3, math.nan, math.inf], ids=["zero", "negative", "nan", "inf"])
def test_every_switch_function_factory_refuses_a_frequency_that_cannot_switch(factory, bad):
    with pytest.raises(p.OptionsError, match="finite number > 0") as e:
        FACTORIES[factory](bad)
    assert isinstance(e.value, ValueError)
    FACTORIES[factory](2e4)   # the control: the same call with a real frequency builds


@pytest.mark.parametrize("make", [
    lambda f: p.make_spwm_pair_fn(1e4, f, 0.8, 0, 1, 2, 1e-7),
    lambda f: p.make_three_phase_spwm_fn(1e4, f, 0.8, LEGS, 6, 1e-7),
], ids=["spwm", "three_phase"])
def test_a_modulation_frequency_must_be_a_number_and_may_be_zero_or_negative(make):
    """0 Hz is a DC reference and a negative frequency the reversed sequence: both built before
    and still do. NaN / inf made a reference of NaN (no switching, without a word)."""
    for bad in (math.nan, math.inf):
        with pytest.raises(p.OptionsError, match="modulation_frequency = .* is not a finite number"):
            make(bad)
    for ok in (0.0, -50.0, 50.0):
        make(ok)


@pytest.mark.parametrize("call", [
    lambda: p.make_pwm_switch_fn(1e4, 0.5, 0, 1, math.nan),
    lambda: p.make_dead_time_pwm_pair_fn(1e4, 0.5, 0, 1, 2, math.nan),
    lambda: p.make_spwm_pair_fn(1e4, 50.0, math.nan, 0, 1, 2, 1e-7),
    lambda: p.make_phase_shift_full_bridge_fn(1e4, math.inf, 0, 1, 2, 3, 4, 1e-7),
    lambda: p.make_three_phase_spwm_fn(1e4, 50.0, 0.8, LEGS, 6, math.nan),
], ids=["pwm_phase", "pair_dead_time", "spwm_index", "psfb_phase_shift", "three_phase_dead_time"])
def test_a_phase_dead_time_or_index_that_is_no_number_is_refused(call):
    with pytest.raises(p.OptionsError, match="is not a finite number"):
        call()


def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_resistor("R", "a", "b", 1e3)
    b.add_capacitor("C", "b", "gnd", 1e-6, 0.0)
    return b


@pytest.mark.parametrize("bad", [-1e3, math.nan, math.inf])   # (0 is "no carrier": 0 out, pinned)
def test_a_pwm_generator_block_with_such_a_frequency_is_refused_at_build(bad):
    ch = p.MixedDomainBlockChain()
    ch.add("pwm", p.PwmGenerator(frequency=bad), inputs=dict(duty=0.5, t="time"), output="g")
    with pytest.raises(p.ControlGraphBuildError, match="block 'pwm': PwmGenerator frequency"):
        ch.make_step_observer(_rc(), dt=1e-6)
    ok = p.MixedDomainBlockChain()
    ok.add("pwm", p.PwmGenerator(frequency=1e4), inputs=dict(duty=0.5, t="time"), output="g")
    ok.make_step_observer(_rc(), dt=1e-6)


def test_the_simulation_object_refuses_a_dt_longer_than_the_run():
    """simulate() refused it (round 7); the object returned the start row alone."""
    s = p.Simulation(_rc().build(), p.RunOptions(t_end=1e-3, dt=2e-3, engine="pwl"))
    with pytest.raises(p.OptionsError, match="dt = 0.002 s is longer than the run"):
        s.run()
    # the variable-step engines take dt as a ceiling for the step: the run reaches t_end
    r = p.simulate(_rc(), 1e-3, engine="trbdf2", dt=2e-3)
    assert r.times[-1] == pytest.approx(1e-3, rel=1e-12)
    assert np.asarray(r.v("b"))[-1] == pytest.approx(10 * (1 - math.exp(-1.0)), rel=1e-3)


def test_run_until_inside_a_step_continues_from_the_grid_point_reached():
    """dt 0.1 ms, run_until(2.55 ms): the engine stops on 2.5 ms. The next call started at
    2.55 ms from that state (v = 9.7982 V at "3.95 ms" where the uninterrupted run and the
    closed form have it at 3.9 ms). Oracle: the uninterrupted run, row for row."""
    opt = lambda: p.RunOptions(t_end=5e-3, dt=1e-4, engine="pwl")   # noqa: E731
    full = p.Simulation(_rc().build(), opt()).run()
    s = p.Simulation(_rc().build(), opt())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = [s.run_until(2e-3), s.run_until(2.55e-3), s.run_until(2.58e-3), s.run_until(5e-3)]
    assert [len(r.times) for r in parts] == [21, 6, 1, 26]
    ts = np.concatenate([np.asarray(parts[0].times)] + [np.asarray(r.times)[1:] for r in parts[1:]])
    xs = np.vstack([np.asarray(parts[0].states)] + [np.asarray(r.states)[1:] for r in parts[1:]])
    assert np.array_equal(ts, np.asarray(full.times))
    assert np.array_equal(xs, np.asarray(full.states))


# ---- the readers past the last row (review 2026-12-29a7, LOW) --------------------------------

@pytest.fixture(scope="module")
def off_grid():
    """t_end 0.1 s at dt 3 us: the run stops on its last grid point, 0.099999 s."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_resistor("R", "a", "k", 1e3)
    b.add_capacitor("C", "k", "gnd", 1e-6, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, 0.1, engine="pwl", dt=3e-6)


def _past(w):
    return [x for x in w if "past the last row" in str(x.message)]


def test_minmax_tells_a_window_end_past_the_last_row_once(off_grid):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lo, hi = off_grid.minmax("v(k)", 0.05, 0.1)
    assert len(_past(w)) == 1   # it warned twice: once for min, once for max
    assert lo == pytest.approx(10.0, rel=1e-9) and hi == pytest.approx(10.0, rel=1e-9)


def test_at_past_the_last_row_follows_the_window_rule(off_grid):
    last = float(off_grid.times[-1])
    v_last = off_grid.at("v(k)", last)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert off_grid.at("v(k)", last + 3e-15) == v_last     # the grid band: that row, silently
        assert not _past(w)
        assert off_grid.at("v(k)", 0.1) == v_last              # inside one step: read there, told
        assert len(_past(w)) == 1
    with pytest.raises(ValueError, match="inside"):            # a step past: refused as before
        off_grid.at("v(k)", 0.2)
