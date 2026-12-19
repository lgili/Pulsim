"""Time-weighted statistics (`pulsim.stats`).

Every analytic case below uses a deliberately NON-uniform grid --
samples clustered the way a variable-step engine clusters them
around an event -- on which `y.mean()` is far from the truth. The
helpers integrate the piecewise-linear waveform through the samples
exactly, so on piecewise-linear signals (ramps, triangles, steps
with a repeated event timestamp) they must be exact to rounding.
"""

import math
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim.stats import time_window


def _clustered(n_dense=2000, n_sparse=10, split=0.01, t_end=1.0):
    """`n_dense` samples in [0, split), `n_sparse` across the rest."""
    return np.concatenate((np.linspace(0.0, split, n_dense, endpoint=False),
                           np.linspace(split, t_end, n_sparse)))


# --------------------------------------------------------------------------
# Analytic answers on clustered grids
# --------------------------------------------------------------------------

def test_ramp_on_a_clustered_grid_is_exact_where_mean_is_not():
    t = _clustered()
    y = t.copy()                     # y = t on [0, 1]
    assert abs(y.mean() - 0.5) > 0.4                 # the trap: ~0.01
    assert p.time_average(t, y) == pytest.approx(0.5, abs=1e-14)
    assert p.time_rms(t, y) == pytest.approx(1.0 / math.sqrt(3.0), abs=1e-14)


def test_triangle_rms_is_exact_for_the_piecewise_linear_waveform():
    # Triangle 0 -> 1 -> 0 -> -1 -> 0 over one period, its corners on
    # samples, with the rising edge sampled 500x more densely.
    seg = [np.linspace(0.0, 0.25, 1000, endpoint=False),
           np.linspace(0.25, 0.75, 3, endpoint=False),
           np.linspace(0.75, 1.0, 2)]
    t = np.concatenate(seg)
    y = np.interp(t, [0.0, 0.25, 0.75, 1.0], [0.0, 1.0, -1.0, 0.0])
    assert abs(y.mean()) > 0.3
    assert p.time_average(t, y) == pytest.approx(0.0, abs=1e-14)
    assert p.time_rms(t, y) == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-13)


def test_step_with_a_repeated_event_timestamp():
    # The engines record an event instant twice, once per side of the
    # jump. y = 1 on [0, 0.3), 0 on [0.3, 1]; the "on" interval is
    # sampled 1000x, the "off" interval 5x.
    t_on = np.linspace(0.0, 0.3, 1001)
    t_off = np.linspace(0.3, 1.0, 5)
    t = np.concatenate((t_on, t_off))            # 0.3 appears twice
    y = np.concatenate((np.ones_like(t_on), np.zeros_like(t_off)))
    assert np.count_nonzero(np.diff(t) == 0.0) == 1
    assert y.mean() > 0.99
    assert p.time_average(t, y) == pytest.approx(0.3, abs=1e-14)
    assert p.time_rms(t, y) == pytest.approx(math.sqrt(0.3), abs=1e-14)
    # A window that starts or ends ON the repeated instant takes the
    # side of the jump that lies inside the window.
    assert p.time_average(t, y, t_from=0.3) == pytest.approx(0.0, abs=1e-15)
    assert p.time_average(t, y, t_to=0.3) == pytest.approx(1.0, abs=1e-15)


def test_window_edges_between_samples_are_interpolated():
    t = np.array([0.0, 0.37, 0.81, 1.0])
    y = 2.0 * t + 1.0
    # Mean of 2t+1 over [0.1, 0.9] is 2*0.5+1 = 2; neither edge is a
    # sample.
    assert p.time_average(t, y, 0.1, 0.9) == pytest.approx(2.0, abs=1e-14)
    # A window inside a single interval.
    assert p.time_average(t, y, 0.4, 0.5) == pytest.approx(1.9, abs=1e-14)
    tw, yw = time_window(t, y, 0.1, 0.9)
    assert tw[0] == 0.1 and tw[-1] == 0.9
    assert yw[0] == pytest.approx(1.2) and yw[-1] == pytest.approx(2.8)
    np.testing.assert_array_equal(tw[1:-1], [0.37, 0.81])


def test_sine_on_a_random_clustered_grid():
    rng = np.random.default_rng(1234)
    f = 50.0
    # Two periods; 90 % of the samples crammed into the first 2 ms
    # (positive half-wave) -- the sample mean is badly biased.
    t = np.unique(np.concatenate((rng.uniform(0.0, 2e-3, 9000),
                                  rng.uniform(2e-3, 0.04, 1000),
                                  [0.0, 0.04])))
    y = 3.0 + 2.0 * np.sin(2 * np.pi * f * t)
    assert abs(y.mean() - 3.0) > 0.5
    assert p.time_average(t, y) == pytest.approx(3.0, abs=1e-4)
    # Not exact: a sine is not piecewise linear. The sparse stretch has
    # ~38 us between samples; the chord error on y**2 is ~1e-5.
    assert p.time_rms(t, y) == pytest.approx(math.sqrt(9.0 + 2.0), rel=1e-4)


def test_uniform_grid_matches_trapezoid_and_is_close_to_mean():
    t = np.linspace(0.0, 1e-3, 10001)
    y = np.sin(2 * np.pi * 3e3 * t) ** 2
    ta = p.time_average(t, y)
    assert ta == pytest.approx(np.trapezoid(y, t) / 1e-3, rel=1e-12)
    assert ta == pytest.approx(y.mean(), rel=1e-3)


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kw, msg", [
    (dict(t_from=0.5, t_to=0.5), "empty time window"),
    (dict(t_from=0.7, t_to=0.2), "empty time window"),
    (dict(t_from=-0.1), "outside the simulated span"),
    (dict(t_to=1.5), "outside the simulated span"),
    (dict(t_from=float("nan")), "finite"),
])
def test_bad_windows_raise(kw, msg):
    t = np.linspace(0.0, 1.0, 11)
    with pytest.raises(ValueError, match=msg):
        p.time_average(t, t, **kw)
    with pytest.raises(ValueError, match=msg):
        p.time_rms(t, t, **kw)


def test_a_window_ending_an_ulp_past_the_last_sample_ends_at_it():
    """pwl with t_end=0.1 stores its last sample at 0.09999999999999999 (1 ulp short): a
    window ending at 0.1 is clamped to that sample (within 4 ulp), on arrays and on a
    result; one ending clearly past the run is still refused (control)."""
    t = np.linspace(0.0, 0.1, 101)
    t[-1] = np.nextafter(0.1, 0.0)
    y = np.sin(40.0 * t)
    assert p.time_average(t, y, 0.05, 0.1) == p.time_average(t, y, 0.05, t[-1])
    assert time_window(t, y, 0.05, 0.1)[0][-1] == t[-1]
    with pytest.raises(ValueError, match="empty time window"):   # clamped to zero width
        p.time_average(t, y, t[-1], 0.1)
    for past in (t[-1] + 5 * np.spacing(t[-1]), 0.1 + 1e-9):
        with pytest.raises(ValueError, match="outside the simulated span"):
            p.time_average(t, y, 0.05, past)
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "o", 1.0)
    b.add_capacitor("C", "o", "gnd", 1e-2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, 0.1, engine="pwl", dt=1e-6)
    assert res.times[-1] < 0.1
    s = p.steady_state_stats(res, "o", t_from=0.05, t_to=0.1)
    assert s.mean == pytest.approx(p.steady_state_stats(res, "o", t_from=0.05).mean,
                                   rel=0, abs=1e-15)


@pytest.mark.parametrize("t, y, msg", [
    ([0.0, 0.2, 0.1], [1.0, 2.0, 3.0], "non-decreasing"),
    ([0.0, 1.0], [1.0, 2.0, 3.0], "same shape"),
    ([0.0], [1.0], "at least two samples"),
    ([[0.0, 1.0]], [[1.0, 2.0]], "1-D"),
    ([0.0, float("inf")], [1.0, 2.0], "NaN or inf"),
    ([0.0, 0.5, 1.0], [1.0, float("nan"), 2.0], "NaN or inf"),
    ([0.0, 0.0], [1.0, 2.0], "empty time window"),
])
def test_malformed_traces_raise(t, y, msg):
    with pytest.raises(ValueError, match=msg):
        p.time_average(t, y)


def test_nan_outside_the_window_is_ignored():
    t = np.linspace(0.0, 1.0, 11)
    y = t.copy()
    y[0] = np.nan                 # e.g. an undefined first sample
    assert p.time_average(t, y, t_from=0.2) == pytest.approx(0.6)


# --------------------------------------------------------------------------
# steady_state_stats on real results
# --------------------------------------------------------------------------

def _rectifier():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", v_dc=0.0, v_amplitude=20.0,
                              frequency=1e3, phase=0.0)
    b.add_inductor("Lc", "a", "m", 111e-6)
    b.add_diode("D", "m", "o", 1e3, 1e-9, 0.7)
    b.add_resistor("R", "o", "gnd", 2.0)
    b.add_capacitor("C", "o", "gnd", 10e-6)
    return b


@pytest.fixture(scope="module")
def rectifier_runs():
    fixed = p.simulate(_rectifier(), t_end=3e-3, dt=2e-7, engine="pwl")
    variable = p.simulate(_rectifier(), t_end=3e-3, dt=4e-6, rtol=1e-6,
                          atol=1e-9, engine="trbdf2")
    return fixed, variable


def test_steady_state_stats_agree_across_engines(rectifier_runs):
    """The case that started this: on this rectifier the sample mean
    of the TR-BDF2 trace read 3.04 V against 6.33 V. Time-weighted,
    the two engines agree."""
    fixed, variable = rectifier_runs
    sf = p.steady_state_stats(fixed, "o", t_from=2e-3)
    sv = p.steady_state_stats(variable, "o", t_from=2e-3)
    assert sf.mean > 5.0
    assert sv.mean == pytest.approx(sf.mean, rel=5e-3)
    assert sv.rms == pytest.approx(sf.rms, rel=5e-3)
    assert (sf.t_from, sf.t_to) == (2e-3, pytest.approx(3e-3))
    assert sf.ripple_pp == pytest.approx(sf.max - sf.min)


def test_steady_state_stats_window_and_lookup(rectifier_runs):
    fixed, _ = rectifier_runs
    by_last = p.steady_state_stats(fixed, "o", last=1e-3)
    by_from = p.steady_state_stats(fixed, "o", t_from=2e-3)
    assert by_last.mean == pytest.approx(by_from.mean, rel=1e-12)
    # A branch name resolves to its current; an array is taken as is.
    i_l = p.steady_state_stats(fixed, "Lc", t_from=2e-3)
    i_l2 = p.steady_state_stats(fixed, fixed.i("Lc"), t_from=2e-3)
    # release: the restart rule (the default) stores quadrature starts, so a
    # name's mean is res.avg (3.1650590853 A), not the line through the
    # samples (3.1650593507 A) nor the event-limit trace's (3.1650590860 A)
    assert i_l.mean == pytest.approx(fixed.avg("i(Lc)", 2e-3, i_l.t_to), rel=1e-12)
    assert i_l2.mean == p.time_average(fixed.times, fixed.i("Lc"), t_from=2e-3)
    # In steady state the capacitor carries no DC, so the inductor's
    # average current is the load's: V_avg / R.
    assert i_l.mean == pytest.approx(by_from.mean / 2.0, rel=2e-2)
    v = p.steady_state_stats(fixed, "o", t_from=2e-3, kind="v")
    assert v.mean == by_from.mean


def test_steady_state_stats_refusals(rectifier_runs):
    fixed, _ = rectifier_runs
    with pytest.raises(ValueError, match="exactly one of t_from= or last="):
        p.steady_state_stats(fixed, "o")
    with pytest.raises(ValueError, match="exactly one of t_from= or last="):
        p.steady_state_stats(fixed, "o", t_from=1e-3, last=1e-3)
    with pytest.raises(ValueError, match="last must be > 0"):
        p.steady_state_stats(fixed, "o", last=0.0)
    with pytest.raises(ValueError, match="own time base"):
        p.steady_state_stats(fixed, np.ones(7), t_from=1e-3)
    with pytest.raises(ValueError, match="kind must be"):
        p.steady_state_stats(fixed, "o", t_from=1e-3, kind="x")
    with pytest.raises(KeyError, match="neither a node nor a branch"):
        p.steady_state_stats(fixed, "nope", t_from=1e-3)


def test_a_name_that_is_both_node_and_branch_is_refused():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "x", "gnd", 1.0)
    b.add_resistor("x", "x", "gnd", 1.0)          # branch named like the node
    res = p.simulate(b, t_end=1e-5, dt=1e-6)
    with pytest.raises(ValueError, match="both a node and a branch"):
        p.steady_state_stats(res, "x", t_from=5e-6)
    # (from 5 us: the t=0 sample is the zero initial state)
    assert p.steady_state_stats(res, "x", t_from=5e-6, kind="i").mean == \
        pytest.approx(1.0)
    assert p.steady_state_stats(res, "x", t_from=5e-6, kind="v").mean == \
        pytest.approx(1.0)


def test_a_window_a_few_ulps_wide_is_the_line_there():
    # the recorder snaps edges within 4 ulps together; the helpers do not
    b = float(np.nextafter(0.5, 1.0))
    assert p.time_average([0.0, 1.0], [5.0, 5.0], 0.5, b) == pytest.approx(5.0)
    assert p.time_rms([0.0, 1.0], [0.0, 2.0], 0.5, b) == pytest.approx(1.0)


def test_steady_state_stats_of_a_name_reads_the_restart_rule_quadrature():
    """With the restart rule a turn-on falls inside a fixed step and the
    method starts that sub-step and the next two from quadrature starts
    (``res.quadrature_starts``), not from the right limit the
    ``with_event_limits`` view holds. A named trace's mean / RMS are then
    ``res.avg`` / ``res.rms`` (the same code: rel 1e-12 is round-off of the
    window arithmetic), and the floating-DC bridge's D1 + D2 charge (the
    one of ``test_pulsed_readers.py``) closes against the DC side's: seen
    -6.5e-10; before, through the view, +3.25e-4. Bound 1e-6. The array
    route keeps the line through the samples (+6.14e-3 here)."""
    from .test_diode_state_reconstruction import C_DC, R_LOAD, T_END
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "gnd", v_dc=0.0, v_amplitude=325.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="gnd",
                                    dc_pos="p", dc_neg="n", V_th=0.7)
    b.add_capacitor("C", "p", "n", C_DC)
    b.add_resistor("RL", "p", "n", R_LOAD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, T_END, engine="pwl", dt=1e-6, discontinuity_restart=True,
                       enable_substep_state_correction=True)
    t = np.asarray(r.times)
    v = np.asarray(r.v("p")) - np.asarray(r.v("n"))
    q_dc = np.trapezoid(v / R_LOAD, t) + C_DC * (v[-1] - v[0])
    q = 0.0
    for d in ("BR__D1", "BR__D2"):
        st = p.steady_state_stats(r, d, t_from=float(t[0]), kind="i")
        assert st.mean == pytest.approx(r.avg(f"i({d})"), rel=1e-12)
        assert st.rms == pytest.approx(r.rms(f"i({d})"), rel=1e-12)
        q += st.mean * (t[-1] - t[0])
    assert abs(q / q_dc - 1.0) < 1e-6
    arr = p.steady_state_stats(r, r.i("BR__D1"), t_from=float(t[0]))
    assert arr.mean == p.time_average(t, r.i("BR__D1"))


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_steady_state_stats_mean_of_a_name_is_the_array_mean_without_quadrature_starts(engine):
    """Without the restart rule's quadrature starts and without stored
    interval means (``pwl`` without the rule, plain ``trbdf2``) a named
    trace's mean is the line through the ``with_event_limits`` samples, bit
    for bit the mean of that array."""
    # release: pwl names the rule off (the default turns it on)
    kw = {"pwl": dict(dt=2e-7, discontinuity_restart=False),
          "trbdf2": dict(dt=4e-6, rtol=1e-6, atol=1e-9)}[engine]
    r = p.simulate(_rectifier(), t_end=3e-3, engine=engine, **kw)
    qs = getattr(r, "quadrature_starts", None)
    assert qs is None or len(qs["after"]) == 0
    assert getattr(r, "interval_means", None) is None
    w = p.with_event_limits(r)
    for name, kind in (("Lc", "i"), ("o", "v")):
        y = w.i(name) if kind == "i" else w.v(name)
        assert p.steady_state_stats(r, name, t_from=2e-3, kind=kind).mean == \
            p.time_average(w.times, y, t_from=2e-3)


def test_steady_state_stats_mean_of_a_name_reads_the_exact_interval_means():
    """dsed stores each step's exact interval mean; the line through the
    two-limit trace misses the curvature inside a step. On the 230 V bridge
    of 63f4fc6e (80-100 ms) a diode's charge from the capacitor's balance,
    (C dv + int v/R dt) / 2, is 0.003220526627 C (pwl at dt = 1e-7:
    0.00322052665 C). steady_state_stats' mean x 0.02 s read it 2.65e-5 high
    through the line; with the interval means (res.avg) 9.3e-9 (2026-12-18).
    Bound 1e-7: the line's 2.65e-5 fails it. The balance takes int v/R from
    res.avg too (the line through v(dc) is itself 2.4e-7 low), so it is
    pinned to the independent pwl figure as well (rel 7e-9 measured)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "ac", "n", 0.0, 230 * np.sqrt(2), 50.0)
    b.add_resistor("Rline", "ac", "x", 0.1)
    p.add_bridge_rectifier(b, "BR", ac_a="x", ac_b="n", dc_pos="dc",
                           dc_neg="gnd", V_th=0.7)
    b.add_capacitor("C", "dc", "gnd", 470e-6)
    b.add_resistor("RL", "dc", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.1, engine="dsed", output_rtol=1e-5)
    assert r.interval_means is not None
    w = p.with_event_limits(r)
    t, v = np.asarray(w.times), np.asarray(w.v("dc"))
    va, vb = np.interp([0.08, 0.1], t, v)
    q_diode = 0.5 * (470e-6 * (vb - va) + r.avg("v(dc)", 0.08, 0.1) * 0.02 / 1e3)
    assert q_diode == pytest.approx(0.00322052665, rel=1e-7)   # pwl, dt = 1e-7
    for d in ("BR__D1", "BR__D2"):
        st = p.steady_state_stats(r, d, t_from=0.08, kind="i")
        assert st.mean == pytest.approx(r.avg(f"i({d})", 0.08, 0.1), rel=1e-12)
        assert abs(st.mean * 0.02 / q_diode - 1.0) < 1e-7
