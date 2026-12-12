"""add-probes-and-recorders 9.1 / 9.2: ``Signal`` on non-uniform grids."""
from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim import GridWarning, Signal

from .test_recorders import _buck


def _clustered():
    # a triangle sampled densely on its rising half: the sample mean is not
    # the time average
    t = np.concatenate([np.linspace(0.0, 0.5, 501), np.linspace(0.5, 1.0, 11)[1:]])
    y = np.where(t <= 0.5, 2.0 * t, 2.0 - 2.0 * t)
    return t, y


def test_avg_rms_are_time_weighted_and_mean_warns():
    t, _ = _clustered()
    s = Signal(t.copy(), t)   # a ramp, dense on its first half
    assert s.avg() == pytest.approx(0.5, rel=1e-12)          # exact for lines
    assert s.rms() == pytest.approx(np.sqrt(1.0 / 3.0), rel=1e-12)
    assert s.avg(0.0, 0.5) == pytest.approx(0.25, rel=1e-12)
    with pytest.warns(GridWarning, match="avg"):
        m = s.mean()
    assert abs(m - 0.5) > 0.1                                # the trap
    with pytest.warns(GridWarning):
        np.mean(s)
    with pytest.warns(GridWarning):
        s.std()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.asarray(s).mean() == pytest.approx(m)      # on purpose: no warning


def test_uniform_and_clustered_grids_give_the_same_avg_rms():
    tu = np.linspace(0.0, 1.0, 1001)
    t, _ = _clustered()
    # piecewise-linear waveforms with their kinks on both grids: the line
    # between samples is exact, so the two agree to round-off
    for f in (lambda x: np.where(x <= 0.5, 2.0 * x, 2.0 - 2.0 * x),
              lambda x: 3.0 * x - 1.0):
        a, b = Signal(f(tu), tu), Signal(f(t), t)
        assert a.avg() == pytest.approx(b.avg(), rel=1e-12)
        assert a.rms() == pytest.approx(b.rms(), rel=1e-12)
    # a PWM wave recorded as an event-landed run stores it: the left limit,
    # then the right limit, at each edge (edges binary-exact: D T = 1/16)
    T, D, H = 0.25, 0.25, 2.0
    rise, fall = np.arange(4) * T, np.arange(4) * T + D * T

    def pwm(grid):
        g = np.unique(np.concatenate([grid, rise, fall, [1.0]]))
        y = np.where(g / T - np.floor(g / T) < D, H, 0.0)
        y[-1] = 0.0                                   # the left limit at t = 1
        k = np.isin(g, np.concatenate([rise[1:], fall]))
        at = np.where(k)[0]
        return Signal(np.insert(y, at, np.where(np.isin(g[k], fall), H, 0.0)),
                      np.insert(g, at, g[k]))
    for s in (pwm(tu), pwm(t)):
        assert s.avg() == pytest.approx(D * H, rel=1e-12)
        assert s.rms() == pytest.approx(np.sqrt(D) * H, rel=1e-12)


def test_t_is_never_carried_where_it_no_longer_matches():
    t, y = _clustered()
    s = Signal(y, t)
    for win in (s[1:], s[::2], s[s > 0.5], s[t > 0.25], s[[0, 2, 5]]):
        # the times indexed in lockstep: still the samples' times
        assert type(win) is Signal and win.t.shape == win.shape
    np.testing.assert_array_equal(s[t > 0.25].t, t[t > 0.25])
    with pytest.warns(GridWarning):
        s[t > 0.25].mean()   # the windowed trap warns too
    for derived in (s[[1, 0]], s[[0, 0]], np.diff(s),
                    np.concatenate([s, s]), s.reshape(-1, 1), s.ravel(),
                    np.cumsum(s), s + Signal(y, t + 1.0)):
        assert type(derived) is np.ndarray, type(derived)
    assert np.isscalar(s[3]) or type(s[3]) is np.float64
    assert type(s.sum()) is not Signal and type(s.max()) is not Signal
    # elementwise on the same grid keeps the grid
    for same in (s * 2.0, s - s, np.abs(s), s ** 2, s > 0.5, s + y):
        assert type(same) is Signal and same.t is s.t
    for numpy_made in (s.take([2, 1, 0]), s.view(), s.argsort()):
        with pytest.raises(AttributeError):
            numpy_made.t   # a Signal type, never a stale grid
    from pulsim._signal import SignalError
    for in_place in (s.copy().sort, lambda: s.copy().partition(1)):
        with pytest.raises(SignalError):
            in_place()
    u = s.copy()
    u += 1.0
    assert type(u) is Signal and np.array_equal(u.t, t)


def test_numpy_use_is_unaffected():
    t, y = _clustered()
    s = Signal(y, t)
    a = np.asarray(s)
    assert type(a) is np.ndarray and np.shares_memory(a, s)
    assert isinstance(s, np.ndarray)
    assert np.array_equal(s, y) and (s == y).all()
    np.testing.assert_allclose(s, y, rtol=0)
    r = pickle.loads(pickle.dumps(s))
    assert type(r) is Signal and np.array_equal(r, s) and np.array_equal(r.t, t)
    assert np.interp(0.25, s.t, s) == pytest.approx(0.5)
    assert float(s[10]) == y[10] and s.tolist() == y.tolist()


def test_the_suite_runs_with_grid_warning_as_an_error():
    """9.2: conftest's _grid_warning_is_an_error makes a plain mean of an adaptive trace
    fail the test that takes it; without that fixture these calls only warn."""
    b, fn = _buck()
    v = p.simulate(b, t_end=2e-4, engine="trbdf2", switch_fn=fn).v("vout")
    assert type(v) is Signal
    with pytest.raises(GridWarning):
        v.mean()
    with pytest.raises(GridWarning):
        np.std(v)
    np.asarray(v).mean()   # the deliberate sample statistic stays allowed


@pytest.mark.parametrize("eng", ["pwl", "trbdf2", "exact"])
def test_res_v_is_a_signal_on_non_uniform_grids_only(eng):
    b, fn = _buck()
    kw = dict(engine=eng, switch_fn=fn)
    if eng == "pwl":
        kw["dt"] = 1e-7
    res = p.simulate(b, t_end=2e-4, **kw)
    v = res.v("vout")
    from pulsim._result_views import grid_is_uniform
    kind = np.ndarray if grid_is_uniform(res.times) else Signal
    assert kind is {"pwl": np.ndarray, "trbdf2": Signal}.get(eng, kind)
    assert type(v) is kind
    if kind is Signal:
        assert v.t.shape == v.shape and np.array_equal(v.t, res.times)
        tt = np.asarray(res.times)
        # the time-weighted mean of the record, as the stats module reads it
        assert v.avg() == pytest.approx(np.trapezoid(np.asarray(v), tt) / (tt[-1] - tt[0]),
                                        rel=1e-12)
        with pytest.warns(GridWarning):
            v.mean()


@pytest.mark.parametrize("eng", ["trbdf2", "exact"])
def test_a_result_read_through_res_v_is_released(eng):
    """The grid memo held ``res.times`` (a view whose base is the result) on the result: a cycle
    the collector cannot see (ndarray is not GC-tracked), so every result read through res.v
    stayed alive with its C++ data and its run's circuit copy. The output-rule referee reads
    each of its ~6600 reference windows that way: boost_pfc_open_loop grew ~2 MB per window
    (killed at 3 GB). Bound: after any number of windows, at most the last one is alive and the
    traced memory past the first window is under one window's arrays (a leak is N windows)."""
    import gc
    import tracemalloc

    def alive():
        gc.collect()
        return sum(type(o) is p.SimulationResult for o in gc.get_objects())

    b, fn = _buck()
    n0 = alive()
    tracemalloc.start()
    try:
        base = size = snap = None
        for k in range(30):
            res = p.simulate(b, t_end=2e-5 * (k + 1), engine=eng, switch_fn=fn,
                             **({"resume_from": snap} if snap is not None else {}))
            snap = res.final_snapshot   # keeps its result alive (reference_internal) until replaced
            res.v("vout")
            if k == 0:
                size = np.asarray(res.states).nbytes + np.asarray(res.times).nbytes
            del res
            if k == 1:
                base = tracemalloc.get_traced_memory()[0]
        grown = tracemalloc.get_traced_memory()[0] - base
    finally:
        tracemalloc.stop()
    del snap
    assert alive() == n0
    assert grown < max(size, 64 * 1024), (grown, size)


@pytest.mark.parametrize("eng", ["pwl", "trbdf2", "exact"])
def test_a_branch_form_diode_read_through_res_i_is_released(eng):
    """The same cycle through the diode-state cache: an ideal branch-form diode's trace held a
    view of res.states (base: the result) on the result. Its current is a copy now."""
    import gc

    def alive():
        gc.collect()
        return sum(type(o) is p.SimulationResult for o in gc.get_objects())

    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_mosfet("Q1", "vin", "sw")
    b.add_diode("D1", "gnd", "sw", form="branch", R_on=0.0, g_off=0.0)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 10.0)
    fn = p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)
    n0 = alive()
    res = p.simulate(b, 1e-4, engine=eng, switch_fn=fn, **({"dt": 1e-7} if eng == "pwl" else {}))
    assert np.isfinite(np.asarray(res.i("D1"))).all()
    del res
    assert alive() == n0


@pytest.mark.parametrize("eng", ["pwl", "trbdf2"])
def test_res_i_p_getitem_and_recorder_values_are_signals_too(eng):
    """9.1: every per-sample reader returns what res.v does on the same
    result: a Signal (carrying res.times) on a non-uniform grid, a plain
    array on a uniform one; values unchanged. The result is still freed."""
    import gc
    import weakref

    b, fn = _buck()
    kw = dict(engine=eng, switch_fn=fn, **({"dt": 1e-7} if eng == "pwl" else {}))
    res = p.simulate(b, t_end=2e-4, recorders=[p.Recorder("r", ["v(vout)", "i(L)"])], **kw)
    kind = type(res.v("vout"))
    assert kind is (np.ndarray if eng == "pwl" else Signal)
    rec = res.recorded["r"]
    reads = [res.i("L"), res.i("D1"), res.i("RL"), res.p("RL"), res["v(vout)"],
             res["i(L)"], rec["v(vout)"], rec["i(L)"]]
    for x in reads:
        assert type(x) is kind
    if kind is Signal:
        for x in reads[:6]:
            assert np.array_equal(x.t, res.times)
        assert np.array_equal(reads[6].t, rec.times)
        with pytest.warns(GridWarning):
            reads[0].mean()
    # the values are the plain readings
    assert np.array_equal(np.asarray(res["v(vout)"]), np.asarray(res.v("vout")))
    assert np.array_equal(np.asarray(rec["v(vout)"]), rec.values["v(vout)"])
    ref = weakref.ref(res)
    del res, rec, reads, x
    gc.collect()
    assert ref() is None
