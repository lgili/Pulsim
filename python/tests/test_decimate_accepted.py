"""add-probes-and-recorders 8.1: ``Decimate{n}`` / ``store_every = n``.

Fixed grid: ``RecordOptions(when=Decimate(n))`` is ``store_every = n``.
trbdf2's accepted grid: rows 0, n, 2n, ..., the last row, both rows on
either side of every change of the recorded mask, every row a record points
at; the run itself is the full run's (decimated after it), so each kept row
is the full run's row bit for bit and ``result.events`` is untouched."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).parent))
from test_switch_state_record import _boost  # noqa: E402

_T_END = 1e-3


def _run(n=None, engine="trbdf2", **kw):
    b, pwm, _ = _boost(0.7, 500.0)   # DCM boost: diode and switch commutations
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, _T_END, switch_fn=pwm, engine=engine, store_every=n,
                       recorders=[p.Recorder("ev", ["v(out)", "i(L)"], keep="none",
                                             windows=[(0.0, _T_END)], event_rows=True)],
                       **kw)
    return r


@pytest.fixture(scope="module")
def full_and_decimated():
    return _run(), _run(10)


def test_kept_rows_are_the_full_runs_rows(full_and_decimated):
    f, d = full_and_decimated
    t, td = np.asarray(f.times), np.asarray(d.times)
    assert d.engine_used == "trbdf2" and 1 < td.size < t.size
    k = np.searchsorted(t, td)
    assert np.array_equal(t[k], td)
    assert np.array_equal(np.asarray(f.states)[k], np.asarray(d.states))
    assert np.array_equal(np.asarray(f.switch_states)[k], np.asarray(d.switch_states))
    # every 10th row, the last row and both rows of every mask change are kept
    sw = np.asarray(f.switch_states)
    change = np.flatnonzero(np.any(sw[1:] != sw[:-1], axis=1))
    must = np.union1d(np.arange(0, t.size, 10), np.r_[change, change + 1, t.size - 1])
    assert np.array_equal(k, must)


def test_no_event_row_is_dropped(full_and_decimated):
    f, d = full_and_decimated
    e, ed = f.events, d.events
    assert len(e) > 0 and len(ed) == len(e)
    for a in ("t", "t_right", "left_states", "right_states", "left_masks",
              "right_masks", "resolution"):
        assert np.array_equal(getattr(e, a), getattr(ed, a)), a
    # each event's stored left-limit row is still there
    assert np.all(ed.sample_index >= 0)
    assert np.array_equal(np.asarray(d.times)[ed.sample_index], ed.t)


def test_in_loop_statistics_see_every_step(full_and_decimated):
    """The recorder is fed every accepted step. A decimated plain trbdf2 run stores
    interval means (a full-store run has none), so its window takes the stored pass
    with the merged means and the full run's the line: over the whole run the two
    agree to 1.16e-10 rel on i(L) (measured), not to round-off. The averages are
    NOT unchanged in general: a window that ends mid-run reads 3e-7..3e-6 apart
    (test_mid_run_window_within_engine_error); an aliased line is off by percent."""
    f, d = full_and_decimated
    for pr in ("v(out)", "i(L)"):
        assert f.recorded["ev"].windows[pr]["avg"][0] == pytest.approx(
            d.recorded["ev"].windows[pr]["avg"][0], rel=1e-6)


def test_mid_run_window_within_engine_error():
    """A window ending mid-run, decimated, against pwl at dt = 2 ns (converged: 4 ns
    and 1 ns agree to 1e-9 rel). Measured (window 0.1234-0.6789 ms, i(L)): the full
    plain trbdf2 run is itself 7.13e-6 off pwl; decimated vs full 3.3e-7, 3.3e-7,
    2.9e-6, 9.8e-7 (plain, store_every 2/3/7/10) and 6.0e-6 (esdirk43, 10); vs pwl
    at most 7.5e-6 (plain) and 6.4e-6 (esdirk43). Band: engine error 7.13e-6 plus
    the largest decimation spread 2.9e-6, doubled: 2e-5. The defect this guards
    (a window left on the straight line) read percent."""
    w = (1.234e-4, 6.789e-4)

    def avg(**kw):
        b, pwm, _ = _boost(0.7, 500.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, _T_END, switch_fn=pwm, recorders=[
                p.Recorder("ev", ["i(L)", "v(out)"], keep="none", windows=[w])], **kw)
        return [r.recorded["ev"].windows[q]["avg"][0] for q in ("i(L)", "v(out)")]

    ref = avg(engine="pwl", dt=2e-9)
    for kw in (dict(store_every=7), dict(integrator="esdirk43", store_every=10)):
        assert avg(engine="trbdf2", **kw) == pytest.approx(ref, rel=2e-5), kw


def test_stored_row_average_within_the_quadrature_bound(full_and_decimated):
    """res.avg over the stored rows: decimation changes the quadrature, not the
    trajectory. Over a merged interval [a, b] the full record integrates the
    polyline through the dropped rows, the decimated one the chord; their
    difference is sum_j h_j (e_j + e_{j+1}) / 2 with e the rows' distance to
    the chord, so |dI| <= sum over merged intervals of (t_b - t_a) max |e|."""
    f, d = full_and_decimated
    t, td = np.asarray(f.times), np.asarray(d.times)
    k = np.searchsorted(t, td)
    for pr in ("v(out)", "i(L)"):
        y = np.asarray(f[pr], dtype=float)
        bound = 0.0
        for a, b in zip(k[:-1], k[1:]):
            if b - a > 1:
                chord = y[a] + (y[b] - y[a]) * (t[a:b + 1] - t[a]) / (t[b] - t[a])
                bound += (t[b] - t[a]) * np.max(np.abs(y[a:b + 1] - chord))
        di = abs(f.integral(pr) - d.integral(pr))
        assert 0.0 < di <= bound + 1e-12 * np.max(np.abs(y)) * _T_END, (pr, di, bound)


def test_retained_bytes_per_row_unchanged(full_and_decimated):
    f, d = full_and_decimated
    nf, nd = len(f.times), len(d.times)
    assert f.states_bytes / nf == d.states_bytes / nd


def test_fixed_grid_decimate_is_store_every():
    b, pwm, T = _boost(0.7, 500.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = p.simulate(b, _T_END, dt=T / 200, switch_fn=pwm, engine="pwl", store_every=7)
        c = p.simulate(b, _T_END, dt=T / 200, switch_fn=pwm, engine="pwl",
                       recorders=[p.RecordOptions(when=p.Decimate(7))])
    for x, y in ((a.times, c.times), (a.states, c.states), (a.switch_states, c.switch_states)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert len(a.times) < 0.2 * (_T_END / (T / 200))


def test_fixed_grid_store_every_rows_are_the_full_runs_rows():
    # 8.4: store_every on the fixed engine keeps grid rows 0, n, 2n, ... of
    # the run that stores every row, bit for bit (states and modes)
    b, pwm, T = _boost(0.7, 500.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = p.simulate(b, _T_END, dt=T / 200, switch_fn=pwm, engine="pwl")
        dec = p.simulate(b, _T_END, dt=T / 200, switch_fn=pwm, engine="pwl", store_every=7)
    tf, td = np.asarray(full.times), np.asarray(dec.times)
    idx = np.searchsorted(tf, td)
    assert (tf[idx] == td).all()
    every7 = set(range(0, tf.size, 7))
    assert every7 <= set(idx.tolist()) <= every7 | {tf.size - 1}
    assert np.asarray(dec.states).tobytes() == np.asarray(full.states)[idx].tobytes()
    assert np.array_equal(np.asarray(dec.switch_states), np.asarray(full.switch_states)[idx])


def test_decimate_option_checks():
    b, pwm, _ = _boost(0.7, 500.0)
    with pytest.raises(TypeError, match="Decimate"):
        p.simulate(b, _T_END, switch_fn=pwm, recorders=[p.RecordOptions(when=p.Decimate(0))])
    with pytest.raises(p.OptionsError, match="disagree"):
        p.simulate(b, _T_END, switch_fn=pwm, store_every=3,
                   recorders=[p.RecordOptions(when=p.Decimate(4))])
    with pytest.raises(p.OptionsError, match="store_every"):
        p.simulate(b, _T_END, switch_fn=pwm, engine="trbdf2", store_every=0)


def test_auto_without_dt_routes_a_decimated_run_to_trbdf2():
    b, pwm, _ = _boost(0.7, 500.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, _T_END, switch_fn=pwm, store_every=10)
    assert r.engine_used == "trbdf2"
