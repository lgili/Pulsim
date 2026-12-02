"""add-exact-propagator-strategy 3.3 / 3.5: the exact engine's samples live in one
contiguous buffer per store, the reduced rows reach NumPy without a copy, and
``result.exact['n_alloc_steady']`` counts the stores' heap blocks after the run's
reservation (geometric growths, never one per row). The whole run's zero
allocations per accepted step are counted by operator new in
``core/tests/perf/test_zero_alloc.cpp`` ("exact engine run: ...")."""
import gc
import pickle
import sys
import warnings
import weakref
from pathlib import Path

import numpy as np

import pulsim as p

sys.path.insert(0, str(Path(__file__).parent))
from test_dsed_exact_propagator import _buck, _sync_buck  # noqa: E402


def _run(b, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, engine="exact", **kw)


def test_store_growths_do_not_scale_with_the_run():
    # 1000 and 2000 periods: two rows per period, every row an event (left limit).
    # Doubling the run adds at most one growth per store (6 stores; measured 14 -> 16:
    # no edge oracle, so the left-limit stores grow O(log rows) from 64 rows); one heap
    # block per row would add 2000 or more.
    n = []
    for t_end in (10e-3, 20e-3):
        b, fn = _sync_buck()
        # output_rtol=0: two rows per period (the release's output rule adds its own
        # samples, not proportional to the periods: 16134 / 32134 rows)
        r = _run(b, t_end=t_end, switch_fn=fn, output_rtol=0)
        n.append((len(r.times), r.exact["n_alloc_steady"]))
    (rows1, a1), (rows2, a2) = n
    assert rows2 - 1 >= 2 * (rows1 - 1) - 2
    assert 0 <= a2 - a1 <= 6
    assert a2 < 64   # O(log rows) growths per store (16 measured), not one per row


def test_an_oracle_gate_run_fits_its_reservation():
    # A gate with an edge oracle (make_pwm_switch_fn): the reservation counts its
    # edges (each splits a dt_max step), so no store grows. The estimate is
    # ~3 rows per period against the 2 stored (not a round-off margin); the
    # estimate from dt_max alone (one row per period) grew every store (28, 30).
    for t_end in (2e-3, 4e-3):
        b, fn = _buck(5.0, 1e-2)
        # output_rtol=0: the reservation's subject is the step rows (the release's
        # output rule adds rows the reservation does not count: 12 growths with it)
        r = _run(b, t_end=t_end, switch_fn=fn, output_rtol=0)
        assert len(r.times) > 2 * round(t_end / 1e-5)
        assert r.exact["n_alloc_steady"] == 0, (t_end, len(r.times))


def _base_of(a):
    while isinstance(a, np.ndarray) and a.base is not None:
        a = a.base
    return a


def test_reduced_rows_are_a_view_the_result_does_not_own():
    b, fn = _sync_buck()
    r = _run(b, t_end=1e-3, switch_fn=fn)
    a = r.states_reduced
    assert a.shape == (len(r.times), 2)
    assert not a.flags.owndata
    # the buffer's owner is a capsule, not the result (no self-referencing cache)
    assert type(_base_of(a)).__name__ == "PyCapsule"
    c = a.copy()
    w = weakref.ref(r)
    del r, b, fn
    gc.collect()
    assert w() is None           # the result is freed ...
    assert np.array_equal(a, c)  # ... and the view still reads its rows
    a2 = pickle.loads(pickle.dumps(a))
    assert np.array_equal(a2, c)


def test_each_sample_kind_is_consistent_with_the_reduced_rows():
    # DCM buck: rows, event left limits (stored rows), right limits, masks
    b, fn = _buck(50.0, 0.0, D=0.3)
    r = _run(b, t_end=2e-4, switch_fn=fn)
    red, full = r.states_reduced, np.asarray(r.states)
    assert red.shape[0] == full.shape[0] == len(r.times) == r.switch_states.shape[0]
    assert len(r.right_limit_index) > 0
    assert r.right_limit_states.shape == (len(r.right_limit_index), full.shape[1])
    # the inductor current is a reduced state and a full-MNA row: same values
    il = np.asarray(r.i("L"))
    col = int(np.argmin([np.max(np.abs(red[:, k] - il)) for k in range(red.shape[1])]))
    assert np.max(np.abs(red[:, col] - il)) <= 1e-9 * max(1.0, np.max(np.abs(il)))
    # the output grid's rows: one reduced row per stored instant, the same flow
    g = _run(b, t_end=2e-4, switch_fn=fn, dt_out=1e-6)
    assert g.states_reduced.shape == (len(g.times), red.shape[1])
    assert abs(g.states_reduced[-1, col] - red[-1, col]) <= 1e-9 * max(1.0, np.max(np.abs(il)))
