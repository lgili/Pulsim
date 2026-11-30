"""add-probes-and-recorders 3.3 (amended, DECISIONS 2026-11-30): the DCM
boost of ``test_switch_state_record._boost(0.7, 500 Ω)`` whose diode average
read 0.0234 A from a left-limit trapezoid against 0.05345 A (commit 194566bb,
2026-11-06). Requesting event rows changes no stored array; D1's average
over t >= 2 ms closes the load's KCL charge on pwl, trbdf2 and the exact
engine (measured 2026-11-30: 0.053366 / 0.053401 / 0.053402 A)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).parent))
from test_switch_state_record import _Window, _boost, _entry, _report, _run  # noqa: E402


@pytest.mark.parametrize("engine", ("pwl", "auto", "dsed"))
def test_dcm_boost_diode_average_with_event_rows(engine):
    b, pwm, T = _boost(0.7, 500.0)
    plain = _run(b, 3e-3, engine, dt=T / 1000, switch_fn=pwm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _run(b, 3e-3, engine, dt=T / 1000, switch_fn=pwm,
                 recorders=[p.Recorder("ev", [], event_rows=True)])
    assert r.engine_used == {"auto": "trbdf2"}.get(engine, engine)
    for a in ("times", "states", "switch_states"):
        assert np.array_equal(np.asarray(getattr(plain, a)), np.asarray(getattr(r, a))), a
    assert len(r.events) > 0
    w = _Window(r, 2e-3)
    s, _, msgs = _report(b, w, [])
    assert not msgs, msgs
    t = w.times
    v = np.asarray(r.v("out"))[-t.size:]
    q_load = 47e-6 * (v[-1] - v[0]) + np.trapezoid(v / 500.0, t)   # KCL at the output
    i_avg = _entry(s, "D1")["i_avg"]
    assert i_avg * (t[-1] - t[0]) == pytest.approx(q_load, rel=1e-4)
    # the three engines' 0.05337-0.05340 A; the left-limit reading was 0.0234 A
    assert i_avg == pytest.approx(0.05339, rel=1e-3)
