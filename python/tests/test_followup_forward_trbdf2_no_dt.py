"""Pins the forward converter on ``engine='trbdf2'`` without ``dt``.

Without ``dt`` the variable-step engine steps across the primary's turn-off decay with a
step floored at ``t_end * 1e-7`` and then holds the rectifier diode ``D_rec`` in a state
its commutation rule forbids: the output voltage is wrong and the primary current reaches
thousands of amperes. With ``dt = 1e-7`` the same engine is right. The diagnosis is in
``openspec/changes/update-3.0-follow-ups/design.md`` ("Forward converter: the chatter
floor"). The tests here state the acceptance of the cure and are expected failures today;
removing the marks is the acceptance of update-3.0-follow-ups task 6.3.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

_FORWARD_DIR = Path(__file__).resolve().parents[2] / "projects" / "converters" / "forward"
sys.path.insert(0, str(_FORWARD_DIR))

from forward_model import ForwardParams  # noqa: E402
from forward_pulsim_validation import _build_builder  # noqa: E402

T_END = 10e-3


def _run(**kw):
    bp = ForwardParams()
    b = _build_builder(bp)
    fn = p.make_pwm_switch_fn(
        frequency=float(bp.f_sw), duty=float(bp.D), switch_idx=0,
        num_switches=b.graph.num_switches,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=T_END, switch_fn=fn, max_event_iterations=8,
                         engine="trbdf2", **kw)
    t = np.asarray(res.times)
    v = np.asarray(res.v("vout")) - np.asarray(res.v("sec_neg"))
    m = t >= 0.8 * T_END
    v_o = np.trapezoid(v[m], t[m]) / (t[m][-1] - t[m][0])
    held = [str(x.message) for x in w if "forbids" in str(x.message)]
    return res, v_o, held


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=(
    "trbdf2 without dt steps across the forward converter's turn-off decay and holds the "
    "rectifier diode in a forbidden state: V_o reads 4.5692 / 9.0033 / 7.3097 V at rtol "
    "1e-3 / 1e-5 / 1e-7 against 4.4769 V with dt = 1e-7; update-3.0-follow-ups task 6.3"))
@pytest.mark.parametrize("rtol", [1e-3, 1e-5, 1e-7])
def test_forward_trbdf2_without_dt_matches_dt_run(rtol):
    _, v_o, held = _run(rtol=rtol)
    _, v_ref, held_ref = _run(rtol=rtol, dt=1e-7)
    assert not held_ref, held_ref
    assert not held, held[0][:300]
    assert v_o == pytest.approx(v_ref, rel=1e-3)


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=(
    "trbdf2 without dt drives the forward converter's primary current to -2068 A at rtol "
    "1e-3 after stepping across its turn-off decay; update-3.0-follow-ups task 6.3"))
def test_forward_trbdf2_without_dt_primary_current_stays_bounded():
    res, _, _ = _run(rtol=1e-3)
    assert np.asarray(res.i("T1.p")).min() >= -0.01
