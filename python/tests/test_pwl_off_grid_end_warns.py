"""``pwl``: a window whose length is not a multiple of ``dt`` stops at the last grid point.

The run says so once, at the start, naming that point, and the readers divide by the span
actually simulated (res.avg over the default window, the loss summary's P_avg). A reading
window that reaches past the last row by less than one step is read to that row with one
warning; a step or more past it is refused (it read NaN with no error, on 3.1.0 too). On
0b8047934 nothing warned.
"""

from __future__ import annotations

import math
import warnings

import pulsim as p


def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_resistor("R", "a", "gnd", 10.0)
    return b


def _run(t_end, dt=1e-4):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(_rc(), t_end, engine="pwl", dt=dt)
    return r, [str(x.message) for x in w if "last grid point" in str(x.message)]


def test_an_off_grid_end_warns_once_naming_the_last_grid_point():
    r, msgs = _run(1.05e-3)
    assert len(msgs) == 1, msgs
    assert "t = 0.001 s" in msgs[0]
    assert abs(r.times[-1] - 1e-3) < 1e-12
    # the readers divide by the simulated span: 10 V, 10 W (not diluted by the 50 us missing)
    assert abs(r.avg("v(a)") - 10.0) < 1e-9
    (sR,) = [e for e in p.device_loss_summary(_rc(), r) if e["name"] == "R"]
    assert abs(sR["P_avg"] - 10.0) < 1e-6
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert r.avg("v(a)", 0.0, 1.05e-3) == r.avg("v(a)")
    assert [str(x.message) for x in w] == ["window end 0.00105 is past the last row 0.001; read to 0.001"]


def test_an_end_on_the_grid_does_not_warn():
    for t_end, dt in ((1e-3, 1e-4), (3e-3, 1e-5), (0.04, 20e-6)):
        _, msgs = _run(t_end, dt)
        assert msgs == [], (t_end, dt)


def _rc_k():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "k", 1.0)
    b.add_capacitor("C", "k", "gnd", 1e-6)
    return b


def test_a_window_past_the_last_row_is_clamped_or_refused_never_nan():
    """Re-measured 2026-12-29: t_end 0.1 at dt 3e-6 ends at 0.099999 and
    res.avg("v(k)", 0.05, 0.1) returned nan with no error (rms, integral too)."""
    import pytest
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_rc_k(), 0.1, engine="pwl", dt=3e-6)
    last = float(r.times[-1])
    assert abs(last - 0.099999) < 1e-12
    for field in ("avg", "rms", "integral"):
        f = getattr(r, field)
        with pytest.warns(UserWarning, match=r"window end 0\.1 is past the last row 0\.099999"):
            v = f("v(k)", 0.05, 0.1)
        assert v == f("v(k)", 0.05, last), field
        with pytest.raises(ValueError, match="one step"):
            f("v(k)", 0.05, last + 3e-6)
    with pytest.raises(ValueError):
        r.avg("v(k)", 0.2, 0.3)
    with pytest.warns(UserWarning, match="past the last row"):
        s1 = p.device_loss_summary(_rc_k(), r, t_from=0.05, t_to=0.1)
    s2 = p.device_loss_summary(_rc_k(), r, t_from=0.05, t_to=last)
    assert s1[0]["E_total"] == s2[0]["E_total"]
    with pytest.raises(ValueError):
        p.device_loss_summary(_rc_k(), r, t_from=0.05, t_to=last + 3e-6)


def test_the_variable_step_engines_end_at_t_end_and_read_without_warning():
    for engine in ("trbdf2", "dsed"):
        r = p.simulate(_rc_k(), 0.1, engine=engine)
        assert r.times[-1] == 0.1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert math.isfinite(r.avg("v(k)", 0.05, 0.1))
