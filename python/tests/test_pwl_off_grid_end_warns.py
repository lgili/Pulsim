"""``pwl``: a window whose length is not a multiple of ``dt`` stops at the last grid point.

The run says so once, at the start, naming that point, and the readers divide by the span
actually simulated (res.avg over the default window, the loss summary's P_avg); a window
that reaches past the last grid point reads NaN rather than a diluted number. On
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
    assert math.isnan(r.avg("v(a)", 0.0, 1.05e-3))


def test_an_end_on_the_grid_does_not_warn():
    for t_end, dt in ((1e-3, 1e-4), (3e-3, 1e-5), (0.04, 20e-6)):
        _, msgs = _run(t_end, dt)
        assert msgs == [], (t_end, dt)
