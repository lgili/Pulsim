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


def test_the_clamp_is_pwl_only_and_the_other_engines_refuse_a_window_past_the_end():
    """Review 2026-12-29a6 (R1): the clamp's band was the last STORED step on every engine.
    A dsed run of 1 ms whose last stored step was 0.986 ms read a window ending at 1.49 ms
    to 1 ms with only a warning, and device_loss_summary(t_to=) past the end stopped
    raising. Only a pwl result has an off-grid tail, and its band is its own dt; on
    trbdf2 / dsed only round-off (1e-9 of the span) past the last row is that row."""
    import numpy as np
    import pytest
    for engine in ("trbdf2", "dsed"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(_rc_k(), 1e-3, engine=engine)
        t = np.asarray(r.times)
        last, h = float(t[-1]), float(t[-1] - t[-2])
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # no clamp warning either
            for field in ("avg", "rms", "integral"):
                f = getattr(r, field)
                assert f("v(k)", 0.5 * last, float(np.nextafter(last, 1.0))) == f("v(k)", 0.5 * last, last)
                with pytest.raises(ValueError, match=repr(last + 0.5 * h)):
                    f("v(k)", 0.5 * last, last + 0.5 * h)
            with pytest.raises(ValueError, match="outside the simulated span"):
                p.device_loss_summary(_rc_k(), r, t_from=0.5 * last, t_to=last + 0.5 * h)
            p.device_loss_summary(_rc_k(), r, t_from=0.5 * last, t_to=float(np.nextafter(last, 1.0)))


def test_the_pwl_band_is_the_runs_dt_not_the_last_stored_spacing():
    """A buck's last stored interval is an event piece (shorter than dt): the band stays dt."""
    import numpy as np
    import pytest
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("S", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "o", 1e-4)
    b.add_resistor("R", "o", "gnd", 1.0)
    dt = 1e-6
    fn = p.make_pwm_switch_fn(1e5, 0.5, b.switch_index_of("S"), b.graph.num_switches, 9.6e-6)   # an edge at 29.6 us
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.with_event_limits(p.simulate(b, 30.4e-6, engine="pwl", dt=dt, switch_fn=fn))
        r0 = p.simulate(b, 30.4e-6, engine="pwl", dt=dt, switch_fn=fn)
    t = np.asarray(r.times)
    last = float(t[-1])
    assert abs(last - 30e-6) < 1e-15 and float(t[-1] - t[-2]) < 0.5 * dt   # an event row at the end
    with pytest.warns(UserWarning, match="past the last row"):
        v = r0.avg("v(o)", 1e-5, last + 0.9 * dt)
    assert v == r0.avg("v(o)", 1e-5, last)
    with pytest.raises(ValueError, match="one step"):
        r0.avg("v(o)", 1e-5, last + dt)
    with pytest.warns(UserWarning, match="past the last row"):   # the view's rows: the band is still dt
        p.device_loss_summary(b, r, switch_fn=fn, t_from=1e-5, t_to=last + 0.9 * dt)
    with pytest.raises(ValueError):
        p.device_loss_summary(b, r, switch_fn=fn, t_from=1e-5, t_to=last + dt)


def test_a_window_that_starts_past_the_end_is_refused_with_its_own_numbers():
    """Review 2026-12-29a6 (R4): it warned of a clamp, then raised showing the shortened end."""
    import pytest
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_rc_k(), 0.1, engine="pwl", dt=3e-6)
    last = float(r.times[-1])
    a, b = last + 1.5e-6, last + 2.1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=repr(b)):
            r.avg("v(k)", a, b)
        with pytest.raises(ValueError, match=repr(b)):
            p.device_loss_summary(_rc_k(), r, t_from=a, t_to=b)


def test_the_clamp_warning_is_told_once_per_call_site():
    """Review 2026-12-29a6 (R4): three calls from one line warned three times under the
    default filters (the readers' own catch_warnings blocks reset Python's registry)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_rc_k(), 0.1, engine="pwl", dt=3e-6)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("default")
        vals = [r.avg("v(k)", 0.05, 0.1) for _ in range(3)]
    assert len(w) == 1 and vals[0] == vals[1] == vals[2]
