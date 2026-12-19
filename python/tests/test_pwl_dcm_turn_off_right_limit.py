"""A DCM diode's turn-off right limit (diag/dcm-turnoff-right-limit.md).

After D1 turns off with Q1 OFF, sw is held by L and two OFF leaks (Q 2e-9 S, D1 1e-9 S): an RL
mode of tau = L*(g_Q + g_D) = 3e-13 s that ends, on the slow manifold, at v(sw) = v(vout)
(Σ di/dt = 0 at a one-inductor node). pwl kept i(L) pinned at its leak value and solved
v(sw) = 0 V at every turn-off (-14.68 V off v(vout)); the exact engine reads 0.0000 V.
pwl's row now publishes the leak current at the new voltages (KCL holds).
trbdf2 / esdirk43: the recorder's event row was the cascade's trapezoidal probe, part-way through
the mode or past it (the probe's reflection of the pre-event inductor voltage: v(sw) 24.78 V on a
24 V rail, which turned Q1's body diode on for a zero-time round; rows -18.4 .. +4.6 V off v(vout)).
A flip the probe's backward-Euler twin does not propose is held now, so the body diode never
conducts (no reverse current exists to turn it on). The in-loop event row is now the stored right
limit where it differs from the probe past the tolerance, with its capacitor currents (KCL holds);
result.events also takes the row's right state from result.right_limit_states at such an instant.
The in-loop window statistics follow (window average of v(sw) -0.75 % -> 2.4e-6 of dsed)."""
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim import _recorders


def _buck(rl=30.0):   # 24 V, 100 uH, 47 uF, RL, 100 kHz D = 0.5: DCM
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_mosfet("Q1", "vin", "sw")
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", rl)
    return b, p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)


_KW = [dict(engine="pwl", dt=1e-6), dict(engine="trbdf2"), dict(engine="trbdf2", integrator="esdirk43")]


@pytest.mark.parametrize("rl", [30.0, 100.0])
@pytest.mark.parametrize("kw", _KW)
def test_dcm_turn_off_never_turns_the_body_diode_on(kw, rl):
    b, fn = _buck(rl)
    d, q = b.switch_index_of("D1"), b.switch_index_of("Q1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-3, switch_fn=fn,
                       recorders=[p.Recorder("ev", [], event_rows=True)], **kw)
    ev = r.events
    # Q1's body diode (every switch but Q1 and D1): nothing drives sw above the rail
    body = [k for k in range(b.graph.num_switches) if k not in (d, q)]
    assert not np.any(ev.right_masks[:, body] & ~ev.left_masks[:, body])
    assert r.minmax("v(sw)")[1] < 24.0 * (1 + 1e-6)


@pytest.mark.parametrize("rl", [30.0, 100.0])
@pytest.mark.parametrize("kw", _KW)
def test_dcm_turn_off_right_limit_is_vout(kw, rl):
    b, fn = _buck(rl)
    col = {n: k for k, n in enumerate(b.state_var_names())}
    d, q = b.switch_index_of("D1"), b.switch_index_of("Q1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-3, switch_fn=fn,
                       recorders=[p.Recorder("ev", [], event_rows=True)], **kw)
    ev = r.events
    off = np.flatnonzero(ev.left_masks[:, d] & ~ev.right_masks[:, d] & ~ev.right_masks[:, q])
    assert off.size > 40
    gap = ev.right_states[off, col["V(sw)"]] - ev.right_states[off, col["V(vout)"]]
    assert np.max(np.abs(gap)) < 1e-3 * 24.0, (gap.min(), gap.max())


@pytest.mark.parametrize("kw", _KW)
def test_event_rows_take_the_stored_right_limit(kw, monkeypatch):
    """Event rows at an instant with a stored right limit (same mask) carry that limit; every
    other row, and every pwl row, is what the in-loop feed gave (built again without the
    stored limits and compared bit for bit)."""
    seen = []
    orig = _recorders.EventRows.from_feed.__func__

    def spy(cls, d, w, nb, result, rl=None):
        seen.append((d, w, nb, result, rl))
        return orig(cls, d, w, nb, result, rl)

    monkeypatch.setattr(_recorders.EventRows, "from_feed", classmethod(spy))
    b, fn = _buck(30.0)
    col = {n: k for k, n in enumerate(b.state_var_names())}
    d, q = b.switch_index_of("D1"), b.switch_index_of("Q1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-3, switch_fn=fn,
                       recorders=[p.Recorder("ev", [], event_rows=True)], **kw)
    ev = r.events
    (fd, w, nb, res, rl), = seen
    bare = type("R", (), dict(times=res.times, states=res.states,
                              switch_states=res.switch_states, right_limit_index=None))
    old = orig(_recorders.EventRows, fd, w, nb, bare, rl)
    for k in _recorders.EventRows._NAMES:
        if k != "right_states":
            assert np.array_equal(getattr(ev, k), getattr(old, k)), k
    at = np.isin(ev.t, np.asarray(r.times)[r.right_limit_index])
    assert np.array_equal(ev.right_states[~at], old.right_states[~at])
    if kw["engine"] == "pwl":
        assert np.array_equal(ev.right_states, old.right_states)
        return
    off = np.flatnonzero(ev.left_masks[:, d] & ~ev.right_masks[:, d] & ~ev.right_masks[:, q])
    assert off.size > 40 and at[off].all()
    gap = ev.right_states[off, col["V(sw)"]] - ev.right_states[off, col["V(vout)"]]
    # measured |gap| <= 3.6e-15 V (pwl and dsed read 0.000); 1e-9 V leaves a 2.8e5x margin,
    # the feed's probe rows were 4.7 .. 19.5 V off
    assert np.max(np.abs(gap)) < 1e-9, (gap.min(), gap.max())
    # the feed's own rows are the right limit too now (they were the probe, 4.7 .. 19.5 V off)
    old_gap = old.right_states[off, col["V(sw)"]] - old.right_states[off, col["V(vout)"]]
    assert np.max(np.abs(old_gap)) < 1e-9, (old_gap.min(), old_gap.max())


@pytest.mark.parametrize("rl", [30.0, 100.0])
@pytest.mark.parametrize("kw", _KW[1:])
def test_in_loop_window_statistics_start_from_the_right_limit(kw, rl):
    """The in-loop Recorder's window line after a turn-off starts from the event row: the probe
    made the window average of v(sw) -0.75 % low (RL 30) and the window max 24.0019 V on a 24 V
    rail. Oracle: the exact engine's average (dsed). Measured |rel| <= 2.4e-6 (trbdf2 RL 30) and
    0 (esdirk43); band 2e-5."""
    W = (5e-4, 1e-3)
    b, fn = _buck(rl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-3, switch_fn=fn,
                       recorders=[p.Recorder("w", ["v(sw)"], keep="every", windows=[W])], **kw)
        b2, fn2 = _buck(rl)
        ref = p.simulate(b2, t_end=1e-3, switch_fn=fn2, engine="dsed").avg("v(sw)", *W)
    w = r.recorded["w"].windows["v(sw)"]
    assert abs(w["avg"][0] - ref) <= 2e-5 * abs(ref), (w["avg"][0], ref)
    assert w["max"][0] <= 24.0 + 1e-6, w["max"][0]


def _boost():   # 12 V, 20 uH, 47 uF, 100 Ohm, 100 kHz D = 0.5: DCM
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 20e-6)
    b.add_mosfet("Q1", "sw", "gnd")
    b.add_diode("D1", "sw", "vout", 1e3, 1e-9)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 100.0)
    return b, p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)


@pytest.mark.parametrize("mk", [lambda: _buck(30.0), lambda: _buck(100.0), _boost],
                         ids=["buck30", "buck100", "boost"])
@pytest.mark.parametrize("kw", _KW[1:])
def test_res_avg_of_the_switch_node_meets_dsed(kw, mk):
    """res.avg of v(sw) over the stored rows. After a turn-off whose right limit is stored,
    trbdf2 stored the probe 1e-10 s later as a row. That probe was part-way through the leak
    mode: v(sw) 0.046 V under v(vout). The next step joined it by a line 1 us long. The row is
    no longer stored, so the line starts from the right limit. Oracle: dsed (and, for the boost,
    volt-second balance: avg v(sw) = 12 V). Before: trbdf2 -1.47e-4 (buck 30), -1.48e-4
    (buck 100), +7.4e-5 (boost). After: +2.5e-6 / +1.2e-6 / -8.9e-6. esdirk43 <= 1.7e-7 before
    and after. Band 2e-5."""
    W = (5e-4, 1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, fn = mk()
        a = p.simulate(b, t_end=1e-3, switch_fn=fn, **kw).avg("v(sw)", *W)
        b2, fn2 = mk()
        ref = p.simulate(b2, t_end=1e-3, switch_fn=fn2, engine="dsed").avg("v(sw)", *W)
    assert abs(a - ref) <= 2e-5 * abs(ref), (a, ref)
