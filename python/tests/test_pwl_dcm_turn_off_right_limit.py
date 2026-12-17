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
conducts (no reverse current exists to turn it on). The event row is still that probe (xfail
below): the right limit (result.right_limit_states) reads v(vout), but the recorder reads a
capacitor's current off the row through the probe's companion, which a held-state row breaks."""
import warnings

import numpy as np
import pytest

import pulsim as p


def _buck(rl=30.0):   # 24 V, 100 uH, 47 uF, RL, 100 kHz D = 0.5: DCM
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_mosfet("Q1", "vin", "sw")
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", rl)
    return b, p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)


_TR = pytest.mark.xfail(strict=False, reason="trbdf2's recorder event row is the cascade's "
                        "trapezoidal probe inside the 3e-13 s mode (update-3.0-follow-ups, wave 24)")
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
@pytest.mark.parametrize("kw", [_KW[0], pytest.param(_KW[1], marks=_TR), pytest.param(_KW[2], marks=_TR)])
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
