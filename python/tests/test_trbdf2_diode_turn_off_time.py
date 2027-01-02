"""TR-BDF2: a diode turn-off is located where the run's own trajectory has
zero current, so its time error is the trajectory's error over the current's
slope; and the step after the landing carries no reverse current.

A diode in parallel with a 5 mOhm path carries a decaying inductor current
(L = 100 uH, 10 Ohm, 24 V against an initial 1.517 A) that crosses zero at a
closed-form time. Step ceiling 1 us, so the steps are the tolerance's.
Measured 2026-12-03 (macOS arm64): the located turn-off is 1.4e-10 s /
1.0e-11 s off the closed form at rtol 1e-5 / 1e-7 (bounds 2.7e-9 / 1.0e-10).
A turn-off read from `switch_states` alone lands one step later (its landing
row is the left limit, the new state shows on the next row): 1.27e-7 /
4.4e-8 s, 48x / 430x the bound.
"""
import math

import numpy as np
import pytest

import pulsim as p

L, R, V, I0, G = 100e-6, 10.0, 24.0, 1.517, 200.0
G_OFF = 1e-6


def _circuit():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vs", "s", "gnd", V)
    b.add_diode("D", "gnd", "p", G, G_OFF)
    b.add_resistor("Rp", "gnd", "p", 1.0 / G)
    b.add_inductor("L", "p", "m", L, I0)
    b.add_resistor("R", "m", "s", R)
    return b


def _t_off():
    # both parallel paths conduct until the current's zero: R_t = R + 1/(2G)
    rt = R + 1.0 / (2.0 * G)
    # time of the zero, and di/dt there (-(V/R_t)/tau = -V/L)
    return L / rt * math.log((I0 + V / rt) / (V / rt)), -V / L


@pytest.mark.parametrize("rtol", [1e-5, 1e-7])
def test_turn_off_time_against_closed_form(rtol):
    atol = 1e-8
    r = p.simulate(_circuit(), t_end=10e-6, engine="trbdf2", dt=1e-6, rtol=rtol,
                   atol=atol)
    t_true, slope = _t_off()
    ev = [e.t_estimated for e in r.commutation_events if not e.new_state]
    assert len(ev) == 1
    t = np.asarray(r.times)
    n = int(np.searchsorted(t, ev[0]))
    # each step's local current error is within its tolerance (atol + rtol*I0;
    # one state, so the controller's RMS norm is that state's) and on this
    # decay they add up: the trajectory's current error at the zero is at
    # most ~n of them, the time error that over |slope|. Doubled, plus two
    # cross-platform spreads on an event time (2e-8 relative each).
    bound = 2.0 * n * (atol + rtol * I0) / abs(slope) + 4e-8 * t_true
    assert abs(ev[0] - t_true) <= bound, (ev[0], t_true, bound)


def test_no_reverse_current_after_the_landed_turn_off():
    r = p.simulate(_circuit(), t_end=10e-6, engine="trbdf2", dt=1e-6)
    t = np.asarray(r.times)
    t_e = [e.t_estimated for e in r.commutation_events if not e.new_state][0]
    i_d = np.asarray(r.i("D"))[t > t_e]
    v_max = float(np.abs(np.asarray(r.v("p"))).max())
    # OFF it carries g_off * v_D only (a step taken ON past the zero would
    # carry half the inductor's reverse current, ~-1e-2 A on the next row)
    assert i_d.min() >= -2.0 * G_OFF * v_max, (i_d.min(), G_OFF * v_max)


# ---- the stored result shows each diode event at its located time ----
# Every diode event of the variable-step engine stores a right limit
# (result.right_limit_*): the cascade's settled post-event state and its
# mask, beside the landing row (the left limit). Before, the new state first
# showed on the next row, one accepted step later (1.35e-7 s on
# full_bridge_dc; 1.5e-6 s median on diode_bridge_rectifier).

def _rectifier():
    # half-wave, capacitor input: a turn-on (current jumps) and a turn-off
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "gnd", 0.0, 10.0, 1e3)
    b.add_resistor("Rs", "s", "a", 1.0)
    b.add_inductor("Ls", "a", "k", 10e-6)
    b.add_diode("D", "k", "out", 1e3, 1e-9)
    b.add_capacitor("C", "out", "gnd", 100e-6)
    b.add_resistor("RL", "out", "gnd", 20.0)
    return b


def _bridge():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "gnd", 0.0, 325.0, 50.0)
    b.add_resistor("Rs", "s", "a", 0.5)
    b.add_inductor("Ls", "a", "ac1", 1e-3)
    for nm, a, c in (("D1", "ac1", "dp"), ("D2", "gnd", "dp"),
                     ("D3", "dn", "ac1"), ("D4", "dn", "gnd")):
        b.add_diode(nm, a, c, 1e3, 1e-9)
    b.add_capacitor("C", "dp", "dn", 470e-6)
    b.add_resistor("RL", "dp", "dn", 100.0)
    b.add_resistor("Rtie", "dn", "gnd", 1e6)
    return b


def _full_bridge_dc():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(root / "tools"), str(root)]
    pytest.importorskip("yaml")
    import v1_reader
    return v1_reader.load(root / "circuits/switching/isolated/full_bridge_dc.yaml").run("trbdf2")


RUNS = {
    "closed_form_turn_off": lambda: p.simulate(_circuit(), t_end=10e-6, engine="trbdf2", dt=1e-6),
    "rectifier": lambda: p.simulate(_rectifier(), t_end=3e-3, engine="trbdf2"),
    "floating_bridge": lambda: p.simulate(_bridge(), t_end=20e-3, engine="trbdf2"),
    "full_bridge_dc": _full_bridge_dc,
}


@pytest.mark.parametrize("name", list(RUNS))
def test_rows_show_each_diode_event_at_its_located_time(name):
    from pulsim._result_views import with_right_limits
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = RUNS[name]()
    t = np.asarray(r.times)
    S = np.asarray(r.switch_states, dtype=bool)
    assert r.right_limit_index is not None, "no right limit stored at the diode events"
    v = with_right_limits(r)
    tv = np.asarray(v.times)
    Sv = np.asarray(v.switch_states, dtype=bool)
    # the view only inserts rows: minus them it is the stored result
    ins = np.zeros(tv.size, dtype=bool)
    ins[np.asarray(r.right_limit_index) + 1 + np.arange(len(r.right_limit_index))] = True
    assert np.array_equal(tv[~ins], t)
    assert np.array_equal(np.asarray(v.states)[~ins], np.asarray(r.states))
    kinds = set()
    n = 0
    for e in r.commutation_events:
        k = int(np.searchsorted(t, e.t_estimated))
        if k >= t.size - 1 or t[k] != e.t_estimated:
            continue   # an event not at a stored row (none measured)
        n += 1
        kinds.add(bool(e.new_state))
        j = int(np.searchsorted(tv, e.t_estimated))
        # the row after the event's row is its right limit, one ulp later,
        # in the new mode: the event reads at its located time
        assert tv[j + 1] == np.nextafter(e.t_estimated, np.inf), (e.t_estimated, tv[j + 1])
        assert not np.array_equal(Sv[j + 1], Sv[j]), e.t_estimated
    assert n == len(r.commutation_events) and n > 0
    if name in ("rectifier", "floating_bridge"):
        assert kinds == {True, False}   # turn-ons and turn-offs
    # the step after each right limit was solved in the right limit's mode
    rl_sw = np.asarray(r.right_limit_switch_states, dtype=bool)
    for jj, k in enumerate(np.asarray(r.right_limit_index)):
        if k + 1 < t.size:
            assert np.array_equal(rl_sw[jj], S[k + 1]), (t[k], rl_sw[jj], S[k + 1])


def test_losses_start_the_step_after_a_diode_event_from_its_row(monkeypatch):
    # The diode-event right limits are for the trace: the loss readers keep
    # the stored row as the step's start (step_start_limits). Started from
    # the right limit, D1's P_avg on diode_bridge_rectifier moves 3.4x
    # further from the exact engine (2.2e-5 -> 7.6e-5 relative, measured
    # 2026-12-03); asserted at half that ratio. Compared at interp_tol=0:
    # with the stage-point test (3.2) the steps after each turn-on are short
    # enough that the two starts read alike (5.44e-5 / 5.51e-5), so the
    # contrast this test pins is the 3.1 step control's.
    import sys
    import warnings
    from pathlib import Path
    import pulsim._result_views as views
    root = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(root / "tools"), str(root)]
    pytest.importorskip("yaml")
    import v1_reader
    case = v1_reader.load(root / "circuits/diodes/diode_bridge_rectifier.yaml")

    def p_avg(engine, origins_unknown=False):
        b, sf, _ = case.build()
        kw = {} if sf is None else {"switch_fn": sf}
        if engine == "trbdf2":
            kw["interp_tol"] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=case.t_end, engine=engine, **kw)
        if origins_unknown:   # past the gate_edge_right_limits == 0 shortcut
            r.right_limit_index = r.right_limit_index
            r._diode_state_cache = None   # built inside simulate() under the shortcut
        return {e["name"]: e["P_avg"] for e in p.device_loss_summary(b, r)}["D1"]

    ref = p_avg("dsed")
    kept = abs(p_avg("trbdf2") - ref)
    assert abs(p_avg("trbdf2", True) - ref) == kept   # the time filter agrees
    monkeypatch.setattr(views, "step_start_limits", lambda result, idx: None)
    from_rl = abs(p_avg("trbdf2", True) - ref)
    assert kept * 1.7 < from_rl, (kept / abs(ref), from_rl / abs(ref))


def test_right_limit_origin_count():
    # gate_edge_right_limits: the right limits a step starts from (a gate edge's, a
    # start settle's or a chatter break's); the readers skip the arrays when it is 0
    # (every one a diode landing's). The rectifier has no gate: its one is its start
    # settle's, on row 0 (with edge_limits=True, opt-in; by default 0, as before); the
    # all-diode-landing case (== 0) is pinned by test_loss_window.py.
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        assert RUNS["rectifier"]().gate_edge_right_limits == 0
        r = p.simulate(_rectifier(), t_end=3e-3, engine="trbdf2", edge_limits=True)
    assert r.right_limit_index is not None and len(r.right_limit_index) > 0
    assert r.gate_edge_right_limits == 1
    assert list(r.right_limit_index).count(0) == 1   # the start settle's row
    r.right_limit_index = r.right_limit_index   # set from Python: origins unknown
    assert r.gate_edge_right_limits == -1
    assert p.simulate(_rectifier(), t_end=1e-3, engine="pwl", dt=1e-6).gate_edge_right_limits == -1
