"""The exact engine under mode_selection='auto' (the next release's default; here given explicitly).

1. A located diode crossing stands over the LCP's selection when the settle's own test (the root's
   state and time error, F5 (b)) confirms it at every diode the selection departs on. The LCP reads
   the port at the located instant, where the fired diode still carries the root's residual (on the
   conductance three-phase bridge: +1.99e-4 A, 2.5 ns before the true zero, inside the band
   B = 8.9e-6 V of v_D = 8.9 mA); it kept that diode ON (or turned its leg partner ON to carry the
   residual), the next event was the drift out of the band at -B, and the bridge chattered until
   DiodeModeInconsistentError (-0.28 A). Not a regression: the merge-base f05ae370 and the release
   branch before the merge read the same -0.2825 A at 126.37 us with mode_selection='lcp'.
2. Owner (2026-12-01): under 'auto', a decision whose port problem has a gauge island is the
   settle's, counted in diagnostics['mode_selection']['gauge_settled']; 'lcp' keeps the refusal.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_gauge_islands as G  # noqa: E402

T = 0.04


def _sim(b, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, **kw)


def _bridge3(Ls, R, Lo, form="conductance"):
    b = p.CircuitBuilder()
    for ph, ang in (("a", 0.0), ("b", -2 * np.pi / 3), ("c", 2 * np.pi / 3)):
        b.add_sine_voltage_source("V" + ph, "s" + ph, "gnd", 0.0, 100.0, 50.0, ang)
        b.add_inductor("L" + ph, "s" + ph, ph, Ls)
        b.add_diode("Dt" + ph, ph, "p", 1e3, 1e-9, 0.0, 0.0, form=form)
        b.add_diode("Db" + ph, "n", ph, 1e3, 1e-9, 0.0, 0.0, form=form)
    b.add_resistor("R", "p", "m", R)
    b.add_inductor("Lo", "m", "n", Lo)
    return b


def _bridge1(Ls, R, Lo, form="conductance"):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "s", "gnd", 0.0, 100.0, 50.0, 0.0)
    b.add_inductor("La", "s", "a", Ls)
    for n, a, k in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, k, 1e3, 1e-9, 0.0, 0.0, form=form)
    b.add_resistor("R", "p", "m", R)
    b.add_inductor("Lo", "m", "n", Lo)
    return b


# six-pulse with two RL loads (both aborted before), single-phase with two (never did)
CLASS = {
    "six_pulse_RL": lambda: _bridge3(1e-3, 10.0, 50e-3),
    "six_pulse_RL_low_Ls": lambda: _bridge3(0.2e-3, 5.0, 10e-3),
    "six_pulse_RL_branch": lambda: _bridge3(1e-3, 10.0, 50e-3, form="branch"),
    "single_phase_RL": lambda: _bridge1(1e-3, 10.0, 50e-3),
    "single_phase_RL_low_L": lambda: _bridge1(0.3e-3, 20.0, 5e-3),
}


@pytest.mark.parametrize("name", sorted(CLASS))
def test_bridges_with_inductor_fed_turn_offs_run_and_agree_with_trbdf2(name):
    """Line currents at the exact run's own samples against trbdf2 at rtol 1e-10. The reference
    is read by linear interpolation, whose error on its interval k is at most h_k^2/8 * |i''|
    (i'' from the reference's own second differences); the bound is twice that (two resolutions)
    plus 1e-6 of the peak, away from each event by two reference steps (a commutation's kink is
    inside a reference interval there). Read: <= 0.47 of the bound on every circuit. A wrong mode
    misses by the diode law's whole current: the run aborted at -0.28 A / -1.36 A before."""
    ref = _sim(CLASS[name](), t_end=T, engine="trbdf2", rtol=1e-10, atol=1e-12)
    r = _sim(CLASS[name](), t_end=T, engine="exact", mode_selection="auto")
    assert r.diagnostics["mode_selection_auto"]["chosen"] == "lcp"
    assert isinstance(r.diagnostics["mode_selection"]["crossings_kept"], int)
    tr, t = np.asarray(ref.times), np.asarray(r.times)
    h = np.diff(tr)
    away = np.ones(len(t), bool)
    for e in np.asarray(r.event_times):
        away &= np.abs(t - e) > 2 * h.max()
    k = np.clip(np.searchsorted(tr, t[away]) - 1, 0, len(h) - 1)
    cols = ("La", "Lb", "Lc", "Lo") if name.startswith("six") else ("La", "Lo")
    for col in cols:
        ir = np.asarray(ref.i(col))
        d2 = np.abs(np.diff(np.diff(ir) / h)) / (0.5 * (h[1:] + h[:-1]))
        E = np.zeros(len(h))
        E[1:] = np.maximum(E[1:], h[1:] ** 2 / 8 * d2)
        E[:-1] = np.maximum(E[:-1], h[:-1] ** 2 / 8 * d2)
        err = np.abs(np.asarray(r.i(col))[away] - np.interp(t[away], tr, ir))
        assert np.all(err <= 2 * E[k] + 1e-6 * np.abs(ir).max()), (col, err.max())


@pytest.mark.parametrize("form", ["branch", "conductance"])
def test_fx7_bridge_runs_under_auto_within_the_rule_promise(form):
    """The release branch's F-X-7 bridge test (main's, 858ea10d) with the release defaults given
    explicitly (mode_selection='auto', output_rtol=1e-5); its bounds and their derivation are
    that test's: line currents 2e-5 A + output_rtol * range against pwl at dt 1e-7 with the
    restart rule and the split; bus 1e-2 V + output_rtol * (range p + range n)."""
    from tests.oracles import lcp_pulsim_bridge as B

    def run(**kw):
        return _sim(B.FAMILIES["bridge3_overlap"].builder(0.0, form=form), t_end=0.02, **kw)
    rt = 1e-5
    q = run(engine="pwl", dt=1e-7, discontinuity_restart=True, enable_substep_state_correction=True)
    r = run(engine="exact", output_rtol=rt, mode_selection="auto")
    og = r.diagnostics["output_grid"]
    assert not og["n_output_capped"] and not og["n_output_unbounded"] and og["output_budget_t"] is None
    v = p.with_event_limits(r)
    tg = np.linspace(0.0, 0.02, 4001)

    def at(x, y):
        return np.interp(tg, x.times, np.asarray(y))
    vp, vn = np.asarray(v.v("p")), np.asarray(v.v("n"))
    bus_tol = 1e-2 + rt * (np.ptp(vp) + np.ptp(vn))
    assert np.abs(at(v, vp - vn) - at(q, np.asarray(q.v("p")) - np.asarray(q.v("n")))).max() <= bus_tol
    for ph in "abc":
        iv = np.asarray(v.i("L" + ph))
        e = np.abs(at(v, iv) - at(q, q.i("L" + ph))).max()
        assert e <= 2e-5 + rt * np.ptp(iv), (ph, e)


def _loss_port_bridge():
    def tab():
        return p.LossTable(v_axis=[0.0, 10.0], i_axis=[0.0, 1.0], tj_axis=[25.0],
                           energy=np.zeros((2, 2, 1)))
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "a", 1e3, 1e-9)
    b.add_resistor("Ra", "a", "gnd", 10.0)
    for n, a, k in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, k, g_off=0.0, form="branch", R_on=G.R_ON)
    b.add_capacitor("C", "p", "n", 1e-6)
    b.add_resistor("R", "p", "n", 100.0)
    b.set_device_losses("D1", Tj=25.0, E_on=tab(), E_off=tab())
    fn = p.make_pwm_switch_fn(1e4, 0.5, b.switch_index_of("S"), b.graph.num_switches, 0.0)
    return b, {"switch_fn": fn}


GAUGE = {
    "single_phase": lambda: (G._bridge(), {}),
    "three_phase": lambda: (G._bridge3(), {}),
    "gated_loss_port": _loss_port_bridge,   # the gate edges move the mask: a fallback keeps them
}


@pytest.mark.parametrize("name", sorted(GAUGE))
def test_gauge_island_decisions_fall_back_to_the_settle_bit_for_bit(name):
    t_end = 3e-4 if name == "gated_loss_port" else 0.02
    b, kw = GAUGE[name]()
    a = _sim(b, t_end=t_end, engine="dsed", mode_selection="auto", **kw)
    b, kw = GAUGE[name]()
    s = _sim(b, t_end=t_end, engine="dsed", mode_selection="legacy", **kw)
    for attr in ("times", "states", "switch_states", "event_times"):
        assert np.array_equal(np.asarray(getattr(a, attr)), np.asarray(getattr(s, attr))), attr
    ms = a.diagnostics["mode_selection"]
    # every decision these circuits pose has a gauge island (the DC rail floats with the diodes
    # OFF): the LCP decided none, and the record says why
    assert ms["gauge_settled"] > 0 and ms["events"] == 0
    assert "gauge island" in ms["gauge_settled_reason"]
    with pytest.raises(p.UnsupportedError, match="gauge island"):
        b, kw = GAUGE[name]()
        _sim(b, t_end=t_end, engine="dsed", mode_selection="lcp", **kw)


def test_no_fallback_without_a_gauge_island():
    from tests.oracles import lcp_pulsim_bridge as B
    r = _sim(B.FAMILIES["bridge3_overlap"].builder(0.0, form="conductance"), t_end=0.02,
             engine="exact", mode_selection="auto")
    ms = r.diagnostics["mode_selection"]
    assert ms["gauge_settled"] == 0 and ms["gauge_settled_reason"] == "" and ms["events"] > 0
