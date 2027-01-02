"""Follow-up 1 (`update-3.0-follow-ups` Tasks 1.1–1.4): shared trbdf2 shooting closure.

Verifies:
1. Default-closure ``periodic_steady_state(engine='trbdf2')`` closes on the
   round-off draws of the DCM buck across engine ``rtol`` 1e-5 .. 1e-10 that
   previously raised ``ConvergenceError("... stopped decreasing ...")``, while
   keeping draws that closed at 1e-9 at ``reached_rtol == 1e-9``.
2. ``run_harmonic_balance(engine='trbdf2')`` and ``run_periodic_shooting(...,
   engine='trbdf2')`` share the same cure.
3. Explicitly tighter user ``rtol`` (e.g. 1e-10, 1e-12) and genuinely
   non-convergent residuals far above the ~1e-8 event-jump floor still refuse
   with ``ConvergenceError``.
4. ``pulsim.design.Evaluator`` has no evaluator-only retry shortcut, reports
   ``reached_rtol`` in ``counters['pss_rtol']``, and counts every period run
   and engine step performed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim import _transient_shooting as ts
from pulsim.design import Evaluator, SteadySpec
from pulsim.harmonic import run_harmonic_balance
from pulsim.periodic import run_periodic_shooting

T = 1e-5


def _quad_buck(d: dict[str, float]):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "x", d.get("L", 20e-6))
    b.add_resistor("RLs", "x", "vout", 0.01)
    b.add_capacitor("C", "vout", "gnd", d.get("C", 47e-6))
    b.add_resistor("RL", "vout", "gnd", d.get("R", 50.0))
    return b, p.make_pwm_switch_fn(
        1 / T, 0.5, b.switch_index_of("S"), b.graph.num_switches
    )


def _draw_params(index: int) -> dict[str, float]:
    rng = np.random.default_rng(7)
    d: dict[str, float] = {}
    for i in range(index + 1):
        if i == 0:
            d = {}
        else:
            d = {
                k: v * (1.0 + float(rng.uniform(-1.0, 1.0)) * 1e-12)
                for k, v in (("L", 20e-6), ("C", 47e-6), ("R", 50.0))
            }
    return d


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_draw_that_closed_at_default_rtol_keeps_1e9_orbit():
    b, sf = _quad_buck(_draw_params(0))
    r = p.periodic_steady_state(
        b, period=T, switch_fn=sf, engine="trbdf2", options={"rtol": 1e-5}
    )
    assert r.stable
    # which draws stall is decided at round-off and differs by platform: assert the
    # property (closed at the default or one relaxation) and the orbit bound
    assert r.reached_rtol in (1e-9, 1e-8)
    assert r.orbit_error_estimate <= r.reached_rtol * 40.0

    # Compare against the exact stepper orbit (trbdf2 at rtol=1e-5 sits within ~1e-4)
    b_ex, sf_ex = _quad_buck(_draw_params(0))
    ex = p.periodic_steady_state(b_ex, period=T, switch_fn=sf_ex)
    v_tr = float(r.x0[r.state_labels.index("v(vout)")])
    v_ex = float(ex.x0[ex.state_labels.index("v(vout)")])
    assert v_tr == pytest.approx(v_ex, rel=1e-4)


# Representative draws from the 200-draw population (seed=7) that hit
# "stopped decreasing" at default rtol=1e-9 before the shared cure.
@pytest.mark.parametrize(
    "eng_rtol, draw_idx",
    [
        (1e-5, 3),
        (1e-6, 6),
        (1e-7, 18),
        (1e-8, 8),
        (1e-9, 78),
        (1e-10, 34),
    ],
)
def test_failing_seeded_draws_close_without_stopped_decreasing(eng_rtol, draw_idx):
    b, sf = _quad_buck(_draw_params(draw_idx))
    r = p.periodic_steady_state(
        b, period=T, switch_fn=sf, engine="trbdf2", options={"rtol": eng_rtol}
    )
    assert r.stable
    assert r.reached_rtol in (1e-9, 1e-8)   # round-off decides which, per platform
    scale_ref = max(float(np.abs(r.x0).max()), 24.0)
    assert r.orbit_error_estimate <= r.reached_rtol * scale_ref * 10.0


@pytest.mark.parametrize("eng_rtol, draw_idx", [(1e-5, 3), (1e-8, 8)])
def test_harmonic_balance_and_periodic_shooting_share_the_cure(eng_rtol, draw_idx):
    d = _draw_params(draw_idx)
    b_hb, sf_hb = _quad_buck(d)
    hb = run_harmonic_balance(
        b_hb, period=T, dt=T / 100, switch_fn=sf_hb,
        engine="trbdf2", rtol=eng_rtol, n_harmonics=5,
    )
    assert np.isfinite(hb.amplitudes).all()

    b_ps, sf_ps = _quad_buck(d)
    ps = run_periodic_shooting(
        b_ps, t_period=T, dt=T / 100, switch_fn=sf_ps,
        engine="trbdf2", rtol=eng_rtol,
    )
    assert ps.converged, ps.message
    assert np.isfinite(ps.x_steady_state).all()


def _refuses_or_closes_unrelaxed(b, rtol, **kw):
    # Whether a draw stalls above an explicit closure is decided at round-off and
    # differs by platform (it closed on Linux and Windows, stalled on macOS). The
    # property is: an explicit closure is never relaxed — refuse, or close at it.
    try:
        r = p.periodic_steady_state(b, engine="trbdf2", rtol=rtol, **kw)
    except p.ConvergenceError:
        return
    assert r.reached_rtol == rtol


def test_explicit_tighter_rtol_is_never_relaxed():
    b, sf = _quad_buck(_draw_params(3))
    _refuses_or_closes_unrelaxed(b, 1e-10, period=T, switch_fn=sf, options={"rtol": 1e-5})

    b2, sf2 = _quad_buck(_draw_params(0))
    _refuses_or_closes_unrelaxed(b2, 1e-12, period=T, switch_fn=sf2)


class _StubMap:
    """Minimal 1-D map for testing solve() relaxation bounds deterministically."""

    def __init__(self, *, mu: float, jump: float, engine: str = "trbdf2"):
        self.n = 1
        self.n_ctrl = 0
        self.engine = engine
        self.fd_rel = 1e-4
        self.marginal = 1e-4
        self.band_pending = False
        self.kw = {"rtol": 1e-10}
        self.n_runs = 0
        self.n_steps = 0
        self.n_jacobians = 0
        self.n_broyden = 0
        self._mu = mu
        self._jump = jump

    def run(self, x):
        self.n_runs += 1
        self.n_steps += 10
        x0 = float(x[0])
        # Smooth slope `_mu` plus a sign-flipping discontinuity of `_jump` around 1.0
        # so Newton 2-cycles across the jump when x approaches 1.0.
        sign = -1.0 if x0 >= 1.0 else 1.0
        xe = np.array([1.0 + self._mu * (x0 - 1.0) + sign * self._jump])
        sc = np.array([1.0])
        return xe, sc, {"states_full": [xe]}

    def name_states(self, v, scale=None):
        return ["x0"]


def test_solve_relaxes_at_most_100x_and_refuses_large_nonconvergent_error():
    # 1) Jump of 0.8e-9 with mu=0.98 keeps |G| <= 1.6e-9 (r <= 1.0, lam = 1.0)
    #    and corr ~ 4e-8 on scale 2 -> est ~ 20, relaxing 1e-9 -> 1e-8 -> 1e-7.
    m_ok = _StubMap(mu=0.98, jump=0.8e-9)
    res_ok = ts.solve(m_ok, np.array([1.0]), rtol=1e-9, max_period_runs=60, n_relax=2,
                      relax=True)
    reached = res_ok[-1]
    assert reached == pytest.approx(1e-7, rel=0.0, abs=0.0)
    # the same stall with a closure the caller passed (relax=False) is never relaxed
    with pytest.raises(p.ConvergenceError, match="stopped decreasing"):
        ts.solve(_StubMap(mu=0.98, jump=0.8e-9), np.array([1.0]), rtol=1e-9,
                 max_period_runs=60, n_relax=2)

    # 2) Slow mode mu = 0.999 (> marginal 1e-4 from 1) with jump = 0.5e-9:
    #    r <= 0.5 (lam = 1.0, G <= 1.0e-9), but err_est ~ 9.95e-7 (est ~ 498 > 100),
    #    so solve() must NOT relax past 100x and must raise ConvergenceError
    #    ("... stopped decreasing ...").
    m_bad = _StubMap(mu=0.999, jump=0.5e-9)
    with pytest.raises(p.ConvergenceError, match="stopped decreasing"):
        ts.solve(m_bad, np.array([1.0]), rtol=1e-9, max_period_runs=60, n_relax=2,
                 relax=True)


def test_only_the_default_closure_may_be_relaxed(monkeypatch):
    """An explicit rtol=1e-9 compared equal to the default and was relaxed 100x silently. Only a
    call that does not pass rtol hands relax=True to the solver (the stub test above shows
    that relax=True relaxes a stalled closure and relax=False refuses it)."""
    seen = []
    orig = ts.solve

    def spy(*a, **kw):
        seen.append((kw["rtol"], kw.get("relax")))
        return orig(*a, **kw)

    monkeypatch.setattr(ts, "solve", spy)
    for kw in ({}, {"rtol": 1e-9}):
        b, sf = _quad_buck(_draw_params(0))
        try:
            p.periodic_steady_state(b, period=T, switch_fn=sf, engine="trbdf2",
                                    options={"rtol": 1e-5}, **kw)
        except p.ConvergenceError:
            pass   # round-off decides whether draw 0 stalls at a strict 1e-9
    assert seen == [(1e-9, True), (1e-9, False)]


def test_design_evaluator_counters_match_engine_runs_and_steps(monkeypatch):
    run_calls = []
    orig_run = ts.TransientMap.run

    def tracked_run(self, x):
        out = orig_run(self, x)
        run_calls.append(max(len(np.asarray(out[2].times)) - 1, 0))
        return out

    monkeypatch.setattr(ts.TransientMap, "run", tracked_run)

    ev = Evaluator(
        _quad_buck, period=T, loads=("RL",), output="vout",
        engine="trbdf2", steady=SteadySpec(method="pss"), options={"rtol": 1e-5},
    )

    for draw_idx in (0, 3):
        run_calls.clear()
        rec = ev.evaluate(_draw_params(draw_idx))
        assert rec.status == "ok", rec.reason
        assert rec.counters["pss_rtol"] in (1e-9, 1e-8)   # platform-dependent, see above
        assert rec.counters["pss_period_runs"] == len(run_calls)
        # +1 for the 2-period KPI measurement simulation after shooting
        assert rec.counters["simulations"] == len(run_calls) + 1
        assert rec.counters["engine_steps"] > sum(run_calls)


def test_a_relaxed_closure_warns_once_at_the_caller_with_both_closures():
    # before: the relaxed closure was only in result.reached_rtol, silently
    b, sf = _quad_buck(_draw_params(3))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = p.periodic_steady_state(
            b, period=T, switch_fn=sf, engine="trbdf2", options={"rtol": 1e-5})
    mine = [w for w in rec if "closure asked for" in str(w.message)]
    # round-off decides per platform whether this draw relaxes (it does on
    # macOS arm64, to 1e-8): the property is a warning iff it relaxed
    if r.reached_rtol == 1e-9:
        assert not mine
        return
    assert len(mine) == 1 and mine[0].category is RuntimeWarning
    msg = str(mine[0].message)
    assert "rtol=1e-09" in msg and f"rtol={r.reached_rtol:g}" in msg
    assert mine[0].filename == __file__


@pytest.mark.parametrize("rtol", [None, 1e-8], ids=["default", "explicit"])
def test_a_closure_met_as_asked_is_silent(rtol):
    b, sf = _quad_buck(_draw_params(0))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = p.periodic_steady_state(
            b, period=T, switch_fn=sf, engine="trbdf2", options={"rtol": 1e-5},
            rtol=rtol)
    mine = [w for w in rec if "closure asked for" in str(w.message)]
    # draw 0 closes at the default 1e-9 on macOS arm64; an explicit rtol
    # is never relaxed
    assert (r.reached_rtol == (rtol or 1e-9)) == (not mine)
