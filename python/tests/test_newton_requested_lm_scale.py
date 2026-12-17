"""Requested LM finishes with plain steps at the plain exit's scale-relative residual
(update-3.0-follow-ups, wave 17 item 3). On the Shockley buck at Q1's turn-off (15 us) trbdf2
reached h_min: the Vin row's |b| was 8e10 (2L/h), the residual floor 0.30 A, the absolute
tol_res 1e-9 never met, and the damped steps stalled, so requested LM aborted the run where the
plain run converges. Oracle: KCL at the switch node with the known laws, row by row."""
import sys
import warnings
from pathlib import Path

import numpy as np

import pulsim as p

ROOT = Path(__file__).resolve().parents[2]


def _kcl_dv(b, r, IS=1e-9, VT=0.025852, GMIN=1e-12):
    vin, vs, iL = (np.asarray(x) for x in (r.v("vin"), r.v("sw"), r.i("L")))
    q = np.asarray(r.switch_states)[:, b.switch_index_of("Q1")].astype(bool)
    gq = np.where(q, 1e3, 1e-9)
    e = np.exp(np.minimum(-vs / VT, 700))
    kcl = gq * (vin - vs) + IS * (e - 1) - GMIN * vs - iL
    return np.abs(kcl) / (gq + IS * e / VT + GMIN)   # the switch node's implied voltage error


def test_requested_lm_runs_shockbuck_on_trbdf2():
    sys.path[:0] = [str(ROOT / "openspec/changes/update-linear-time-assembly/probes")]
    import golden_baseline as g  # noqa: PLC0415
    b, sw = g.shockley_buck()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine="trbdf2", switch_fn=sw, enable_newton_lm=True)
    assert r.times[-1] == 1e-3
    assert _kcl_dv(b, r).max() < 1e-9


def test_requested_lm_that_spends_its_budget_is_retaken_plain():
    """ll16 (closed-loop flyback) with requested LM aborted at 4.75e-5 s (trbdf2) and 2.08e-5 s
    (esdirk43): 50 damped iterations left 5.5e5 A at the drain where the plain run converges
    on the same step. A budget spent damped is now retaken plain from the solve's start
    state, as LM's floor is, and counted (newton.lm_plain_retakes; lm_floor_accepts stays 0).
    Oracle: the run without LM; the average output voltage agrees within 1e-6 relative
    (measured: averages agree to 7 digits; the rows differ by up to 8e-8 V on different time
    grids)."""
    import pytest  # noqa: PLC0415
    sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "benchmarks/tools")]
    import v1_reader  # noqa: PLC0415
    case = v1_reader.load(ROOT / "benchmarks/circuits/closed_loop/ll16_flyback_closed_loop.yaml")
    for kw in ({}, {"integrator": "esdirk43"}):
        avg = []
        for lm in (False, True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = case.run("trbdf2", enable_newton_lm=lm, **kw)
            t = np.asarray(r.times)
            avg.append(np.trapezoid(np.asarray(r.v("vout")), t) / (t[-1] - t[0]))
            if lm:
                assert r.newton.lm_plain_retakes > 0 and r.newton.lm_floor_accepts == 0, kw
        assert avg[1] == pytest.approx(avg[0], rel=1e-6), (kw, avg)
