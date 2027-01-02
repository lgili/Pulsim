"""trbdf2 gate-edge right limits (update-3.0-follow-ups 13.18, 13.19, edge_limits short probe).

Every oracle is engine-free (closed form at t_e+, where inductor currents are continuous).
Bands are properties or relative widths >= 1e-6; none is a bit-exact float.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path[:0] = [str(BENCH), str(BENCH / "tools")]

import pulsim as p  # noqa: E402
import v1_reader  # noqa: E402

LL13 = BENCH / "circuits/switching/isolated/ll13_active_clamp_forward.yaml"

_BOOST = """schema: pulsim-v1
version: 1
benchmark: {{id: q, validation: {{type: none}}}}
simulation: {{tstart: 0.0, tstop: 60e-6, dt: 0.05e-6, uic: true}}
components:
  - {{type: voltage_source, name: Vin, nodes: [vin, 0], waveform: {{type: dc, value: {vin}}}}}
  - {{type: inductor, name: L1, nodes: [vin, drain], value: {ind}}}
  - {{type: vcswitch, name: S1, nodes: [ctrl, drain, 0], v_threshold: 6.0, ron: 0.02, roff: 1e7}}
  - {{type: voltage_source, name: Vg, nodes: [ctrl, 0], waveform: {{type: pwm, v_high: 12.0, v_low: 0.0, frequency: 50000, duty: 0.1, dead_time: 0.0, phase: 0.0}}}}
  - {{type: diode, name: Dc, nodes: [drain, cl], is: 1e-12, n: 1.2}}
  - {{type: resistor, name: Rs, nodes: [cl, 0], value: 1e4}}
"""
BOOSTS = {"5kV": ("5.0e3", "50u"), "20V": ("20.0", "20u")}


def _clamp_te_plus(i0, IS=1e-12, N=1.2, VT=0.025852, RS=1e4, ROFF=1e7):
    """Drain voltage just after turn-off: i0 = v/R_off + i_D, v = N VT ln(1 + i_D/I_S) + Rs i_D."""
    lo, hi = 0.0, i0
    for _ in range(200):
        iD = 0.5 * (lo + hi)
        v = N * VT * math.log1p(iD / IS) + RS * iD
        lo, hi = (lo, iD) if v / ROFF + iD > i0 else (iD, hi)
    return v


def _run(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return v1_reader.load(path).run("trbdf2", **kw)


@pytest.mark.parametrize("boost", sorted(BOOSTS))
@pytest.mark.parametrize("kw", [{}, {"rtol": 1e-6}, {"rtol": 1e-8}, {"tol_newton_dx": 1e-13},
                                {"rtol": 1e-8, "tol_newton_dx": 1e-13}])
def test_13_18_boost_turn_off_keeps_its_right_limit(tmp_path, boost, kw):
    """The first row after each S1 turn-off is the closed-form t_e+ (the 5 ns mode is not stepped over).

    Measured: first row within 5.6e-14 s of the edge; rel error 2.0e-6 (5 kV) and 8.4e-6 (20 V).
    Band: 1e-13 s and rel 1e-4, i.e. >= 12x the worst error (the oracle's own VT guess is ~1e-5).
    """
    f = tmp_path / "boost.yaml"
    f.write_text(_BOOST.format(vin=BOOSTS[boost][0], ind=BOOSTS[boost][1]))
    r = _run(f, **kw)
    assert r._trbdf2_stats["n_probe_newton_retries"] == 0
    t, v, i = np.asarray(r.times), np.asarray(r.v("drain")), np.asarray(r.i("L1"))
    for te in (2e-6, 22e-6, 42e-6):
        a = np.where(np.abs(t - te) <= 1e-15)[0][-1]
        assert t[a + 1] - te < 1e-13
        assert v[a + 1] == pytest.approx(_clamp_te_plus(abs(i[a])), rel=1e-4)


def _ll13(k, **kw):
    """ll13 with C_clamp moved by k ulp (draws that make the edge probe climb its retake ladder)."""
    orig = p.CircuitBuilder.add_capacitor

    def wrap(self, *a, **kk):
        a = list(a)
        if a[0] == "C_clamp":
            a[3] = a[3] * (1.0 + k * 2.2e-16)
        return orig(self, *a, **kk)

    p.CircuitBuilder.add_capacitor = wrap
    try:
        return _run(LL13, **kw)
    finally:
        p.CircuitBuilder.add_capacitor = orig


def _te_plus(r, a):
    """Drain voltage at t_e+ from the left-limit row a: both switches at R_off = 1e7 Ohm (g = 1e-7 S)."""
    i = lambda n: np.asarray(r.i(n))[a]  # noqa: E731
    return (i("Lleak_prim") - i("Lm_core") - i("Lsec") + 1e-7 * np.asarray(r.v("clamp_node"))[a]) / 2e-7


@pytest.mark.parametrize("k", [-12, -4, 0, 4, 12])
def test_13_19_ll13_rows_above_1e8_are_the_fast_mode(k):
    """Rows above 1e8 V are the model's own L/R_off turn-off mode, not a defect.

    Property: only on the drain, each cluster within 2 tau (tau = 1.6e-13 s) of its edge, and no row
    above that edge's closed-form t_e+. Measured: span <= 2.55e-13 s, peak/t_e+ <= 0.979.
    """
    r = _ll13(k)
    t, vd = np.asarray(r.times), np.asarray(r.v("drain"))
    assert np.array_equal(np.abs(np.asarray(r.states)).max(1) > 1e8, np.abs(vd) > 1e8)
    idx = np.where(np.abs(vd) > 1e8)[0]
    assert len(idx) > 0
    clusters = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    assert len(clusters) >= 12
    for c in clusters:
        a = c[0] - 1
        assert t[c[-1]] - t[a] < 3.2e-13
        assert np.abs(vd[c]).max() <= abs(_te_plus(r, a)) * (1 + 1e-6)


@pytest.mark.parametrize("k", [0, 12])  # k = 12 is a draw whose edge probe retakes at 2x
def test_edge_limits_ll13_right_limit_is_the_roff_cut_state(k):
    """With edge_limits=True the megavolt right limits equal v = I R_off at the dead-time edges.

    Measured: worst rel 2.3e-4 (7.4e-5 .. 2.3e-4), 14 of 14 edges stored, 0 fallbacks. Under round-off
    fuzz seed 58 one limit (9.5 us) reads 2.8 % low: its probe lands h ~ 0.03 tau into the 1.6e-13 s decay.
    Band: rel 0.1 (the left limit is ~1 V, so a refusal-worthy wrong state would be off by orders).
    """
    r = _ll13(k, edge_limits=True)
    X, RS = np.asarray(r.states), np.asarray(r.right_limit_states)
    D = int(np.argmax((X == np.asarray(r.v("drain"))[:, None]).all(0)))
    n = 0
    for j, a in enumerate(np.asarray(r.right_limit_index)):
        if np.asarray(r.right_limit_switch_states)[j].any():
            continue
        vo = _te_plus(r, int(a))
        if abs(vo) > 200:
            n += 1
            assert RS[j][D] == pytest.approx(vo, rel=0.1)
    assert n >= 12
