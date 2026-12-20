"""The exact engine's cut-set record on coupled windings books the energy the
cut destroys, mutual terms included.

A switch that opens a winding while another winding of the same core carries
current conserves the core's flux: the open winding's current goes to zero,
the others keep their flux linkage, and the leakage energy ½·i_p²/(L⁻¹)_pp
(½(1 − k²)·L_p·i_p² for two windings) is destroyed whatever the other windings
carried. Before the fix the record's dW was the energy of
diag(L) only, 17x the closed form on this circuit (9.48e-4 J for 5.46e-5 J).

An event settled in several projection rounds is one record whose dW is the
whole collapse, W(pre-edge) − W(post-edge): a round whose move fell under the
record's significance floor used to be left out of it (the forward converter's
0.36 A secondary residue, 1.3e-5 J, 3.3 % of the event).
"""
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"

LP = LS = 200e-6
K = 0.95
F, D = 100e3, 0.4
T_CUT = D / F


def _run(windings):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    if windings == 2:
        b.add_transformer("T1", "vin", "sw_pri", "gnd", "sec", L_p=LP, L_s=LS, k=K)
        names = ["T1.p", "T1.s"]
    else:   # three windings, the two secondaries loaded: every pair coupled
        kk = [[1, K, K], [K, 1, K], [K, K, 1]]
        b.add_multi_winding_transformer("T1", [("vin", "sw_pri", LP), ("gnd", "sec", LS), ("gnd", "sec2", LS)], kk)
        b.add_resistor("Rs2", "sec2", "gnd", 20.0)
        names = ["T1.w0", "T1.w1", "T1.w2"]
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_resistor("Rs", "sec", "gnd", 10.0)
    sw = p.make_pwm_switch_fn(F, D, b.switch_index_of("Q1"), b.graph.num_switches)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=T_CUT + 1e-6, engine="dsed", switch_fn=sw)
    n = len(names)
    L = np.full((n, n), K * LP)
    np.fill_diagonal(L, LP)
    return res, np.vstack([np.asarray(res.i(s)) for s in names]), L, caught


@pytest.mark.parametrize("windings", [2, 3])
def test_cut_set_dW_matches_the_stored_energy_drop(windings):
    res, cur, L, caught = _run(windings)
    cuts = [r for r in res.reinit_records if r.kind == "cut_set"]
    assert len(cuts) == 1 and cuts[0].t == pytest.approx(T_CUT, abs=1e-15)
    rec = cuts[0]
    t = np.asarray(res.times)
    j0 = int(np.nonzero(t == rec.t)[0][-1])   # the left limit, stored at the edge
    j1 = j0 + 1                               # the right limit, 2 ps later
    assert t[j1] - rec.t < 1e-11
    ip = cur[0, j0]
    # the other windings keep their flux linkage: dW = ½ i_p² (L_pp − L_ps L_ss⁻¹ L_sp) = ½ i_p² / (L⁻¹)_pp,
    # ½(1 − k²) L_p i_p² for two windings, independent of the secondaries' currents
    closed = 0.5 * ip * ip / np.linalg.inv(L)[0, 0]
    W = 0.5 * np.einsum("it,ij,jt->t", cur, L, cur)
    drop = W[j0] - W[j1]
    assert abs(cur[1, j0]) > 1.0   # the secondary conducts at the cut: the mutual term matters
    # closed form from the same left-limit state, which takes i_p to exactly 0: the cut leaves
    # i_p ~ 5e-8 A (Q1's g_off), moving dW by ~ i_res / i_p ~ 2e-8 (4e-9 measured); 1e-6 is 50x that
    assert rec.dW == pytest.approx(closed, rel=1e-6)
    # the rows' drop also holds the 2 ps of flow past the edge: <= ~100 W x 2 ps = 2e-10 J, 4e-6 of dW
    assert drop == pytest.approx(closed, rel=1e-4)
    # the user-facing warning reads the record (4 significant digits)
    msg = [str(w.message) for w in caught if "destroyed" in str(w.message)]
    assert msg, "the cut's energy warning is emitted"
    got = float(re.search(r"destroyed ([0-9.eE+-]+) J", msg[0]).group(1))
    assert got == pytest.approx(closed, rel=1e-3)


def test_a_dt_run_cuts_the_forward_converter_as_the_run_without_a_grid():
    """forward_converter.yaml at its dt = 1e-7: at each switch-off the primary is cut; the
    secondary takes over ~0.34 A (2.4 ps later) and D_rect turns it off in ~3.6 ns, a
    resolved transient. With dt the event projection used to collapse that transient too
    (100/dt_max = 1e9 /s) and book the whole transformer energy to the cut (4.6e-5 J for
    1.15e-6 J at 8 us), so the rectifier's loss read 87 % low. Oracle: the same circuit
    without a grid, whose records read the same dW to 7 digits (rel 1e-6 here). The rows
    no longer bracket the record alone: the open switch's g_off carries ~1e5 W through
    the 1.25 ps to the next row (1.44e-6 J of row drop for 1.15e-6 J at 8 us)."""
    pytest.importorskip("yaml")
    sys.path[:0] = [str(BENCH / "tools"), str(BENCH)]
    import v1_reader  # noqa: PLC0415

    case = v1_reader.load(BENCH / "circuits/switching/isolated/forward_converter.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = case.run("dsed")
        b, fn, _ = case.build()
        ref = p.simulate(b, case.t_end, engine="dsed", switch_fn=fn)
    t = np.asarray(res.times)
    cur = np.vstack([np.asarray(res.i(s)) for s in ("T1.p", "T1.s", "L_o")])
    cuts = [r for r in res.reinit_records if r.kind == "cut_set"]
    ref_cuts = [r for r in ref.reinit_records if r.kind == "cut_set"]
    assert len(cuts) == len(ref_cuts) >= 6
    for r, q in zip(cuts, ref_cuts):
        assert r.t == pytest.approx(q.t, abs=1e-12)
        assert r.dW == pytest.approx(q.dW, rel=1e-6), r.t
        j0 = int(np.nonzero(t == r.t)[0][-1])
        assert t[j0 + 1] - r.t < 1e-11 and abs(cur[0, j0]) > 0.1
        assert cur[2, j0 + 1] == pytest.approx(cur[2, j0], rel=1e-6)   # L_o carries on
