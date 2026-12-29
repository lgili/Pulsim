"""The exact engine's reduction of a mode whose algebraic block is rank-deficient
(an inductor cut-set: two inductors in series) AND holds a node group joined by a
stiff ON conductance but tied to the rest weakly.

`PwlStateSpaceCache.compute_lti_state_space` takes its general (SVD) reduction
there. The products with the explicit pseudo-inverse carried g_on * (eps * g_on /
g_tie) of rounding (about +-100 S at 1e6 S against a 1 MOhm tie) into the row of a
capacitor inside the group, and the refinement that repairs it ran only for a
full-rank block: C || 5 Ohm read a conductance of +1.76 S or -121 S for -0.2 S,
so the capacitor charged itself (337 V for 6.7 V after 0.2 ms) or emptied in
nanoseconds, with no event and no warning. An ideal LLC (L_r in series with the
transformer primary, rectifier g_on = 1e6 S) read 6277 V and 7.94 MW from a 3 W
input. A real miss measures the whole scale (hundreds of S, thousands of V).
"""
import numpy as np
import pytest

import pulsim as p

R, C, V0, T_END = 5.0, 100e-6, 10.0, 2e-4


def _mini(series, g_on, rt=1e6):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vs", "a", "gnd", 1.0)
    if series:                       # the cut-set: G_aa loses a rank at node x
        b.add_inductor("L1", "a", "x", 1e-3)
        b.add_inductor("L2", "x", "y", 1e-3)
    else:
        b.add_inductor("L1", "a", "y", 2e-3)
    b.add_resistor("Rl", "y", "gnd", 10.0)
    b.add_capacitor("C", "o", "on", C, V0)
    b.add_resistor("R", "o", "on", R)
    b.add_resistor("Rt", "on", "gnd", rt)            # the group's only tie
    b.add_switch("S", "on", "s1", g_on, 1e-12)       # closed: a stiff branch into a dead end
    b.add_resistor("Rleak", "s1", "o", 1e12)
    m = p.SwitchStateMask(b.graph.num_switches)
    m.set(b.switch_index_of("S"), True)

    class Fn:
        def __call__(self, t):
            return m

        def next_edge_after(self, t):
            return float("inf")

    return b, Fn(), m


DRAWS = (1e6, 999999.0, float(2**20), 1e5, 1e3)


@pytest.mark.parametrize("series", (True, False))
@pytest.mark.parametrize("g_on", DRAWS)
def test_reduced_capacitor_row_is_minus_one_over_rc(series, g_on):
    b, _, m = _mini(series, g_on)
    cache = p.PwlStateSpaceCache(b.graph, b.pool)
    cache.enable_gauge_islands()
    cache.build_lazy(1e-5)
    out = cache.compute_lti_state_space(m)
    A, rows = np.array(out[0]), list(out[2])
    i = rows.index(list(b.state_var_names()).index("V(on)"))   # C's state row
    assert A[i, i] == pytest.approx(-1.0 / (R * C), rel=1e-6)
    # a passive mode has no growing eigenvalue; 1e-3 /s is far above eig's rounding here
    assert np.linalg.eigvals(A).real.max() < 1e-3


@pytest.mark.parametrize("series", (True, False))
@pytest.mark.parametrize("g_on", DRAWS)
def test_capacitor_decays_through_its_resistor(series, g_on):
    b, fn, _ = _mini(series, g_on)
    r = p.simulate(b, T_END, engine="dsed", switch_fn=fn)
    vc = float(r.v("o")[-1] - r.v("on")[-1])
    assert vc == pytest.approx(V0 * np.exp(-T_END / (R * C)), rel=1e-5)


def _llc_ideal():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 400.0)
    b.add_switch("SH", "vin", "m", 1e3, 1e-9)
    b.add_switch("SL", "m", "gnd", 1e3, 1e-9)
    b.add_diode("DH", "m", "vin", 1e3, 1e-9)
    b.add_diode("DL", "gnd", "m", 1e3, 1e-9)
    b.add_capacitor("Cr", "m", "r1", 24e-9)
    b.add_inductor("Lr", "r1", "r2", 60e-6)
    b.add_transformer("T", "r2", "gnd", "s1", "s2", L_p=300e-6, L_s=300e-6 / 64, k=0.999)
    for nm, a_, k in (("D1", "s1", "o"), ("D2", "s2", "o"), ("D3", "on", "s1"), ("D4", "on", "s2")):
        b.add_diode(nm, a_, k, 1e6, 1e-12)
    b.add_capacitor("C", "o", "on", 100e-6)
    b.add_resistor("R", "o", "on", 5.0)
    b.add_resistor("Rt", "on", "gnd", 1e6)
    b.add_capacitor("Cm", "m", "gnd", 200e-12)
    n, T = b.graph.num_switches, 1 / 120e3
    ih, il = b.switch_index_of("SH"), b.switch_index_of("SL")
    edges = (0.0, 0.48, 0.5, 0.98)

    class Fn:
        def __call__(self, t):
            ph = (t / T) % 1.0 + 1e-9
            ph = ph - 1.0 if ph >= 1.0 else ph
            m = p.SwitchStateMask(n)
            m.set(ih, bool(0.0 <= ph < 0.48))
            m.set(il, bool(0.5 <= ph < 0.98))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T) - 1
            while True:
                for e in edges:
                    te = (k + e) * T
                    if te > t * (1 + 1e-15) + 1e-18:
                        return float(te)
                k += 1

    return b, Fn()


def test_ideal_llc_output_matches_the_variable_step_engine():
    """28.55 V / 164 W on `trbdf2`; the exact engine read 6277.6 V / 7.94 MW."""
    out = {}
    for eng in ("dsed", "trbdf2"):
        b, fn = _llc_ideal()
        r = p.simulate(b, 3e-4, engine=eng, switch_fn=fn)
        out[eng] = (float(r.avg("v(o)", 1.5e-4, 3e-4)) - float(r.avg("v(on)", 1.5e-4, 3e-4)),
                    float(r.avg("p(R)", 1.5e-4, 3e-4)), float(np.abs(np.asarray(r.v("o"))).max()))
    # two engines' averages over a start-up window: 1 % (a miss is a factor 220)
    assert out["dsed"][0] == pytest.approx(out["trbdf2"][0], rel=1e-2)
    assert out["dsed"][1] == pytest.approx(out["trbdf2"][1], rel=2e-2)
    assert out["dsed"][2] < 60.0   # the start-up peak is 39.8 V; the defect reached 8878 V
