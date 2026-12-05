"""A node group x-y-z joined by ON switches (g_on) and tied to the rest only by OFF switches (g_off):
every engine forms its common potential as a difference of g_on-sized terms, off by about
eps * g_on / g_off relative. Each engine returns it within that bound with a warning, or refuses
by name; none returns garbage silently (fix-weakly-tied-floating-group). Before the fix: the exact
engine at ratio 1e13 froze v(c) at 0 V with the group at -1e10 V, and behind two capacitor ties
(ratio >= 1e14) returned v(c) = 9.09 V and v(x) = -9e8 V; pwl at 1e16 returned 1e104 V."""
import sys
import warnings

import numpy as np
import pytest

import pulsim as p

EPS = sys.float_info.epsilon


def _group(g_on, g_off, tie):
    # 10 V, 1 ohm, 1 uF at c; x-y-z ON; x-c OFF; optionally z-gnd OFF or z-d OFF (d: 1 uF at 3 V, 10 ohm)
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 10.0)
    b.add_resistor("R1", "s", "c", 1.0)
    b.add_capacitor("C", "c", "gnd", 1e-6, 0.0)
    b.add_switch("A", "x", "y", g_on, g_off)
    b.add_switch("B", "y", "z", g_on, g_off)
    b.add_switch("T1", "x", "c", g_on, g_off)
    if tie == "gnd":
        b.add_switch("T2", "z", "gnd", g_on, g_off)
    elif tie == "cap2":
        b.add_capacitor("C2", "d", "gnd", 1e-6, 3.0)
        b.add_resistor("R2", "d", "gnd", 10.0)
        b.add_switch("T2", "z", "d", g_on, g_off)
    on = [b.switch_index_of("A"), b.switch_index_of("B")]
    n = b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        for k in on:
            m.set(k, True)
        return m

    return b, fn


def _run(g_on, g_off, tie, engine):
    b, fn = _group(g_on, g_off, tie)
    kw = {"dt": 1e-7} if engine == "pwl" else {}
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        r = p.simulate(b, 2e-5, engine=engine, switch_fn=fn, **kw)
    vc, vx = float(np.asarray(r.v("c"))[-1]), float(np.asarray(r.v("x"))[-1])
    # the error scale is the largest tie voltage, v(c): the cancelled terms are g_on * v
    # x sits at the mean of its equal ties: v(c); v(c)/2 (ground); (v(c) + v(d))/2
    exact = vc if tie == "none" else 0.5 * (vc + (float(np.asarray(r.v("d"))[-1]) if tie == "cap2" else 0.0))
    group = [str(w.message) for w in ws if "node group {x, y, z}" in str(w.message)]
    return vc, vx, exact, group


TIES = ["none", "gnd", "cap2"]


def _bound(g_on, g_off, tie):
    # the warned law, eps * g_int / g_b (g_b: the sum of the ties), measured up to 1.06 times
    # that on macOS (two capacitor ties, ratio 5e12); times 4, the error being decided by
    # round-off (another FMA / reduction order moves it). Scale: the largest tie voltage, v(c).
    return 4.0 * EPS * g_on / (g_off * (1 if tie == "none" else 2))
ENGINES = ["dsed", "pwl", "trbdf2"]


@pytest.mark.parametrize("tie", TIES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("g_on,g_off", [(1e3, 1e-9), (1e6, 1e-6), (1e4, 1e-9)])
def test_a_resolvable_group_is_right_within_its_bound_and_warned(engine, tie, g_on, g_off):
    if engine == "dsed" and (g_on, g_off, tie) == (1e4, 1e-9, "none"):
        pytest.skip("refused on the exact engine: see the refusal test")
    vc, vx, exact, group = _run(g_on, g_off, tie, engine)
    assert vc == pytest.approx(10.0, rel=1e-3)
    assert abs(vx - exact) <= _bound(g_on, g_off, tie) * abs(vc)
    (msg,) = group
    assert f"joined inside by up to {g_on:.3g} S" in msg and "Raise g_off or lower g_on" in msg


@pytest.mark.parametrize("tie", TIES)
@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_ratio_1e15_on_the_stepping_engines_is_warned_not_silent(engine, tie):
    # 4.5 % (one tie) to 14 % (two capacitor ties) off, eps * ratio = 0.22: under the bound, and said
    vc, vx, exact, group = _run(1e6, 1e-9, tie, engine)
    assert vc == pytest.approx(10.0, rel=1e-6)
    assert abs(vx - exact) <= _bound(1e6, 1e-9, tie) * abs(vc)
    (msg,) = group
    assert "joined inside by up to 1e+06 S" in msg and "Raise g_off or lower g_on" in msg


@pytest.mark.parametrize("tie", TIES)
@pytest.mark.parametrize("g_on,g_off", [(1e4, 1e-9), (1e6, 1e-9), (1e6, 1e-12)])
def test_the_exact_engine_refuses_a_group_under_its_rank_cut_by_name(tie, g_on, g_off):
    if (g_on, tie) == (1e4, "gnd") or (g_on, tie) == (1e4, "cap2"):
        pytest.skip("resolved at ratio 1e13 behind two ties: see the bound test")
    b, fn = _group(g_on, g_off, tie)
    with pytest.raises(p.UnsupportedError) as ei:
        p.simulate(b, 2e-5, engine="dsed", switch_fn=fn)
    msg = str(ei.value)
    assert "the node group {x, y, z} is joined inside by up to" in msg
    assert "Raise g_off or lower g_on" in msg


@pytest.mark.parametrize("tie", TIES)
@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("g_off", [1e-10, 1e-11, 1e-12])
def test_a_group_below_round_off_is_refused_on_the_stepping_engines(engine, tie, g_off):
    # ratio >= 1e16: eps * ratio >= 1 (pwl returned v(x) = 5.7e104 V behind two capacitor ties
    # at 1e16); where the engine aborts on its own first (its factor, h_min), the abort names it
    b, fn = _group(1e6, g_off, tie)
    kw = {"dt": 1e-7} if engine == "pwl" else {}
    with pytest.raises(p.SimulationAborted) as ei:
        p.simulate(b, 2e-5, engine=engine, switch_fn=fn, **kw)
    assert "the node group {x, y, z}" in str(ei.value) and "Raise g_off or lower g_on" in str(ei.value)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_well_tied_group_is_not_warned(engine):
    vc, vx, exact, group = _run(1e3, 1e-6, "gnd", engine)   # ratio 1e9: eps * ratio 2e-7
    assert group == []
    assert vx == pytest.approx(exact, rel=1e-6)


def test_an_inductor_chain_inside_a_well_tied_island_still_runs_on_the_exact_engine():
    # review: nodes reached only through inductors are null rows of G_aa of their own; the
    # island {a, b, m0, m1, m2} (ratio 1e6) overlaps that null space but is not its direction
    b = p.CircuitBuilder()
    b.add_capacitor("C", "a", "b", 1e-6, 5.0)
    b.add_resistor("R", "a", "b", 10.0)
    b.add_resistor("Rt", "a", "gnd", 1e7)
    prev = "a"
    for i in range(3):
        b.add_inductor(f"L{i}", prev, f"m{i}", 1e-3, 0.0)
        prev = f"m{i}"
    b.add_inductor("Lz", prev, "b", 1e-3, 0.0)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        r = p.simulate(b, 2e-5, engine="dsed")
    assert not [w for w in ws if "node group" in str(w.message)]
    assert np.isfinite(np.asarray(r.v("a"))).all()


def _group_with_a_resistive_link(g_on, g_off, r_mid):
    # the two-capacitor-tie group with y-z a resistor: its null direction departs from a
    # uniform shift by about g_b * r_mid (2e-3 at 100 kOhm), and the exact engine returned
    # v(c) = 9.09 V, v(x) = -9e7 V when the refusal asked for a uniform shift to 1e-6 (review)
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 10.0)
    b.add_resistor("R1", "s", "c", 1.0)
    b.add_capacitor("C", "c", "gnd", 1e-6, 0.0)
    b.add_switch("A", "x", "y", g_on, g_off)
    b.add_resistor("Rm", "y", "z", r_mid)
    b.add_switch("T1", "x", "c", g_on, g_off)
    b.add_capacitor("C2", "d", "gnd", 1e-6, 3.0)
    b.add_resistor("R2", "d", "gnd", 10.0)
    b.add_switch("T2", "z", "d", g_on, g_off)
    n, k = b.graph.num_switches, b.switch_index_of("A")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, True)
        return m

    return b, fn


@pytest.mark.parametrize("g_off", [1e-8, 1e-9])
@pytest.mark.parametrize("r_mid", [1.0, 1e3, 1e4, 1e5])
def test_a_group_with_a_weak_internal_link_is_right_or_refused_on_the_exact_engine(g_off, r_mid):
    b, fn = _group_with_a_resistive_link(1e6, g_off, r_mid)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 2e-5, engine="dsed", switch_fn=fn)
    except p.UnsupportedError as e:
        assert "node group {x, y, z}" in str(e) and "Raise g_off or lower g_on" in str(e)
        return
    vc, vx, vd = (float(np.asarray(r.v(n))[-1]) for n in ("c", "x", "d"))
    assert vc == pytest.approx(10.0, rel=1e-3)
    assert abs(vx - 0.5 * (vc + vd)) <= 4.0 * EPS * 1e6 / (2 * g_off) * vc


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_an_unrelated_abort_is_not_blamed_on_a_resolvable_group(engine):
    # ratio 5e11 (solved to ~1e-4) next to a node f that floats behind an OFF g_off = 0 switch
    b, fn0 = _group(1e3, 1e-9, "gnd")
    b.add_switch("S3", "f", "c", 1e3, 0.0)
    n = b.graph.num_switches

    def fn(t):
        m0, m = fn0(t), p.SwitchStateMask(n)
        for i in range(n - 1):
            if m0.get(i):
                m.set(i, True)
        return m

    kw = {"dt": 1e-7} if engine == "pwl" else {}
    with pytest.raises(p.SimulationAborted) as ei:
        p.simulate(b, 2e-5, engine=engine, switch_fn=fn, **kw)
    assert "node group" not in str(ei.value)
