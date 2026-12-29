"""Row 0 (t = t_start) of a result: what each engine stores.

Convention (docs/result-reference.md): row 0 is the start SOLVED at t_start --
capacitor voltages and inductor currents of the start vector are kept, every
other node voltage is solved under the mode row 0 records. `pwl` and `trbdf2`
hold it without exception on these circuits. `dsed` stores the same row except
where a declared capacitor voltage sits on a mode faster than its parasitic
cut: there row 0 is the state AFTER its start projection (the right limit) and
`reinit_records[0]` is a 'start_projection' at sample 0 with the jump's energy.

The LLC reference (llc_half_bridge_zvs) declares C_oss_hi = 400 V across S_hi,
which is ON at t = 0: the midpoint IS 0 V at t = 0 and reaches 400 V in
(C_hi + C_lo)/g_on = 0.4 ps. A real miss of the convention would read 400 V
(the whole scale) on `pwl` / `trbdf2`, or 0 V on a node no capacitor holds.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

ENGINES = ("pwl", "trbdf2", "dsed")


def _fn(b, on=()):
    m = p.SwitchStateMask(b.graph.num_switches)
    for nm in on:
        m.set(b.switch_index_of(nm), True)

    class Fn:
        def __call__(self, t):
            return m

        def next_edge_after(self, t):
            return float("inf")

    return Fn() if b.graph.num_switches else None


def _base(v=10.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vs", "a", "gnd", v)
    return b


def closed_switch_resistor():
    b = _base()
    b.add_switch("S", "a", "n", 1e3, 1e-9)
    b.add_resistor("R", "n", "gnd", 10.0)
    return b, ["S"]


def closed_switch_cap(C):
    def mk():
        b = _base()
        b.add_switch("S", "a", "n", 1e3, 1e-9)
        b.add_resistor("R", "n", "gnd", 10.0)
        b.add_capacitor("C", "n", "gnd", C, 0.0)
        return b, ["S"]
    return mk


def cap_divider():
    b = _base()
    b.add_capacitor("C1", "a", "n", 1e-6)
    b.add_capacitor("C2", "n", "gnd", 3e-6)
    b.add_resistor("R", "n", "gnd", 1e3)
    return b, []


def half_bridge_mid(hi, lo):
    def mk():
        b = _base(400.0)
        b.add_switch("SH", "a", "n", 1e3, 1e-9)
        b.add_switch("SL", "n", "gnd", 1e3, 1e-9)
        b.add_capacitor("Chi", "a", "n", 200e-12, hi)
        b.add_capacitor("Clo", "n", "gnd", 200e-12, lo)
        b.add_resistor("R", "n", "gnd", 1e3)
        return b, ["SH"]
    return mk


def transformer_secondary():
    b = _base()
    b.add_switch("S", "a", "p1", 1e3, 1e-9)
    b.add_transformer("T", "p1", "gnd", "n", "gnd", L_p=1e-3, L_s=0.25e-3, k=0.99)
    b.add_resistor("R", "n", "gnd", 10.0)
    return b, ["S"]


def series_inductors():
    b = _base()
    b.add_switch("S", "a", "p1", 1e3, 1e-9)
    b.add_inductor("L1", "p1", "n", 1e-3)
    b.add_inductor("L2", "n", "o", 3e-3)
    b.add_resistor("R", "o", "gnd", 10.0)
    return b, ["S"]


def open_switch_cap():
    b = _base()
    b.add_switch("S", "a", "n", 1e3, 1e-9)
    b.add_capacitor("C", "n", "gnd", 1e-6, 5.0)
    b.add_resistor("R", "n", "gnd", 1e6)
    return b, []


def open_switch_resistor():
    b = _base()
    b.add_switch("S", "a", "n", 1e3, 1e-9)
    b.add_resistor("R", "n", "gnd", 1e6)
    return b, []


# name -> (builder, v(n) at row 0 with the states held, v(n) after dsed's start projection or None, its dW)
CASES = {
    "closed switch onto a resistor": (closed_switch_resistor, 10.0 * 10.0 / (10.0 + 1e-3), None, None),
    "closed switch onto 200 pF at 0 V (tau 0.2 ps)": (closed_switch_cap(200e-12), 0.0, 9.999000099990, 0.5 * 200e-12 * 9.999000099990**2),
    "closed switch onto 1 uF at 0 V (tau 1 ns)": (closed_switch_cap(1e-6), 0.0, None, None),
    "node between two undeclared capacitors": (cap_divider, 2.5, None, None),
    "half-bridge midpoint, C_hi = 400 V across the ON switch": (half_bridge_mid(400.0, 0.0), 0.0, 400.0 * 1e3 / (1e3 + 1e-3), 3.2e-5),
    "half-bridge midpoint, consistent ICs": (half_bridge_mid(0.0, 400.0), 400.0, None, None),
    "transformer secondary, currents at rest": (transformer_secondary, 0.0, None, None),
    "midpoint of two series inductors": (series_inductors, 7.5, None, None),
    "open switch onto a declared capacitor": (open_switch_cap, 5.0, None, None),
    "open switch onto a resistor (g_off divider)": (open_switch_resistor, 10.0 * 1e-9 / (1e-9 + 1e-6), None, None),
}


def _run(mk, eng, t_end=2e-6):
    b, on = mk()
    kw = {"dt": 1e-8} if eng == "pwl" else {}
    fn = _fn(b, on)
    if fn is not None:
        kw["switch_fn"] = fn
    return p.simulate(b, t_end, engine=eng, **kw)


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("eng", ENGINES)
def test_row0_is_the_start_solved_with_states_held(name, eng):
    mk, held, projected, dW = CASES[name]
    r = _run(mk, eng)
    v0 = float(np.asarray(r.v("n"))[0])
    start = [q for q in r.reinit_records if q.t == 0.0 and q.kind == "start_projection"]
    if eng == "dsed" and projected is not None:
        # the exact engine's exception, never silent: the right limit plus its record
        assert v0 == pytest.approx(projected, rel=1e-6)
        assert len(start) == 1 and start[0].sample == 0
        assert start[0].dW == pytest.approx(dW, rel=1e-3)
    elif eng == "dsed":
        # whether a move at the record's own 1e-6 threshold is written is decided at
        # round-off (consistent ICs: 400 V -> 399.9996 V under the 1 kOhm load): not asserted
        assert v0 == pytest.approx(held, rel=1e-5, abs=1e-9)
    else:
        assert v0 == pytest.approx(held, rel=1e-6, abs=1e-9)
        assert not start


def test_trbdf2_first_rows_continue_from_the_declared_midpoint():
    """Why 0 V is the only row 0 `trbdf2` can store: it integrates the 0.4 ps
    discharge, so its next rows are still near 0 V (a 400 V row 0 would be
    followed by a row three orders of magnitude below it)."""
    r = _run(half_bridge_mid(400.0, 0.0), "trbdf2")
    t, v = np.asarray(r.times), np.asarray(r.v("n"))
    assert t[1] < 1e-13 and 0.0 < v[1] < 40.0
    assert v[-1] == pytest.approx(400.0, rel=1e-5)


@pytest.mark.parametrize("eng", ENGINES)
def test_start_discharge_is_counted_from_t0(eng):
    """Readings over a window that starts at t = 0 hold the start transient of the
    declared ICs: 2 x 200 pF x 400 V through the switch, 32 uJ lost in it. `dsed`
    jumps over the 0.4 ps discharge: its start record books it to the switch that
    closes the loop, like any other capacitor-loop closure, and the run says once
    which declared state was discarded."""
    b, on = half_bridge_mid(400.0, 0.0)()
    fn = _fn(b, on)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = p.simulate(b, 2e-6, engine=eng, switch_fn=fn, **({"dt": 1e-8} if eng == "pwl" else {}))
    q_conduction = 400.0 / 1e3 * 2e-6          # the 1 kOhm load's charge
    assert float(r.integral("i(SH)", 0.0, 2e-6)) == pytest.approx(1.6e-7 + q_conduction, rel=2e-3)
    e = {x["name"]: x for x in p.device_loss_summary(b, r, switch_fn=fn, t_from=0.0, t_to=2e-6) if "P_avg" in x}["SH"]
    assert (e["P_avg"] + (e.get("P_impulse_avg") or 0.0)) * 2e-6 == pytest.approx(3.2e-5, rel=1e-2)
    said = [str(x.message) for x in seen if "declared start state" in str(x.message)]
    if eng != "dsed":
        assert not said
        return
    q = r.reinit_records[0]
    assert q.kind == "start_projection" and q.sample == 0 and q.dW == pytest.approx(3.2e-5, rel=1e-3)
    assert dict(zip(q.devices, q.charges))["SH"] == pytest.approx(1.6e-7, rel=1e-3)
    assert dict(zip(q.energy_devices, q.energies))["SH"] == pytest.approx(3.2e-5, rel=1e-3)
    assert len(said) == 1 and "'Chi" in said[0] and "'SH'" in said[0], said
    # each discarded state once, by its device ("'Chi', 'Chi, Clo'" before)
    assert said[0].count("Chi") == 1 and said[0].count("'Clo'") == 1, said


def test_start_warning_names_the_capacitor_of_a_structural_mode():
    """A capacitor declared at 10 V across a switch that is ON at t = 0 (1 nF, 1e6 S:
    faster than the engine resolves): the warning names 'C', not the state index
    ('x0' before, on a mode without a capacitor loop)."""
    b = p.CircuitBuilder()
    b.add_capacitor("C", "a", "gnd", 1e-9, 10.0)
    b.add_switch("S", "a", "gnd", 1e6, 1e-9)
    b.add_resistor("R", "a", "gnd", 1e3)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = p.simulate(b, 1e-6, engine="dsed", switch_fn=_fn(b, ["S"]))
    said = [str(x.message) for x in seen if "declared start state" in str(x.message)]
    assert len(said) == 1 and "'C'" in said[0] and "'x0'" not in said[0], said
    assert list(r.reinit_records[0].states) == ["C"]


def test_consistent_start_says_nothing_on_dsed():
    b, on = half_bridge_mid(0.0, 400.0)()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = p.simulate(b, 2e-6, engine="dsed", switch_fn=_fn(b, on))
    assert not [x for x in seen if "declared start state" in str(x.message)]
    # (0.4 mV of R_on drop: a record at its own 1e-6 threshold may be written, 3.2e-17 J)
    assert all(abs(q.dW) < 1e-12 for q in r.reinit_records)


@pytest.mark.parametrize("eng", ENGINES)
def test_mid_run_closure_through_the_source_books_the_same_loss(eng):
    """The same loop closed at 1 us instead of t = 0 (S_lo ON, then S_hi): C_hi discharges
    in S_hi and C_lo is charged through it from the source, 32 uJ in S_hi. The source's
    work in the jump (V x its charge) belongs to the record's energy: without it `dsed`
    read 5.1e-10 J here (pwl dt 1e-9: 3.2011e-5 J, trbdf2 rtol 1e-9: 3.1999e-5 J)."""
    b, _ = half_bridge_mid(400.0, 0.0)()
    n = b.graph.num_switches
    m0, m1 = p.SwitchStateMask(n), p.SwitchStateMask(n)
    m0.set(b.switch_index_of("SL"), True)
    m1.set(b.switch_index_of("SH"), True)

    class Fn:
        def __call__(self, t):
            return m1 if t >= 1e-6 else m0

        def next_edge_after(self, t):
            return 1e-6 if t < 1e-6 else float("inf")

    fn = Fn()
    kw = {"dt": 1e-9} if eng == "pwl" else ({"rtol": 1e-9} if eng == "trbdf2" else {})
    r = p.simulate(b, 3e-6, engine=eng, switch_fn=fn, **kw)
    e = {x["name"]: x for x in p.device_loss_summary(b, r, switch_fn=fn, t_from=0.0, t_to=3e-6) if "P_avg" in x}["SH"]
    assert (e["P_avg"] + (e.get("P_impulse_avg") or 0.0)) * 3e-6 == pytest.approx(3.2e-5, rel=2e-3)
    if eng == "dsed":
        q = [x for x in r.reinit_records if x.kind == "capacitor_loop"]
        assert len(q) == 1 and q[0].dW == pytest.approx(3.2e-5, rel=1e-3)


def test_llc_reference_midpoint_row0():
    root = Path(__file__).resolve().parents[2] / "benchmarks"
    if not (root / "tools" / "v1_reader.py").exists():
        pytest.skip("benchmarks tree not present")
    sys.path[:0] = [str(root / "tools"), str(root)]
    import v1_reader
    path = root / "circuits" / "switching" / "isolated" / "llc_half_bridge_zvs.yaml"
    for eng, mid in (("pwl", 0.0), ("trbdf2", 0.0), ("dsed", 400.0)):
        case = v1_reader.load(path)
        b, sfn, _ = case.build()
        kw = {"dt": case.dt} if eng == "pwl" else {}
        r = p.simulate(b, 2e-6, engine=eng, switch_fn=sfn, t_start=case.t_start, **kw)
        assert float(np.asarray(r.v("mid"))[0]) == pytest.approx(mid, abs=1e-6), eng
        # row 0 is solved, not the vector as given: the gate source's node reads its value
        assert float(np.asarray(r.v("g_hi"))[0]) == pytest.approx(10.0, rel=1e-9), eng
        assert float(np.asarray(b.initial_state())[list(b.state_var_names()).index("V(g_hi)")]) == 0.0
        if eng == "dsed":
            rec = [q for q in r.reinit_records if q.t == 0.0]
            assert rec and rec[0].kind == "start_projection" and rec[0].dW == pytest.approx(3.2e-5, rel=1e-3)
