"""Newton's step test per unknown from declared nominals (add-variable-nominal-and-units 5.2,
fixed engine only).

With nominals declared, the fixed engine's transient Newton solve also accepts a step when
every unknown moved less than ``tol_newton_dx * max(1, nu_k)`` (``nu_k`` capped at 10x the
largest magnitude of its kind in the iterate). Nothing declared, or every ``nu_k <= 1``: today's absolute test,
bit for bit. The DC operating point keeps its absolute test (its fall-through to gmin stepping
depends on it).

The circuit: a floating 400 V island (a sine source, 1 Ohm, a Shockley diode, 1 uF || 100 Ohm)
held to ground by 1 MOhm only, beside a grounded 5 kF capacitor whose companion row (2C/h * v,
about 4e12 A) puts the residual's round-off far above ``tol_newton_res``. The island's common
mode is then resolved to about 3e-8 .. 3e-7 V per solve (its rows' round-off over the 1 uS tie),
above the absolute 1e-9 V: about 300 solves of 2018 run out of iterations and are accepted at
round-off (measured 2026-12-29, macOS arm64; 243 .. 318 over tie and level variants). With
``nu = 400`` on the island, 4e-7 V is the step test there and no solve stalls.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import pulsim as p

from .test_dc_operating_point import stiff_diode_chain

ISLAND = ("a", "b", "c", "d")


def _island():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V1", "a", "b", 400.0, 20.0, 1e3, 0.0)
    b.add_resistor("R1", "a", "c", 1.0)
    b.add_shockley_diode("D1", "c", "d", 1e-12, 1.0, 0.025852, 1e-12)
    b.add_capacitor("C1", "d", "b", 1e-6, 0.0)
    b.add_resistor("R2", "d", "b", 100.0)
    b.add_resistor("Rt", "b", "gnd", 1e6)
    b.add_sine_voltage_source("V2", "s", "gnd", 400.0, 37.0, 1.3e3, 0.3)
    b.add_resistor("R3", "s", "e", 1.0)
    b.add_capacitor("C2", "e", "gnd", 5e3, 400.0)
    return b


def _run(b, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = p.simulate(b, 2e-3, engine="pwl", dt=1e-6, **kw)
    return r, [str(w.message) for w in caught]


def test_a_sweep_over_a_circuit_reads_the_declared_nominals():
    """sweep() over a parametric Circuit replays point 0's recipe on the raw kernel and runs
    the rest on its batch path, neither of which carries declared nominals (the reviewer of
    N5 found them dropped there): a circuit with nominals keeps the per-point simulate()."""
    b = _island()
    rt = b.param("Rt2", 1e7, "Ohm")
    b.add_resistor("Rt_b", "b", "gnd", rt)
    for n in ISLAND:
        b.set_nominal(n, 400.0)
    c = b.build()
    kw = dict(t_end=2e-3, dt=1e-6, engine="pwl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sw = p.sweep(c, params={"Rt2": [1e7, 2e7]}, verbose=False,
                     kpi_fn=lambda r, _: {"ro": float(r.newton_roundoff_accepts),
                                          "i": float(r.rms("i(R1)"))}, **kw)
        one = p.simulate(c.with_params(Rt2=2e7), **kw)
    assert max(sw.kpis["ro"]) <= 5   # measured 0, 0; 262 and 259 when the nominals were dropped
    assert sw.kpis["i"][-1] == one.rms("i(R1)")


def _readings(r):
    return {"v_db": r.avg("v(d)") - r.avg("v(b)"), "i_rms": r.rms("i(R1)"),
            "v_e": r.avg("v(e)")}


def _declared(nu):
    b = _island()
    for n in ISLAND:
        b.set_nominal(n, nu)
    return b


@pytest.fixture(scope="module")
def undeclared():
    return _run(_island())


def test_undeclared_island_stalls_at_round_off(undeclared):
    """Today's absolute step test on the island: the stall the nominal relieves."""
    r, warns = undeclared
    assert r.newton_roundoff_accepts >= 50   # measured 294
    assert any("accepted" in w and "roundoff" in w for w in warns)


def test_a_declared_nominal_relieves_the_island_stall(undeclared):
    r0, _ = undeclared
    r, warns = _run(_declared(400.0))
    assert r.newton_roundoff_accepts <= 5   # measured 0
    it0 = int(np.sum(r0.newton.iterations_per_solve))
    it1 = int(np.sum(r.newton.iterations_per_solve))
    assert it1 <= 0.5 * it0   # measured 4644 vs 25124
    assert not any("accepted" in w and "roundoff" in w for w in warns)
    # engine='dsed' refuses the Shockley diode; the referee is the same engine's undeclared
    # run, whose round-off accepts are exact solutions of a nearby problem: equal to 9 digits
    # unperturbed, 2.9e-6 apart at most over value draws 0..60 (seed 54: the undeclared run's
    # i_rms moved, the declared one read the unperturbed value); a step accepted at a
    # meaningful fraction of 400 V would read about 1e-3 off
    for k, v in _readings(r).items():
        assert v == pytest.approx(_readings(r0)[k], rel=1e-5), k


def test_nominals_at_most_one_change_no_number():
    """max(1, nu): a nominal at or below 1 leaves the per-unknown test the absolute one. With
    the island held by 1 kOhm (above the weak conductance 1e-6 S, so the island rule of
    test_weak_island_newton_stall.py has nothing to take) the run is the undeclared one, bit
    for bit."""
    def held(nu):
        b = _island()
        b.add_resistor("Rh", "b", "gnd", 1e3)
        for n in ISLAND if nu else ():
            b.set_nominal(n, nu)
        return _run(b)[0]

    r0, r = held(None), held(0.5)
    assert np.array_equal(np.asarray(r.times), np.asarray(r0.times))
    assert np.array_equal(np.asarray(r.states), np.asarray(r0.states))
    assert r.newton.nominal_island_accepts == 0


def _with_chain(nu, hold=False):
    """_island() with a C++ control graph observing it (an integrator of v(e)): simulate()'s
    chain fast path (the raw run_transient_with_chain entry) when nothing is declared.
    ``hold``: 1 kOhm from the island to ground, so the island rule has nothing to take."""
    b = _island()
    if hold:
        b.add_resistor("Rh", "b", "gnd", 1e3)
    for n in ISLAND if nu else ():
        b.set_nominal(n, nu)
    ch = p.MixedDomainBlockChain()
    ch.add("i", p.Integrator(), inputs=dict(x="e", dt="dt"), output="y")
    return _run(b, step_observer=ch.make_step_observer(b, dt=1e-6))


def test_the_chain_fast_path_reads_declared_nominals():
    """simulate() with a C++ control graph took the raw chain entry, which carries no
    nominals: they were dropped without a word (review of N6). Declared, the run now goes
    through the kernel object like any other. On the held island nu = 1 is the absolute
    test, which proves that path is the fast one's equal, bit for bit (on the weakly held
    one the island rule also reads nu = 1: equal at some ulp perturbations only)."""
    assert np.array_equal(np.asarray(_with_chain(1.0, hold=True)[0].states),
                          np.asarray(_with_chain(None, hold=True)[0].states))
    (r0, w0), (r, w) = _with_chain(None), _with_chain(400.0)
    assert r0.newton_roundoff_accepts >= 50      # measured 294: the stall, on the fast path
    assert r.newton_roundoff_accepts <= 5        # measured 0: the nominals are read
    assert not any("set_nominal" in m for m in w0 + w)


def test_the_raw_kernel_entry_says_it_does_not_read_nominals():
    """run_transient(cache, graph, pool, opts) takes no circuit: nominals declared on the
    builder cannot reach it, and it says so once instead of dropping them."""
    def raw(nu):
        b = _island()
        for n in ISLAND if nu else ():
            b.set_nominal(n, nu)
        cache = p.PwlStateSpaceCache(b.graph, b.pool)
        cache.build_lazy(1e-6)
        o = p.SimulationOptions(t_start=0.0, t_end=2e-5, dt=1e-6)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p.run_transient(cache, b.graph, b.pool, o,
                            lambda t: p.SwitchStateMask(b.graph.num_switches))
        return [str(w.message) for w in caught if "set_nominal" in str(w.message)]

    assert raw(None) == []
    said = raw(400.0)
    assert len(said) == 1 and said[0].startswith("run_transient: this circuit declares nominal")


def test_the_cap_warning_names_a_branch_form_switch_current():
    """A branch-form switch's current is an unknown no row label names: the warning said
    'MNA row 9'. It is i(S1), as the user declared it."""
    b = _island()
    b.add_ideal_switch("S1", "e", "f")
    b.add_resistor("R4", "f", "gnd", 10.0)
    b.set_nominal("i(S1)", 1e9)
    m = p.SwitchStateMask(b.graph.num_switches)
    for i in range(b.graph.num_switches):
        m.set(i, True)
    _, warns = _run(b, switch_fn=lambda t: m)
    said = [w for w in warns if "declared for" in w]
    assert len(said) == 1 and "nominal 1e+09 A declared for i(S1)" in said[0], warns


def _boost_input(nu=None, i_l=None, with_warnings=False):
    """ex22's input stage: a floating 311 V / 60 Hz source into a PWL diode bridge (1e-9 S
    off), 0.1 Ohm + 5 mH, a Shockley boost diode and a level-1 MOSFET at 20 kHz / 10 %, onto
    470 uF || 2 kOhm at 400 V. In DCM the source, bridge and inductor float on the OFF
    devices' 1e-9 S: v(rp) is their common mode."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V1", "n1", "n2", 0.0, 311.0, 60.0, 0.0)
    for name, a, k in (("Da", "n1", "rp"), ("Db", "n2", "rp"), ("Dc", "gnd", "n1"),
                       ("Dd", "gnd", "n2")):
        b.add_diode(name, a, k, 1e3, 1e-9, 0.7, form="conductance")
    b.add_resistor("Rl0", "rp", "x", 0.1)
    b.add_inductor("L", "x", "sw", 5e-3)
    b.add_shockley_diode("Db0", "sw", "bus", 1e-14, 1.0, 0.025852, 1e-9)
    b.add_pwm_voltage_source("Vg", "g", "gnd", 12.0, 0.0, 20e3, 0.1)
    b.add_mosfet_level1("Q", "sw", "gnd", "g", 0.1, 2.0, 0.0, 15.0, False)
    b.add_capacitor("C", "bus", "gnd", 470e-6, 400.0)
    b.add_resistor("R", "bus", "gnd", 2000.0)
    if nu is not None:
        for n in ("rp", "x", "sw", "n1", "n2", "bus"):
            b.set_nominal(n, nu)
    if i_l is not None:
        b.set_nominal("i(L)", i_l)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = p.simulate(b, 50e-3, engine="pwl", dt=5e-7)
    msgs = [str(w.message) for w in caught if "declared for" in str(w.message)]
    return (r, msgs) if with_warnings else r


def test_a_wrongly_large_nominal_is_capped_by_the_circuit_scale():
    """A nominal 1e6x too large (4e8 on 400 V nodes): nu is capped at 10x the largest voltage
    of the iterate, so the step test stays within 1e-8 of the circuit's own scale, and any
    nominal above the cap runs the same numbers (4e8 and 4e12 here: 0.4 V and 4 kV steps
    without the cap). Without the cap the floating common mode's peak max v(rp) read 408.6 V
    against 515.0 V undeclared (measured unperturbed; that peak is decided at round-off, 4 %
    apart over value draws, so it is not asserted). The bus voltage and the inductor current
    stay near the undeclared run's either way: the residual test holds them. Run without the
    cap (2026-12-29, a probe build): the 4e8 and 4e12 runs' states differ (the first assert
    fails), max v(rp) 408.6 V, and the 4e12 run's Newton iterates reach 5e9 V."""
    (r0, w0), (r, w), (r2, w2) = (_boost_input(nu, with_warnings=True)
                                  for nu in (None, 4e8, 4e12))
    assert np.array_equal(np.asarray(r.states), np.asarray(r2.states))
    # the cap replaced the nominal: one warning per run names the worst unknown, the declared
    # value and the largest voltage reached (515 V here), and the other five
    assert w0 == []
    for msgs, nu in ((w, "4e+08 V"), (w2, "4e+12 V")):
        assert len(msgs) == 1, msgs
        assert f"nominal {nu} declared for v(" in msgs[0]
        assert re.search(r"the declared value was not used; declare about \de\+0[23] V\.", msgs[0])
        assert "5 more declared nominal(s) were likewise unused" in msgs[0]
    assert r.newton.nominal_cap_note == w[0] and r0.newton.nominal_cap_note == ""
    assert r.avg("v(bus)") == pytest.approx(r0.avg("v(bus)"), rel=1e-5)   # measured 1e-9
    assert r.rms("i(L)") == pytest.approx(r0.rms("i(L)"), rel=1e-4)       # measured 6e-7


def test_the_cap_compares_currents_with_currents():
    """A current nominal is capped by the iterate's largest current, never by a voltage: 1e3 A
    on i(L) is under 10x the 515 V bus but far above 10x any current of the run's solutions
    (about 0.3 A: the cap is then 10 A), so it warns; 5 A does not, nor 400 V on the nodes."""
    _, w_big = _boost_input(400.0, i_l=1e3, with_warnings=True)
    assert len(w_big) == 1 and "nominal 1000 A declared for i(L)" in w_big[0], w_big
    _, w_ok = _boost_input(400.0, i_l=5.0, with_warnings=True)
    assert w_ok == []


def test_the_dc_operating_point_keeps_its_absolute_step_test():
    """The DC cascade's fall-through to gmin stepping depends on the absolute test failing on
    the stiff diode chain (a per-unknown test once let it stop 10.7 V off): declared nominals
    do not reach it."""
    def chain():
        b = stiff_diode_chain()
        for n in ["vin"] + [f"n{i}" for i in range(20)]:
            b.set_nominal(n, 1e3)
        return b

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError):
            p.compute_dc_op(chain(), strategy="naive")
        x0 = p.compute_dc_op(stiff_diode_chain(), strategy="auto")
        x1 = p.compute_dc_op(chain(), strategy="auto")
    assert np.array_equal(np.asarray(x0), np.asarray(x1))
