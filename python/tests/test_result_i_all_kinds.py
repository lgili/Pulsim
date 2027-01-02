"""Regression: ``SimulationResult.i(name)`` reconstructs currents for
**every** device kind pulsim's PWL solver currently models — closes
the gap between MNA's native state vector and PLECS-style "any current
out of the state-space output equation".

Supported families (and tested here):

* **inductor** / **voltage_source** family (PWM / sine / pulse) — state
  vector native, already worked, covered in ``test_named_lookups.py``
  and ``test_result_i_resistor.py``.
* **resistor** — reconstructed as ``i = (V_from − V_to)/R``; covered
  in ``test_result_i_resistor.py``.
* **capacitor** — reconstructed via ``i_C = C·dv/dt`` (this file).
* **current_source** — constant from params (this file).
* **diode** (PWL switched) — reconstructed via
  ``i = (V_from − V_to − V_th)·g_on`` when forward-biased, ``v·g_off``
  otherwise. Covered here on a half-wave rectifier.
* **switch** — reconstructed via ``i = (V_from − V_to)·G`` with
  ``G = g_on`` when the per-step mask bit is set, ``g_off`` otherwise.
  Covered here on a buck converter.

Plus the PLECS-style **``result.currents()``** accessor that returns
``{branch_name: ndarray}`` for every reconstructible branch in one
shot.

Out of scope (deferred to a follow-up because their device params
aren't yet exposed by ``builder.components()``):
mosfet_level1, igbt_level1, nonlinear_diode, vcvs, saturable_inductor.
A test pins that calls on these kinds raise NotImplementedError with
a clear migration hint at ``pulsim.losses.device_loss_summary``.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import pulsim as p


# ---------------------------------------------------------------------------
# current_source
# ---------------------------------------------------------------------------
def test_current_source_returns_constant_trace():
    """``add_current_source(name, n_pos, n_neg, I)`` produces a constant
    current ``I`` from ``n_pos`` to ``n_neg`` (passive sign convention).
    ``result.i(name)`` returns the constant trace."""
    I0 = 0.25
    b = p.CircuitBuilder()
    b.add_current_source("I1", "vin", "gnd", I0)
    b.add_resistor("R1", "vin", "gnd", 100.0)
    res = p.simulate(b, t_end=1e-3, dt=1e-5)
    i = res.i("I1")
    assert isinstance(i, np.ndarray)
    assert i.shape[0] == res.num_steps()
    np.testing.assert_allclose(i, I0, atol=1e-12)


# ---------------------------------------------------------------------------
# capacitor (already pinned in test_result_i_resistor.py; one extra here
# for a fully-analytical sanity check)
# ---------------------------------------------------------------------------
def test_capacitor_current_envelope_matches_analytical_rc():
    """RC: ``V_in = 5 V``, ``R = 1 kΩ``, ``C = 1 µF``. Analytical
    ``i_C(t) = (V_in/R)·exp(−t/τ)``. ``res.derived.i_smooth`` (C·dv/dt,
    what ``res.i`` returned before add-probes-and-recorders 6.1) agrees on
    the interior of the trace; ``res.i`` is now the committed companion
    current (``record_currents=``): equal to the resistor's at every solved
    row (KCL) and within the trapezoid's error of the analytical curve."""
    V_in = 5.0
    R = 1e3
    C = 1e-6
    tau = R * C

    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", V_in)
    b.add_resistor("R1", "vin", "n1", R)
    b.add_capacitor("C1", "n1", "gnd", C)

    res = p.simulate(b, t_end=5 * tau, dt=tau / 100, record_currents=["C1"])
    times = np.asarray(res.times)
    expected = (V_in / R) * np.exp(-times / tau)
    # Skip the endpoints (one-sided gradient drift) and the very first
    # warmup sample.
    np.testing.assert_allclose(res.derived.i_smooth("C1")[5:-5], expected[5:-5],
                               atol=5e-5, rtol=2e-2)
    i_C, i_R = np.asarray(res.i("C1")), np.asarray(res.i("R1"))
    # Row 0 is the solved start row: its capacitor current is the one that
    # closes KCL there, V_in/R = i_C(0+) (the start companion's 0 before
    # 2026-12-03). KCL at every row. Bound: 64 eps x (|terms| + (2C/dt + 1/R)|v|).
    g = 2 * C / (tau / 100) + 1 / R
    v = np.abs(np.asarray(res.v("n1"))) + V_in
    bound = 64 * np.finfo(float).eps * (np.abs(i_C) + np.abs(i_R) + g * v)
    assert i_C[0] == pytest.approx(V_in / R, rel=1e-12)
    assert np.all(np.abs(i_C - i_R) <= bound)
    # the trapezoid at dt = tau/100 from an inconsistent start: within 2 %
    np.testing.assert_allclose(i_C[5:], expected[5:], atol=5e-5, rtol=2e-2)


# ---------------------------------------------------------------------------
# diode — half-wave rectifier
# ---------------------------------------------------------------------------
def test_diode_current_zero_during_reverse_bias_positive_during_conduction():
    """Half-wave rectifier (50 Hz sine, 1 Ω load). The diode current
    is ≈ zero under REVERSE bias and is the load current while it
    conducts.

    The PWL diode's ON state is a pure conductance (no V_th offset):
    it turns on when v_D reaches V_th but stays on, inside the
    0 < v_D < V_th hysteresis band, until its current reverses — so
    while v_src falls from 0.7 V to 0 it still carries v_src/2 (up to
    0.31 A here). This test used to demand ≈0 A for every
    v_src < V_th − 0.05, which only passed because result.i() rebuilt
    the state as ``v_D > V_th`` and dropped those samples."""
    V_amp = 10.0
    R = 1.0
    f = 50.0
    V_th = 0.7

    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vsrc", "vin", "gnd",
                                 v_dc=0.0, v_amplitude=V_amp,
                                 frequency=f, phase=0.0)
    b.add_diode("D1", "vin", "vout", g_on=1.0, g_off=1e-9, V_th=V_th)
    b.add_resistor("R_load", "vout", "gnd", R)

    res = p.simulate(b, t_end=40e-3, dt=2e-5)
    times = np.asarray(res.times)
    v_src = res.v("vin")
    i_D = res.i("D1")

    # Series circuit: the diode current IS the load current, at every
    # sample, including the hysteresis band.
    np.testing.assert_allclose(i_D, np.asarray(res.v("vout")) / R,
                               rtol=1e-9, atol=1e-9)

    # During reverse bias (v_src < 0), i_D ≈ 0 (only g_off leakage
    # at most v_src · 1e-9 ≈ 1e-8 A peak).
    reverse_mask = v_src < -0.05
    assert np.all(np.abs(i_D[reverse_mask]) < 1e-4), (
        f"diode leakage in reverse bias should be tiny, "
        f"max={np.max(np.abs(i_D[reverse_mask])):.3e}")

    # During forward conduction (v_src > V_th + 0.5 V to avoid the
    # nonlinear knee), i_D should be positive and on the order of the
    # load current. The exact value is hard to pin without solving the
    # circuit explicitly; we just verify sign + magnitude.
    forward_mask = v_src > V_th + 1.0
    if np.any(forward_mask):
        assert np.all(i_D[forward_mask] > 0.0)
        assert np.max(i_D[forward_mask]) > 1.0, (
            "forward-biased diode current should reach > 1 A on a "
            "10 V_amp sine with 1 Ω load")
    _ = times  # silence


# ---------------------------------------------------------------------------
# switch — PWM buck
# ---------------------------------------------------------------------------
def test_switch_current_matches_inductor_when_closed():
    """Simple synchronous-buck-style stage: 12 V → switch → L → C ‖ R.
    When the switch is closed, KCL forces ``i_Q == i_L``; when open,
    ``i_Q ≈ 0`` (only g_off leakage)."""
    V_in = 12.0
    L = 100e-6
    C = 100e-6
    R = 2.0
    f_sw = 100e3
    duty = 0.4

    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", V_in)
    b.add_switch("Q1", "vin", "sw", g_on=1e3, g_off=1e-9)
    b.add_diode("D1", "gnd", "sw", g_on=1e3, g_off=1e-9, V_th=0.0)
    b.add_inductor("L1", "sw", "vout", L)
    b.add_capacitor("Cout", "vout", "gnd", C)
    b.add_resistor("R_load", "vout", "gnd", R)

    sf = p.make_pwm_switch_fn(
        frequency=f_sw,
        duty=duty,
        switch_idx=b.switch_index_of("Q1"),
        num_switches=b.graph.num_switches,
    )

    res = p.simulate(b, t_end=2e-3, dt=1e-7, switch_fn=sf)
    i_Q = res.i("Q1")
    i_L = res.i("L1")

    # The mask the kernel stamped at each sample: a sample AT a gate edge
    # is the left limit (event split), which re-evaluating sf(t) misreads.
    closed = np.asarray(res.switch_states)[:, b.switch_index_of("Q1")].astype(bool)
    leak = 2 * V_in * 1e-9    # twice V·g_off: the OFF diode's / switch's leakage

    # While closed: KCL at sw, i_Q = i_L + the OFF diode's leakage
    # (measured 1.20e-8 A).
    assert np.any(closed) and np.any(~closed)
    diff_closed = np.abs(i_Q[closed] - i_L[closed])
    assert np.max(diff_closed) < leak, (
        f"i_Q vs i_L mismatch when closed; "
        f"max diff={np.max(diff_closed):.3e} A")
    # While open: i_Q is the leakage, about V·g_off = 1.2e-8 A (measured 1.20e-8 A).
    assert np.max(np.abs(i_Q[~closed])) < leak


def test_switch_without_switch_fn_raises_with_hint():
    """A kernel result records the stamped mask, so removing the
    ``_switch_fn`` stash changes nothing: ``result.i('Q1')`` is still
    exact. Only a result with NO record and no ``_switch_fn`` raises
    ``NotImplementedError`` with a hint to set ``result._switch_fn``."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 5.0)
    b.add_resistor("R", "vin", "n", 10.0)
    # legacy subject: a conductance-form switch's current needs its mask (branch form stores it)
    b.add_switch("Q1", "n", "gnd", g_on=1e3, g_off=1e-9, form="conductance")

    sf = p.make_pwm_switch_fn(
        frequency=10e3,
        duty=0.5,
        switch_idx=b.switch_index_of("Q1"),
        num_switches=b.graph.num_switches,
    )
    res = p.simulate(b, t_end=1e-3, dt=1e-5, switch_fn=sf)
    expected = np.asarray(res.i("Q1"))
    try:
        del res._switch_fn
    except AttributeError:
        pass
    assert np.array_equal(np.asarray(res.i("Q1")), expected)
    assert float(np.abs(expected).max()) > 0.4   # ~5 V / 10 Ω when ON

    class _NoRecord:   # a result "built another way"
        times = res.times
        states = np.asarray(res.states)
        _builder = b

    with pytest.raises(NotImplementedError) as exc:
        p.SimulationResult.i(_NoRecord(), "Q1")
    msg = str(exc.value)
    assert "switch_fn" in msg
    assert "_switch_fn" in msg


# ---------------------------------------------------------------------------
# result.currents() — PLECS-style "all currents" dict
# ---------------------------------------------------------------------------
def test_currents_dict_returns_all_supported_branches():
    """A small RLC + diode circuit. ``result.currents()`` should return
    a dict with one entry per branch whose kind is implemented."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", 5.0)
    b.add_resistor("R1", "vin", "n1", 10.0)
    b.add_inductor("L1", "n1", "n2", 1e-3)
    b.add_capacitor("C1", "n2", "gnd", 1e-6)
    b.add_diode("D1", "vin", "n1", g_on=1e3, g_off=1e-9, V_th=0.5)

    # A capacitor's current is recorded only when the run names it
    # (add-probes-and-recorders 6.1): without, currents() omits it.
    assert "C1" not in p.simulate(b, t_end=1e-3, dt=1e-5).currents()
    res = p.simulate(b, t_end=1e-3, dt=1e-5, record_currents=["C1"])
    currents = res.currents()
    # Every branch is reconstructible → 5 entries.
    expected = {"V1", "R1", "L1", "C1", "D1"}
    assert set(currents.keys()) == expected, (
        f"missing branches: {expected - set(currents.keys())}, "
        f"extra: {set(currents.keys()) - expected}")
    for name in expected:
        arr = currents[name]
        assert isinstance(arr, np.ndarray)
        assert arr.shape[0] == res.num_steps()


def test_currents_dict_skips_unsupported_kinds_by_default():
    """If a MOSFET/IGBT/nonlinear device is in the circuit, the dict
    silently omits it (default ``skip_unsupported=True``). The user can
    pass ``skip_unsupported=False`` to surface the
    ``NotImplementedError`` instead.

    For this scaffold we just verify the API: a circuit with only
    supported kinds returns the full dict, and the kwarg controls the
    behaviour."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", 5.0)
    b.add_resistor("R1", "vin", "gnd", 100.0)
    res = p.simulate(b, t_end=1e-4, dt=1e-5)

    # Both modes work the same when every branch is supported.
    c_skip = res.currents(skip_unsupported=True)
    c_strict = res.currents(skip_unsupported=False)
    assert set(c_skip.keys()) == set(c_strict.keys()) == {"V1", "R1"}


# ---------------------------------------------------------------------------
# Backward-compat — unsupported kinds still raise with a clear hint
# ---------------------------------------------------------------------------
def test_power_mosfet_composite_refusal_names_record_currents():
    """The ``power_mosfet`` composite (R_d = 0) reads its linear C_gd / C_ds
    currents, which only a declared run records: the refusal names
    ``record_currents=`` and is still a ``NotImplementedError`` (what it
    raised before 9.2)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 5.0)
    b.add_resistor("R_load", "vin", "a", 10.0)
    b.add_voltage_source("Vg", "g", "gnd", 10.0)
    b.add_power_mosfet("M", "a", "gnd", "g", K=0.2, V_T=2.0, C_gs=1e-9, C_gd=1e-10, C_ds=1e-10)
    res = p.simulate(b, t_end=1e-4, dt=1e-6)
    with pytest.raises(NotImplementedError, match="record_currents") as exc:
        res.i("M")
    assert isinstance(exc.value, p.UnsupportedError)
    res = p.simulate(b, t_end=1e-4, dt=1e-6, record_currents=["M"])
    np.testing.assert_allclose(res.i("M"), res.i("R_load"), rtol=0, atol=1e-9)
    _ = math  # silence


def _kcl_circuit(form=None):
    f = {} if form is None else {"form": form}
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 1e3)
    b.add_resistor("R1", "in", "a", 5.0)
    b.add_diode("D", "a", "k", g_on=1e3, g_off=1e-9, **f)
    b.add_inductor("L", "k", "o", 1e-3)
    b.add_resistor("RL", "o", "gnd", 10.0)
    b.add_switch("S", "o", "s", g_on=1e3, g_off=1e-9, **f)
    b.add_resistor("Rs", "s", "gnd", 20.0)
    b.add_current_source("I1", "a", "gnd", 0.05)
    b.add_vccs("G1", "a", "gnd", "o", "gnd", 1e-3)
    b.add_cccs("F1", "V", "o", "gnd", 0.01)
    b.add_resistor("Rg", "g2", "gnd", 50.0)
    b.add_gyrator("Y", "a", "gnd", "g2", "gnd", 1e-3)
    b.add_pulse_current_source("IP", "o", "gnd", 0.0, 0.1, 1e-4, 2e-4, 5e-4, 1e-6, 1e-6)
    return b


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_linear_and_pwl_kinds_read_the_kernel_law_and_satisfy_kcl(engine):
    """9.2: resistor, switch, PWL diode, current sources, VCCS, CCCS and
    gyrator read the law the solver stamped (`linear_branch_currents`; the
    switch / diode under the stored mask of each row, event rows included).
    KCL at the nodes they share holds on every solved row: a wrong mode at
    a row would put g_on·v for g_off·v (6 decades) into it. Measured 1.5e-12
    of the peak (the solve's residual); bound 1e-9. Row 0 of a zero start is
    not a solved state (the 50 mA source into an unsolved zero node)."""
    b = _kcl_circuit()
    sf = p.make_pwm_switch_fn(frequency=2.5e3, duty=0.5, switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    kw = {"dt": 1e-6} if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, engine=engine, switch_fn=sf, **kw)
    i = {n: np.asarray(r.i(n), float)[1:] for n in
         ("R1", "D", "L", "RL", "S", "Rs", "I1", "G1", "F1", "IP", "Y")}
    i["Y1"] = np.asarray(r.i("Y", port=1), float)[1:]
    pk = max(float(np.max(np.abs(v))) for v in i.values())
    assert float(np.max(np.abs(i["S"]))) > 0.1 and float(np.max(np.abs(i["D"]))) > 0.1  # both conduct
    tol = 1e-9 * pk
    assert np.max(np.abs(i["R1"] - i["D"] + i["I1"] - i["Y1"])) < tol          # node a
    assert np.max(np.abs(i["D"] - i["L"])) < tol                               # node k
    assert np.max(np.abs(i["L"] - i["RL"] - i["S"] + i["G1"] + i["F1"] + i["IP"])) < tol  # node o
    assert np.max(np.abs(i["S"] - i["Rs"])) < tol                              # node s


@pytest.mark.parametrize("mode", [None, "auto"])
def test_branch_form_probe_rows_satisfy_kcl(mode):
    """trbdf2 with a branch-form switch and diode: the rows stored right after
    an edge or a source corner are steps of 1e-12 / 2e-15 s, where the
    inductor row carries 2L/h = 1e12 and partial pivoting picks it as the
    pivot of node o's column; KCL at o then held only to 3.4e-6 A (2e-15 s)
    and 1.5-4.1e-8 A (1e-12 s). Each solve at a probe-sized step is refined once:
    measured 1.0e-10 A at o (the conductance form's level, set by the pulse
    source rows), bound 1e-9 of the peak (7.3e-10 A) as above."""
    b = _kcl_circuit(form="branch")
    sf = p.make_pwm_switch_fn(frequency=2.5e3, duty=0.5, switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    kw = {} if mode is None else {"mode_selection": mode}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, engine="trbdf2", switch_fn=sf, **kw)
    assert np.diff(np.asarray(r.times)).min() < 1e-11   # the probe-sized rows are there
    i = {n: np.asarray(r.i(n), float)[1:] for n in
         ("R1", "D", "L", "RL", "S", "Rs", "I1", "G1", "F1", "IP", "Y")}
    i["Y1"] = np.asarray(r.i("Y", port=1), float)[1:]
    pk = max(float(np.max(np.abs(v))) for v in i.values())
    assert float(np.max(np.abs(i["S"]))) > 0.1 and float(np.max(np.abs(i["D"]))) > 0.1
    tol = 1e-9 * pk
    assert np.max(np.abs(i["R1"] - i["D"] + i["I1"] - i["Y1"])) < tol          # node a
    assert np.max(np.abs(i["D"] - i["L"])) < tol                               # node k
    assert np.max(np.abs(i["L"] - i["RL"] - i["S"] + i["G1"] + i["F1"] + i["IP"])) < tol  # node o
    assert np.max(np.abs(i["S"] - i["Rs"])) < tol                              # node s


def _bridge_rl():
    """A conductance-form full-wave bridge into 20 mH + 5 ohm (a switch across
    the resistor): on a 1.3e-13 s probe row node o's KCL read 3.1e-5 A of 2.5 A
    by default (the inductor row taken as o's pivot)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "c", 0.0, 50.0, 1e3)
    b.add_resistor("Rg", "c", "gnd", 1e6)
    for n, an, ca in (("D1", "a", "p"), ("D2", "c", "p"), ("D3", "n", "a"), ("D4", "n", "c")):
        b.add_diode(n, an, ca, g_on=1e3, g_off=1e-9)
    b.add_inductor("L", "p", "o", 20e-3)
    b.add_resistor("R", "o", "n", 5.0)
    b.add_switch("S", "o", "n", g_on=1e3, g_off=1e-9)
    return b


def test_probe_rows_keep_kcl_by_default():
    """Default options: the stored probe-sized rows of a conductance-form run
    (the post-edge samples and landings, trapezoidal probe solves) are refined,
    so node o's KCL holds there. Measured 2026-12-03: 3.1e-5 A on the 11 probe
    rows before, 9.1e-16 A after. Bound 1e-9 of the peak current (2.8e-9 A):
    four decades below the loss, six above what is measured. The ordinary rows
    are not refined: their residue is the conductance-form round-off, of the
    order of eps * (2L/h) * |v_L|, so KCL * h stays within 1e-18 .. 2e-17 A s
    (2026-12-11: 8.7e-12 A at h = 2e-6 s, 4.8e-10 A at 8.8e-9 s, 5.4e-9 A at
    1.4e-10 s)."""
    b = _bridge_rl()
    sf = p.make_pwm_switch_fn(frequency=2e3, duty=0.5, switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, engine="trbdf2", switch_fn=sf)
    h = np.diff(np.asarray(r.times))
    # The probe rows are 1.2-1.3e-13 s. The stage-point test (3.2) adds
    # ordinary steps down to 1.4e-10 s at the edges where the source crosses
    # zero (the bridge's 10 ns commutation), whose residue is the docstring's
    # round-off, so the probe rows are told apart by 1e-11 s.
    tiny = h <= 1e-11
    assert tiny.sum() > 5 and h[tiny].max() > 1e-14   # the 1.3e-13 s row is there
    i = {n: np.asarray(r.i(n), float)[1:] for n in ("L", "R", "S")}
    pk = float(np.max(np.abs(i["L"])))
    assert pk > 1.0
    ko = np.abs(i["L"] - i["R"] - i["S"])
    assert ko[tiny].max() < 1e-9 * pk
    assert r._trbdf2_stats["n_probe_refine_applied"] > 0


@pytest.mark.parametrize("on", [False, True])
def test_refine_probe_solves_option(on):
    """TrBdf2Options::refine_probe_solves (low-level keyword, default off):
    off, a conductance-form run refines its trapezoidal probe / landing solves
    only, above a backward error of 64 eps (8 applied on this run, 2026-12-03);
    on, its other probe-sized solves too (stage solves), above 1e-9. A step is
    kept only when it lowers the backward error."""
    b = _bridge_rl()
    sf = p.make_pwm_switch_fn(frequency=2e3, duty=0.5, switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    cache = p.PwlStateSpaceCache(b.graph, b.pool)
    cache.build_lazy(1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, st = p.run_transient_trbdf2(cache, b.graph, b.pool, t_start=0.0, t_end=2e-3,
                                       rtol=1e-5, atol=1e-8, h_init=1e-7, h_max=2e-5,
                                       switch_fn=sf, refine_probe_solves=on)
    assert st["n_probe_refine_applied"] > 0


def test_stage_solves_are_refined_only_where_a_node_group_is_weakly_held():
    """A probe-sized stage solve is refined only under a mask whose floating node
    group is held to ground by inductors and OFF leaks below 1e-7 S: the VSI star
    (test_spwm_triangle_carrier), the flyback example's switch node and the
    phase-shift full bridge (test_trbdf2_robustness, 1e-9 S leaks) keep their
    cures. synchronous_flyback's switch node is
    held by a 1e-6 S leak: refining its stage solves (32 730 refinements, every
    unknown moved <= 6e-9 relative) cost +38 % wall time. Its trapezoidal probe /
    landing solves are still refined: 116 measured 2026-12-17. Bound 2000: 16x
    below the refine-everything count, 17x above the measured one."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "benchmarks" / "tools")]
    import v1_reader
    c = v1_reader.load(root / "benchmarks/circuits/switching/isolated/synchronous_flyback.yaml")
    b, sfn, obs = c.build()
    kw = {"switch_fn": sfn} if sfn is not None else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, c.t_end, engine="trbdf2", t_start=c.t_start, **kw)
    n = r._trbdf2_stats["n_probe_refine_applied"]
    assert 0 < n <= 2000, n


def test_newton_branch_form_probe_rows_keep_kcl():
    """The probe-row pivot loss does not reach a Newton run: _kcl_circuit in
    branch form plus a Shockley diode on its own node (so every solve is a
    Newton solve, which the refinement never touches). Newton's own iteration
    corrects the node rows: measured 1.6e-16 A at o on the 56 probe rows
    (3.4e-6 A on the linear run before the refinement); bound 1e-9 of the peak."""
    b = _kcl_circuit(form="branch")
    b.add_resistor("Rx", "in", "x", 1e3)
    b.add_shockley_diode("DX", "x", "gnd")
    sf = p.make_pwm_switch_fn(frequency=2.5e3, duty=0.5, switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, engine="trbdf2", switch_fn=sf)
    h = np.diff(np.asarray(r.times))
    tiny = h <= 2e-3 * 1e-6
    assert tiny.sum() > 10 and h.min() < 1e-14   # the probe rows are there
    # every solve went through Newton: the linear refinement never ran
    st = r._trbdf2_stats   # the engine's stats dict (RunStats does not carry these keys)
    assert st["n_probe_refine_applied"] == 0 and st["n_probe_refine_rejected"] == 0
    i = {n: np.asarray(r.i(n), float)[1:] for n in ("L", "RL", "S", "G1", "F1", "IP")}
    pk = max(float(np.max(np.abs(v))) for v in i.values())
    ko = i["L"] - i["RL"] - i["S"] + i["G1"] + i["F1"] + i["IP"]
    assert np.max(np.abs(ko[tiny])) < 1e-9 * pk


@pytest.mark.parametrize("restart", [False, True])
def test_pwl_capacitor_current_integrates_to_c_dv_on_every_trapezoid_step(restart):
    """add-probes-and-recorders 6.2 on pwl: the trapezoid of the recorded capacitor
    current over each step equals C*dv of that step, measured against the largest
    per-step |C*dv| of the run (6.96e-7 C here; a per-step relative error is not
    defined where dv ~ 0). Measured 2.3e-13 on every trapezoid step. The restart
    rule's three SDIRK steps after each edge are not trapezoid steps (as TR-BDF2's
    BDF2 stage, DECISIONS 33): there the stored samples miss by up to 1.2e-7 of the
    scale and are left out; with the rule off every step is a trapezoid step.
    Why (review 2026-12-10n, re-measured): the miss is the h^3 error of a trapezoid
    taken over the stored samples, not of the step (8.3e-14 C at dt = 1e-7, 8x smaller
    per halving of dt; KCL holds to 7e-12 A; over the run the integral is 5.6e-9
    relative short of C*dv, and equal with the rule off): a reporting mismatch, not a
    charge error."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("R", "vout", "gnd", 5.0)
    sf = p.make_pwm_switch_fn(1e5, 0.5, b.switch_index_of("S"), b.graph.num_switches)
    r = p.simulate(b, t_end=2e-4, dt=1e-7, engine="pwl", switch_fn=sf,
                        record_currents=["C"], discontinuity_restart=restart)
    t, v, i = np.asarray(r.times), np.asarray(r.v("vout")), np.asarray(r.i("C"))
    np.testing.assert_allclose(np.diff(t), 1e-7, rtol=1e-9)   # edges every 50 steps
    q = 47e-6 * np.diff(v)
    err = np.abs(0.5 * (i[1:] + i[:-1]) * np.diff(t) - q) / np.abs(q).max()
    trap = np.ones(len(q), bool)
    if restart:
        trap[np.arange(len(q)) % 50 < 3] = False   # t = 0 and every gate edge
    # 1e-10: 440x the measured 2.3e-13, still 1000x under the 1.2e-7 restart-step miss
    assert err[trap].max() <= 1e-10
