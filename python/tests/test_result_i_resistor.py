"""Regression: ``SimulationResult.i(name)`` now also works on
**resistor** branches by reconstructing the current from the two
terminal node voltages and the resistor's stored ``R_ohms``
(``i = (V_from − V_to) / R``).

**Why this exists.** PulsimGUI integrates ``current_probe`` virtual
components by stamping a low-value (``1e-4 Ω`` default) bypass
resistor named ``__IP_BYPASS_<probe>`` in series with the measured
branch. Pre-fix the GUI had to reconstruct the probe current
manually because ``result.i(<bypass_name>)`` only worked for
inductors / voltage sources and threw ``NotImplementedError`` on
resistors. The reconstruction path
(``_repair_current_probe_channels_from_bypass`` in the GUI)
duplicated work the kernel could do trivially.

Extending ``result.i`` covers the case in one place:

* Inductor / voltage-source branches keep reading the state
  variable in O(1).
* **Resistor branches** reconstruct ``i = (V_from − V_to) / R``
  from the result's per-step node voltages.
* Capacitor / diode / MOSFET / switch branches still raise
  ``NotImplementedError`` pointing the caller at
  ``device_loss_summary`` (their reconstruction needs a kind-specific
  stamp evaluation that lives in ``pulsim.losses``).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import pulsim as p


# ---------------------------------------------------------------------------
# 1. Trivial DC — V_in / R loop
# ---------------------------------------------------------------------------
def test_dc_loop_resistor_current():
    """5 V across a 100 Ω resistor → 0.05 A everywhere in time.

    Pins the steady-state reconstruction: pure resistive load, no
    reactive transient — ``i_R`` is constant 50 mA from the first
    sample.
    """
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", 5.0)
    b.add_resistor("R1", "vin", "gnd", 100.0)

    res = p.simulate(b, t_end=1e-3, dt=1e-5)
    i_R = res.i("R1")
    assert isinstance(i_R, np.ndarray)
    assert i_R.shape[0] == res.num_steps()
    # 5 V / 100 Ω = 50 mA. Skip the t=0 sample — pulsim records the
    # provided ``initial_state`` at sample 0 (all-zeros unless the
    # caller seeds ICs), and the steady-state DC value lands from
    # sample 1 onward.
    np.testing.assert_allclose(i_R[1:], 0.05, atol=1e-9)
    # Time-indexed access also works.
    assert float(res.i("R1", -1)) == pytest.approx(0.05, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. Sign convention follows the add_resistor(from, to) order
# ---------------------------------------------------------------------------
def test_resistor_current_sign_follows_from_to_order():
    """``i_R > 0`` when conventional current flows from `from_node`
    to `to_node`. Same convention as inductors and voltage sources."""
    # 10 V on "p" → R → "gnd". add_resistor("Rfwd", "p", "gnd", ...) →
    # current 1 A flows p → gnd, so result.i("Rfwd") > 0.
    b_fwd = p.CircuitBuilder()
    b_fwd.add_voltage_source("V_p", "p", "gnd", 10.0)
    b_fwd.add_resistor("Rfwd", "p", "gnd", 10.0)
    res_fwd = p.simulate(b_fwd, t_end=1e-4, dt=1e-5)
    i_fwd = float(res_fwd.i("Rfwd", -1))
    assert i_fwd == pytest.approx(1.0, rel=1e-6)

    # Swap node order — physically same current but result.i reports
    # opposite sign because add_resistor's from/to is flipped.
    b_rev = p.CircuitBuilder()
    b_rev.add_voltage_source("V_p", "p", "gnd", 10.0)
    b_rev.add_resistor("Rrev", "gnd", "p", 10.0)
    res_rev = p.simulate(b_rev, t_end=1e-4, dt=1e-5)
    i_rev = float(res_rev.i("Rrev", -1))
    assert i_rev == pytest.approx(-1.0, rel=1e-6)


# ---------------------------------------------------------------------------
# 3. RC charging transient — exponential approach
# ---------------------------------------------------------------------------
def test_rc_transient_resistor_current_decays_exponentially():
    """RC: ``V_in = 5 V``, ``R = 1 kΩ``, ``C = 1 µF`` → τ = 1 ms.

    The current through R decays as ``i_R(t) = (V_in / R)·exp(−t/τ)``.
    Check the analytical envelope at a few sample points.
    """
    V_in = 5.0
    R = 1e3
    C = 1e-6
    tau = R * C   # 1 ms

    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", V_in)
    b.add_resistor("R1", "vin", "n1", R)
    b.add_capacitor("C1", "n1", "gnd", C)

    t_end = 5 * tau
    dt = tau / 100
    res = p.simulate(b, t_end=t_end, dt=dt)
    times = np.asarray(res.times)
    i_R = res.i("R1")

    # Analytical: i_R(t) = (V_in / R) · exp(−t/τ). Numerical kernel
    # error stays under 1 mA after the first 5 samples (warm-up).
    expected = (V_in / R) * np.exp(-times / tau)
    np.testing.assert_allclose(i_R[5:], expected[5:],
                                  atol=5e-5, rtol=2e-3)


# ---------------------------------------------------------------------------
# 4. PulsimGUI use case — current_probe via bypass resistor
# ---------------------------------------------------------------------------
def test_bypass_resistor_pattern_recovers_probed_current():
    """Mimics PulsimGUI's `current_probe` virtual component pattern:
    a tiny bypass resistor named ``__IP_BYPASS_<probe>`` sits in
    series with the measured branch. The user wants
    ``result.i("__IP_BYPASS_<probe>")`` to return that branch's
    current; the rest of the pipeline (downstream R load) sees the
    bypass as nearly transparent (``1e-4 Ω`` vs ``100 Ω`` load).

    Plant: 10 V source → __IP_BYPASS → R_load=100 Ω → gnd. Probe
    current should be 10/100 ≈ 0.1 A (bypass adds ~1 µV of drop).
    """
    R_load = 100.0
    R_bypass = 1e-4

    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", 10.0)
    b.add_resistor("__IP_BYPASS_I_L", "vin", "n_probe", R_bypass)
    b.add_resistor("R_load", "n_probe", "gnd", R_load)

    res = p.simulate(b, t_end=1e-3, dt=1e-5)
    i_probe = res.i("__IP_BYPASS_I_L")
    i_load = res.i("R_load")
    # Both should agree on the loop current (series circuit).
    np.testing.assert_allclose(i_probe, i_load, atol=1e-9)
    # Expected ≈ 10 V / (100 + 1e-4) Ω ≈ 0.0999999 A
    assert float(i_probe[-1]) == pytest.approx(
        10.0 / (R_load + R_bypass), rel=1e-9)


# ---------------------------------------------------------------------------
# 5. Backward compat — non-resistor non-inductor still raises
# ---------------------------------------------------------------------------
def test_capacitor_branch_reconstructs_via_dvdt():
    """add-probes-and-recorders 6.1 (BREAKING): ``res.i(C)`` is the
    companion current the integrator committed, recorded when the run
    names the capacitor (``record_currents=``); a run that does not name
    it refuses by name. The old ``C · dv/dt`` is ``res.derived.i_smooth``,
    which still matches Ohm's law on the series R to the old tolerance."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", 5.0)
    b.add_resistor("R1", "vin", "n1", 1e3)
    b.add_capacitor("C1", "n1", "gnd", 1e-6)

    res = p.simulate(b, t_end=5e-3, dt=1e-5)
    with pytest.raises(p.UnsupportedError, match="record_currents") as e:
        res.i("C1")
    assert e.value.feature == "record_currents" and "i_smooth" in str(e.value)
    i_R = res.i("R1")
    # the interior; one-sided gradient error at the first / last samples
    np.testing.assert_allclose(res.derived.i_smooth("C1")[5:-5], i_R[5:-5],
                               atol=1e-6, rtol=1e-3)
    with pytest.raises(ValueError, match="linear capacitor"):
        res.derived.i_smooth("R1")
    with pytest.raises(p.UnsupportedError, match="record_currents"):
        p.simulate(b, t_end=5e-3, engine="dsed", record_currents=["C1"])
    with pytest.raises(ValueError, match="not a linear capacitor"):
        p.simulate(b, t_end=5e-3, dt=1e-5, record_currents=["R1"])


def _buck_with_node_capacitor():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 24.0)
    b.add_switch("S", "in", "sw", g_on=1e3, g_off=1e-9)
    b.add_diode("D", "gnd", "sw", g_on=1e3, g_off=1e-9)
    b.add_capacitor("Cs", "sw", "gnd", 2e-9)     # on the switching node
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6)    # the output capacitor
    b.add_resistor("R", "out", "gnd", 5.0)
    return b


@pytest.mark.parametrize("kw", [dict(engine="pwl", dt=2e-7),
                                dict(engine="pwl", dt=2e-7, discontinuity_restart=True),
                                dict(engine="trbdf2")],
                         ids=["pwl", "pwl_restart", "trbdf2"])
def test_capacitor_current_is_the_committed_one_kcl_at_every_row(kw):
    """KCL at both nodes of a buck with the committed capacitor currents,
    every stored row after the start (incl. the edge / post-edge rows)."""
    b = _buck_with_node_capacitor()
    sw = p.make_pwm_switch_fn(frequency=50e3, duty=0.4,
                              switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    r = p.simulate(b, 3e-4, switch_fn=sw, record_currents=["C", "Cs"], **kw)
    t = np.asarray(r.times)
    i = {n: np.asarray(r.i(n), float) for n in ("S", "D", "L", "R", "C", "Cs")}
    vo, vs = np.abs(np.asarray(r.v("out"))), np.abs(np.asarray(r.v("sw")))
    # The solve's backward error on a node row: 64 eps x (sum of |terms| +
    # sum of G·|v| over the conductances at the node); a companion's
    # G <= 8C/h (trapezoid 2C/h, TR-BDF2 stages 2C/(gamma h) and
    # (2-gamma)C/((1-gamma)h), restart C/(gamma h)), h the row spacing.
    # Measured max residual / bound: 0.007 / 0.045 / 0.094.
    h = np.r_[np.inf, np.diff(t)]
    eps = np.finfo(float).eps
    k_out = i["L"] - i["C"] - i["R"]
    b_out = 64 * eps * (abs(i["L"]) + abs(i["C"]) + abs(i["R"]) + (8 * 47e-6 / h + 0.2) * vo)
    k_sw = i["S"] + i["D"] - i["L"] - i["Cs"]
    b_sw = 64 * eps * (abs(i["S"]) + abs(i["D"]) + abs(i["L"]) + abs(i["Cs"])
                       + 1e3 * (24 + 2 * vs) + 8 * 2e-9 / h * vs)
    assert np.all(abs(k_out) <= b_out)
    assert np.all(abs(k_sw) <= b_sw)
    # row 0 is the solved start row: each capacitor's current is the one that
    # closes KCL there (the start companion's 0 A before 2026-12-03): the ON
    # switch (1 kS) puts 24 V onto Cs held at 0 V, 24 kA; nothing reaches C
    assert abs(i["C"][0]) <= 1e-12 * 24.0e3 and i["Cs"][0] == pytest.approx(24.0e3, rel=1e-9)
    # the old reading does not hold KCL: tens of mA at the output node
    k_old = i["L"] - np.asarray(r.derived.i_smooth("C")) - i["R"]
    assert np.max(abs(k_old[1:])) > 1e-4


# ---------------------------------------------------------------------------
# 6. Helpful fuzzy-match still works on typos
# ---------------------------------------------------------------------------
def test_typo_on_resistor_name_raises_fuzzy_hint():
    """The unknown-name path goes through the same fuzzy-match that
    inductors/sources used. Verifying it still fires when the typo'd
    name would have resolved to a resistor."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", 5.0)
    b.add_resistor("R_load", "vin", "gnd", 100.0)

    res = p.simulate(b, t_end=1e-4, dt=1e-5)
    with pytest.raises(p.NameNotFoundError) as exc:
        res.i("R_lood")     # typo
    assert "R_load" in exc.value.suggestions


# ---------------------------------------------------------------------------
# 7. Mixed circuit — inductor + resistor both work via the same .i()
# ---------------------------------------------------------------------------
def test_RL_circuit_inductor_and_resistor_currents_match():
    """RL step response: i_R == i_L at every step (series loop).

    Pins that the resistor path didn't regress the existing inductor
    path AND that both readings agree (they MUST in a series loop —
    physical constraint, KCL)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", 5.0)
    b.add_resistor("R1", "vin", "n1", 10.0)
    b.add_inductor("L1", "n1", "gnd", 1e-3)

    res = p.simulate(b, t_end=1e-3, dt=1e-5)
    i_R = res.i("R1")
    i_L = res.i("L1")
    np.testing.assert_allclose(i_R, i_L, atol=1e-9)
    # Final value approaches V/R = 0.5 A.
    assert float(i_L[-1]) == pytest.approx(0.5, rel=1e-2)
    _ = math   # silence unused import (kept for symmetry with neighbours)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_capacitor_current_row_zero_of_a_resumed_run(engine):
    """A resumed run's row 0 reads the history loaded from the snapshot:
    the first half's last committed current (split off an edge)."""
    b = _buck_with_node_capacitor()
    sw = p.make_pwm_switch_fn(frequency=50e3, duty=0.4,
                              switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    kw = dict(dt=2e-7) if engine == "pwl" else {}
    a = p.simulate(b, 1.03e-4, engine=engine, switch_fn=sw, record_currents=["C"], **kw)
    r = p.simulate(b, 2e-4, engine=engine, switch_fn=sw, record_currents=["C"],
                   t_start=float(a.times[-1]), resume_from=a.final_snapshot, **kw)
    i_end = float(a.i("C")[-1])
    assert abs(i_end) > 1.0   # the seam carries ripple current (control)
    assert r.i("C")[0] == pytest.approx(i_end, rel=1e-6)


@pytest.mark.parametrize("kind", ["capacitor", "nonlinear_capacitor"])
def test_capacitor_current_row_zero_of_a_resume_from_an_edge_snapshot(kind):
    """DECISIONS #68: a trbdf2 snapshot taken ON a gate edge holds the
    pre-edge x with the post-edge slots; it carries the pre-edge device
    state too, so row 0 of the resumed run is the unsplit run's left-limit
    row there (it read the post-edge -0.099 A against 0 before). The
    pickled copy keeps it; a field-20 tuple without it loads as before."""
    import pickle
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_switch("S", "in", "a", g_on=1e3, g_off=1e-9)
    b.add_resistor("Rp", "a", "gnd", 100.0)
    b.add_resistor("Rs", "a", "x", 1.0)
    if kind == "capacitor":
        b.add_capacitor("X", "x", "gnd", 1e-6)
        kw = dict(record_currents=["X"])
    else:
        b.add_nonlinear_capacitor("X", "x", "gnd", 1e-6, 5.0, 0.5)
        kw = {}
    sw = p.make_pwm_switch_fn(frequency=10e3, duty=0.5,
                              switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    u = p.simulate(b, 3e-4, engine="trbdf2", switch_fn=sw, **kw)
    a = p.simulate(b, 1.5e-4, engine="trbdf2", switch_fn=sw, **kw)
    snap = a.final_snapshot
    assert snap.post_edge_derivatives   # the case (control)
    te = float(a.times[-1])
    left = float(u.i("X")[np.flatnonzero(abs(np.asarray(u.times) - te) < 1e-12)[0]])
    assert abs(left) < 1e-9             # the unsplit run's left-limit row
    for s in (snap, pickle.loads(pickle.dumps(snap))):
        r = p.simulate(b, 3e-4, engine="trbdf2", switch_fn=sw, t_start=te,
                       resume_from=s, **kw)
        # the unsplit left limit and KCL at the seam row (both ~0 A against
        # the 0.099 A post-edge current: 1e-9 is round-off of 10 V / 1 ohm)
        assert abs(float(r.i("X")[0]) - left) < 1e-9
        assert abs(float(r.i("X")[0]) - float(r.i("Rs")[0])) < 1e-9
    state = list(snap.__getstate__())
    assert len(state[20]) == 3          # (anchor, reason, pre-edge state)
    state[20] = tuple(state[20][:2])    # a snapshot written before #68
    old = type(snap).__new__(type(snap))
    old.__setstate__(tuple(state))
    r = p.simulate(b, 3e-4, engine="trbdf2", switch_fn=sw, t_start=te,
                   resume_from=old, **kw)
    assert abs(float(r.i("X")[0]) + 0.099) < 1e-3   # the post-edge slots, as before


def test_capacitor_current_row_zero_of_a_pwl_resume_at_an_event_row():
    """pwl: a snapshot at a row whose step a diode event split (DCM buck),
    and one inside the restart window after it: row 0 of the resumed run
    is the unsplit run's row there, bit for bit (event rows are on the grid)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 24.0)
    b.add_switch("S", "in", "sw", g_on=1e3, g_off=1e-9)
    b.add_diode("D", "gnd", "sw", g_on=1e3, g_off=1e-9)
    b.add_capacitor("Cs", "sw", "gnd", 2e-9)
    b.add_inductor("L", "sw", "out", 10e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("R", "out", "gnd", 100.0)
    sw = p.make_pwm_switch_fn(frequency=50e3, duty=0.2,
                              switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    kw = dict(engine="pwl", dt=3e-7, switch_fn=sw, record_currents=["C", "Cs"],
              discontinuity_restart=True)
    u = p.simulate(b, 2e-4, **kw)
    m = np.asarray(u.switch_states)[:, 1]
    k = int(np.flatnonzero(m[1:] != m[:-1])[-1]) + 1   # the last diode event row
    for j in (k, k + 1):
        a = p.simulate(b, float(u.times[j]), **kw)
        r = p.simulate(b, 2e-4, t_start=float(a.times[-1]),
                       resume_from=a.final_snapshot, **kw)
        for n in ("C", "Cs"):
            assert float(r.i(n)[0]) == float(u.i(n)[j])


def test_record_currents_edges_empty_alias_nested():
    """Review of dev9c: [] asks for nothing (no recursion); an alias names
    its capacitor; a simulate inside a run (a callback) has its own names;
    i_smooth refuses a non-capacitor before the state fast paths."""
    def rc(name):
        b = p.CircuitBuilder()
        b.add_voltage_source("V1", "vin", "gnd", 5.0)
        b.add_resistor("R1", "vin", "n1", 1e3)
        b.add_capacitor(name, "n1", "gnd", 1e-6)
        return b
    b = rc("C1")
    r = p.simulate(b, 1e-4, dt=1e-5, record_currents=[])
    with pytest.raises(p.UnsupportedError, match="record_currents"):
        r.i("C1")
    with pytest.raises(ValueError, match="linear capacitor"):
        r.derived.i_smooth("V1")
    b.set_alias("Cout", branch="C1")
    r = p.simulate(b, 1e-4, dt=1e-5, record_currents=["Cout"])
    np.testing.assert_array_equal(r.i("Cout"), r.i("C1"))
    other, seen = rc("CX"), []

    def cont():
        if not seen:
            seen.append(p.simulate(other, 1e-5, dt=1e-6, record_currents=["CX"]).i("CX")[-1])
            seen.append(getattr(p.simulate(other, 1e-5, dt=1e-6), "_xdev_trace", None))
        return True
    r = p.simulate(rc("C1"), 1e-4, dt=1e-5, record_currents=["C1"], should_continue=cont)
    assert seen[0] > 0 and seen[1] is None
    np.testing.assert_allclose(r.i("C1")[1:], r.i("R1")[1:], rtol=1e-6, atol=1e-12)
