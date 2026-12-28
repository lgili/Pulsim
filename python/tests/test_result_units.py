"""Units on results (add-variable-nominal-and-units phase 1).

``res.unit(probe)`` reads the run's circuit domain tables: one circuit per
domain, on every engine configuration (pwl, trbdf2, trbdf2/esdirk43, dsed).
Reading a unit changes no number; the loss summary's ``units`` map and the
event records' ``units`` name every physical value.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

ENGINES = {
    "pwl": dict(engine="pwl", dt=1e-7),
    "trbdf2": dict(engine="trbdf2"),
    "esdirk43": dict(engine="trbdf2", integrator="esdirk43"),
    "dsed": dict(engine="dsed"),
}


def _run(b, t_end, cfg, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end, **{**ENGINES[cfg], **kw})


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("S", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    fn = p.make_pwm_switch_fn(frequency=50e3, duty=0.4, switch_idx=0, num_switches=2)
    return b, fn


def _thermal():
    """A loss current into a thermal RC ladder (degC nodes) beside an
    electrical RC (a cross-domain v(a,b) has two domains to name)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Ta", "ta", "gnd", 25.0)
    b.add_current_source("P", "gnd", "tj", 10.0)
    b.add_resistor("Rjc", "tj", "tc", 0.5)
    b.add_capacitor("Cj", "tj", "ta", 1e-3)
    b.add_resistor("Rca", "tc", "ta", 1.0)
    b.add_capacitor("Cc", "tc", "ta", 1e-2)
    for n in ("tj", "tc", "ta"):
        b.node(n, "thermal")
    b.add_voltage_source("Vx", "x", "gnd", 5.0)
    b.add_resistor("Rx", "x", "out", 10.0)
    b.add_capacitor("Cx", "out", "gnd", 1e-4)
    return b


def _pmsm():
    b = p.CircuitBuilder()
    for i, n in enumerate(("ua", "ub", "uc")):
        b.add_sine_voltage_source(f"V{i}", n, "gnd", 0.0, 12.0, 30.0, -2.094 * i)
    b.add_pmsm_mna("M", "ua", "ub", "uc", "nn", "w", "th", R_s=0.5, L_d=2e-3,
                   L_q=2e-3, psi_pm=0.05, pole_pairs=4, J=1e-3, B=1e-4)
    b.add_resistor("Bload", "w", "gnd", 100.0)
    return b


def _magnetic():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "e", "gnd", 0.0, 10.0, 1e3)
    b.add_resistor("Rs", "e", "p", 1.0)
    b.add_winding("W", "p", "gnd", "m1", "gnd", 20)
    b.add_permeance("Pc", "m1", "m2", 2.6e-6)
    b.add_air_gap("G", "m2", "gnd", 76e-6, 0.5e-3)
    return b


def test_buck_units_on_every_engine():
    b, fn = _buck()
    want = {"v(out)": "V", "v(in,out)": "V", "i(L)": "A", "i(R.to)": "A",
            "p(R)": "W", "S.on": "1", "out": "V", "L": "A", "gnd": "V"}
    for cfg in ENGINES:
        r = _run(b, 2e-4, cfg, switch_fn=fn)
        got = {k: r.unit(k) for k in want}
        assert got == want, cfg
        su = r.state_units
        assert len(su) == np.asarray(r.states).shape[1], cfg
        assert su[b.node_id_of("out")] == "V" and "A" in su, cfg


def test_thermal_units_and_a_cross_domain_difference_refused():
    b = _thermal()
    for cfg in ENGINES:
        r = _run(b, 1e-2, cfg, **({"dt": 1e-5} if cfg == "pwl" else {}))
        assert (r.unit("v(tj)"), r.unit("i(Rjc)"), r.unit("v(tj,tc)"),
                r.unit("v(tj,gnd)"), r.unit("tc"), r.unit("Rca"),
                r.unit("v(out)"), r.unit("i(Rx)")) == (
            "degC", "W", "degC", "degC", "degC", "W", "V", "A"), cfg
        with pytest.raises(ValueError, match=r'node "tj" is thermal \(degC\) and node '
                                             r'"out" is electrical \(V\)'):
            r.unit("v(tj,out)")
        su = r.state_units
        assert su[b.node_id_of("tj")] == "degC" and su[b.node_id_of("out")] == "V", cfg
        assert (r.unit("V(tj)"), r.unit("V(out)"), r.unit("Is(Vx)"), r.unit("Is(Ta)")) == (
            "degC", "V", "A", "W"), cfg
        loss = {e["name"]: e["units"] for e in p.device_loss_summary(b, r)}
        assert (loss["Rjc"]["i_rms"], loss["Rjc"]["P_avg"], loss["Rjc"]["R_ohms"]) == (
            "W", "degC*W", "degC/W"), cfg
        assert (loss["Rx"]["i_rms"], loss["Rx"]["P_avg"]) == ("A", "W"), cfg


def test_pmsm_speed_angle_and_shaft_torque():
    b = _pmsm()
    for cfg in ENGINES:
        try:
            r = _run(b, 2e-3, cfg, **({"dt": 1e-6} if cfg == "pwl" else {}))
        except p.UnsupportedError:   # an engine that refuses the machine: no result to read
            continue
        assert (r.unit("v(w)"), r.unit("v(th)"), r.unit("i(Bload)"), r.unit("v(ua)")) == (
            "rad/s", "rad", "N·m", "V"), cfg
        with pytest.raises(ValueError, match=r'"w" is mechanical \(rad/s\) and node "th" '
                                             r'is mechanical \(rad\)'):
            r.unit("v(w,th)")


def test_magnetic_pins_read_ampere_turns_and_flux_rate():
    b = _magnetic()
    for cfg in ENGINES:
        try:
            r = _run(b, 2e-3, cfg, **({"dt": 1e-6} if cfg == "pwl" else {}))
        except p.UnsupportedError:
            continue
        assert (r.unit("v(m1)"), r.unit("i(Pc)"), r.unit("i(G)"), r.unit("v(p)"),
                r.unit("i(Rs)")) == ("A", "V", "V", "V", "A"), cfg


def test_expressions_and_unknown_names_are_refused_by_name():
    b, fn = _buck()
    r = _run(b, 2e-5, "pwl", switch_fn=fn)
    for expr in ("v(out)*i(L)", "v(in)-v(out)", "-v(out)", "2*i(L)"):
        with pytest.raises(ValueError, match="several readings") as e:
            r.unit(expr)
        assert expr in str(e.value)
    with pytest.raises(p.NetlistError, match="nowhere"):
        r.unit("v(nowhere)")
    with pytest.raises(ValueError, match='channel "q"'):
        r.unit("S.q")


def test_reading_units_changes_no_number():
    b, fn = _buck()
    a = _run(b, 1e-4, "trbdf2", switch_fn=fn)
    x = _run(b, 1e-4, "trbdf2", switch_fn=fn)
    _ = (x.unit("v(out)"), x.state_units, p.device_loss_summary(b, x))
    assert np.array_equal(np.asarray(a.times), np.asarray(x.times))
    assert np.array_equal(np.asarray(a.states), np.asarray(x.states))


@pytest.mark.parametrize("cfg", list(ENGINES))
def test_every_loss_key_has_a_unit(cfg):
    b, fn = _buck()
    r = _run(b, 2e-4, cfg, switch_fn=fn)
    s = p.device_loss_summary(
        b, r, switch_fn=fn,
        switch_specs={"S": {"E_on_ref": 1e-6, "E_off_ref": 1e-6, "V_ref": 12.0, "I_ref": 1.0}},
        diode_specs={"D": {"Q_rr": 25e-9}},
        core_loss_specs={"L": {"material": "N87", "N_turns": 20, "A_core": 1e-4,
                               "V_core": 5e-6, "use_igse": True}})
    assert {e["name"] for e in s} >= {"S", "D", "L", "R"}
    seen = set()
    for e in s:
        num = {k for k, v in e.items() if isinstance(v, (int, float))
               and not isinstance(v, bool) and k != "branch_id"}
        assert set(e["units"]) == num, (cfg, e["name"])
        assert "?" not in e["units"].values(), (cfg, e["name"], e["units"])
        seen |= num
        for k, u in (("P_avg", "W"), ("E_total", "J"), ("i_rms", "A"), ("E_sw_total", "J"),
                     ("P_core_avg", "W"), ("B_peak", "T"), ("n_turn_on_events", "1")):
            if k in e["units"]:
                assert e["units"][k] == u, (cfg, e["name"], k)
    assert {"P_avg", "E_total", "i_rms", "E_sw_total", "P_core_avg"} <= seen, sorted(seen)


def test_event_records_name_their_units():
    b, fn = _buck()
    r = _run(b, 2e-4, "pwl", switch_fn=fn)
    evs = list(r.commutation_events)
    for ev in evs:
        assert ev.units == {"t_estimated": "s"}
    assert p._pulsim.ReinitRecord.units.__doc__ and p._pulsim.CommutationEvent.units.__doc__
    # a capacitor loop closed by an ideal switch: one record, lambda in C
    # (test_branch_form_review's M2 loop)
    bb = p.CircuitBuilder()
    bb.add_capacitor("C1", "a", "gnd", 1e-6, 8.0)
    bb.add_capacitor("C2", "b", "gnd", 1e-6, 0.0)
    bb.add_resistor("R1", "a", "gnd", 1e9)
    bb.add_resistor("R2", "b", "gnd", 1e9)
    bb.add_ideal_switch("S2", "c", "b")
    bb.add_ideal_switch("S1", "a", "c")
    k1, k2 = bb.switch_index_of("S1"), bb.switch_index_of("S2")

    def gate(t):
        m = p.SwitchStateMask(2)
        m.set(k2, True)
        m.set(k1, t > 5e-6)
        return m
    rr = _run(bb, 2e-5, "pwl", dt=1e-6, switch_fn=gate, auto_regularize=False,
              on_impulse="record", discontinuity_restart=True)
    (rec,) = rr.reinit_records
    assert rec.kind == "capacitor_loop"
    assert rec.units == {"t": "s", "dW": "J", "charges": "C", "areas": "V*s",
                         "energies": "J", "lambda_": "C"}


def test_scope_labels_axes_with_units():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = _thermal()
    r = _run(b, 1e-3, "pwl", dt=1e-5)
    fig = p.scope(b, r, signals=["tj", "out"])
    assert [a.get_ylabel() for a in fig.axes] == ["tj [degC]", "out [V]"]
    plt.close(fig)
