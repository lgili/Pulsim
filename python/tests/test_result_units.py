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
    for expr in ("v(out)*i(L)", "v(in)-v(out)"):
        with pytest.raises(ValueError, match="several readings") as e:
            r.unit(expr)
        assert expr in str(e.value)
    for expr in ("-v(out)", "2*i(L)", "v(out)/2"):   # one reading: res[...] refuses it too
        with pytest.raises(ValueError, match="not a probe") as e:
            r.unit(expr)
        assert expr in str(e.value) and "several" not in str(e.value)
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
    # the record alone does not see its circuit: domain-bound members "?";
    # an energy is J in every domain
    assert rec.units == {"t": "s", "dW": "J", "charges": "?", "areas": "?",
                         "energies": "J", "lambda_": "?"}
    assert rr.record_units(rec) == {"t": "s", "dW": "J", "charges": "C", "areas": "?",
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


# --- review 2026-12-28 n1: readings that got a WRONG unit (a wrong unit is
# worse than none: where the circuit does not establish it, "?").

def _im():
    b = p.CircuitBuilder()
    for i, n in enumerate(("ua", "ub", "uc")):
        b.add_sine_voltage_source(f"V{i}", n, "gnd", 0.0, 100.0, 50.0, -2.094 * i)
    b.add_induction_machine_mna("M", "ua", "ub", "uc", "nn", "w", J=1e-2, R_s=0.5, L_ls=2e-3,
                                R_r=0.4, L_lr=2e-3, L_m=60e-3, pole_pairs=2)
    b.add_resistor("Bload", "w", "gnd", 10.0)
    return b


def test_induction_machine_rotor_flux_nodes_read_volt_seconds():
    b = _im()
    r = _run(b, 2e-4, "trbdf2")
    assert (r.unit("v(M_psi_ra)"), r.unit("M_psi_rb"), r.unit("i(M_Cra)"),
            r.unit("p(M_Cra)"), r.unit("v(w)"), r.unit("i(M_J)")) == (
        "V*s", "V*s", "V", "V*s*V", "rad/s", "N·m")
    su = dict(zip(b.state_var_names(), r.state_units))
    assert su["V(M_psi_ra)"] == su["V(M_psi_rb)"] == "V*s"
    with pytest.raises(ValueError, match="no unit"):
        r.unit("v(M_psi_ra,ua)")


def test_pmsm_angle_capacitor_carries_the_speed():
    b = _pmsm()
    r = _run(b, 2e-4, "trbdf2")
    assert (r.unit("i(M_theta)"), r.unit("i(M_J)"), r.unit("p(M_B)")) == ("rad/s", "N·m", "W")


def _dcm(declare=False):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 12.0)
    b.add_dc_machine("M", "a", "gnd", "w", R_a=1.0, L_a=1e-3, K=0.05, J=1e-4, B=1e-5,
                     T_load=0.01, theta_node="th")
    if declare:
        b.node("w", "mechanical")
    return b


@pytest.mark.parametrize("declare", [False, True])
def test_dc_machine_shaft_reads_mechanical_units(declare):
    b = _dcm(declare)
    r = _run(b, 1e-3, "trbdf2")
    assert (r.unit("v(w)"), r.unit("v(th)"), r.unit("i(M.j)"), r.unit("i(M.b)"),
            r.unit("i(M.tl)"), r.unit("i(M.th)"), r.unit("p(M.b)"), r.unit("v(a)"),
            r.unit("i(M.la)")) == ("rad/s", "rad", "N·m", "N·m", "N·m", "rad/s", "W", "V", "A")
    loss = {e["name"]: e["units"] for e in p.device_loss_summary(b, r)}
    assert (loss["M.b"]["P_avg"], loss["M.b"]["i_rms"]) == ("W", "N·m")
    assert loss["M.ra"]["P_avg"] == "W"


def test_magnetic_loss_entries_read_watts_and_joules():
    b = _magnetic()
    b.add_magnetic_resistance("Rm", "m1", "gnd", 100.0)
    b.add_saturable_permeance("Cs", "m1", "gnd", 76e-6, 72e-3, mu_r=2000.0, B_sat=0.35)
    r = _run(b, 1e-3, "trbdf2")
    loss = {e["name"]: e for e in p.device_loss_summary(b, r)}
    u = loss["Rm"]["units"]
    assert (u["R_m"] if "R_m" in u else u.get("R_ohms"), u["P_avg"], u["E_total"]) == (
        "A/V", "W", "J"), u
    assert loss["Cs"]["units"]["P_avg"] == "W", loss["Cs"]["units"]
    for e in loss.values():
        for k, unit in e["units"].items():
            if k.startswith("P_"):
                assert unit == "W", (e["name"], e["kind"], k, unit)
            if k.startswith("E_"):
                assert unit == "J", (e["name"], e["kind"], k, unit)


def test_thermal_power_reads_degc_watt_everywhere():
    b = _thermal()
    r = _run(b, 1e-3, "trbdf2")
    loss = {e["name"]: e["units"] for e in p.device_loss_summary(b, r)}
    assert r.unit("p(Rjc)") == loss["Rjc"]["P_avg"] == "degC*W"
    assert r.unit("p(Ta)") == "degC*W"


def test_shockley_breakdown_voltage_and_power_channels():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "k", 10.0)
    b.add_shockley_diode("D", "k", "gnd", 1e-12, 1.0)
    r = _run(b, 1e-5, "trbdf2")
    (e,) = [x for x in p.device_loss_summary(b, r) if x["name"] == "D"]
    assert "?" not in e["units"].values(), e["units"]
    if "BV" in e["units"]:
        assert e["units"]["BV"] == "V"
    with pytest.raises(ValueError, match="no power channel"):
        r.unit("R.power")


def test_a_name_that_is_both_node_and_device_is_refused():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_resistor("R", "in", "L", 1.0)
    b.add_inductor("L", "L", "gnd", 1e-3)
    r = _run(b, 1e-5, "trbdf2")
    with pytest.raises(ValueError, match='"L" is both a node and a device'):
        r.unit("L")
    assert (r.unit("R"), r.unit("in"), r.unit("v(L)"), r.unit("i(L)")) == ("A", "V", "V", "A")


def test_scope_prints_no_unit_where_none_is_established(monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = _thermal()
    r = _run(b, 1e-3, "pwl", dt=1e-5)
    real = p._pulsim.state_units
    monkeypatch.setattr(p._pulsim, "state_units", lambda bb: ["?" for _ in real(bb)])
    fig = p.scope(b, r, signals=["tj"])
    assert [a.get_ylabel() for a in fig.axes] == ["tj"]
    plt.close(fig)


_UNIT_BY_PREFIX = {"P": "W", "E": "J", "Q": "C", "t": "s", "n": "1", "duty": "1"}


@pytest.mark.parametrize("cfg", list(ENGINES))
def test_every_reference_loss_key_has_a_sound_unit(cfg):
    """Every device kind in the reference set, on every engine: every numeric
    loss key has a unit, none is "?", powers read W, energies J, charges C,
    times s, counts 1 (the review's usweep, kept as a test: ~3 s per engine)."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "benchmarks" / "tools")]
    import differential_runner as dr
    import v1_reader
    rels = [rel for rel, e in sorted(dr.load_triage().items()) if e["status"] == "runs"]
    assert len(rels) >= 100
    kinds, ran = set(), 0
    for rel in rels:
        case = v1_reader.load(root / "benchmarks" / rel)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b, sfn, obs = case.build()
                args = {k: v for k, v in ENGINES[cfg].items() if k != "dt"}
                if cfg == "pwl":
                    args["dt"] = case.dt
                args["t_start"] = case.t_start
                if sfn is not None:
                    args["switch_fn"] = sfn
                if obs is not None:
                    args["step_observer"] = obs
                x0 = None if case.uic else case._dc_start(b, sfn)
                if x0 is not None:
                    args["initial_state"] = x0
                res = p.simulate(b, case.t_end, **args)
                summary = p.device_loss_summary(b, res)
        except Exception:   # a reference this engine refuses: nothing to read
            continue
        ran += 1
        for rec in res.reinit_records:   # its own records are never refused as foreign
            res.record_units(rec)
        for e in summary:
            kinds.add(e.get("kind"))
            num = {k for k, v in e.items() if isinstance(v, (int, float))
                   and not isinstance(v, bool) and k != "branch_id"}
            assert set(e["units"]) == num, (rel, e["name"])
            for k, u in e["units"].items():
                assert u != "?", (rel, e["name"], k)
                want = _UNIT_BY_PREFIX.get(k.partition("_")[0])
                if want is not None:
                    assert u == want, (rel, e["name"], e["kind"], k, u)
    assert ran >= 90 and len(kinds) >= 4, (ran, sorted(kinds))   # dsed: 4 kinds, 104 refs


@pytest.mark.parametrize("flip", [False, True])
def test_dc_machine_shaft_unit_spreads_along_its_network(flip):
    # review n2: a spring + second inertia on the shaft read V / A before
    b = _dcm()
    b.add_inductor("K", *(("w", "w2") if flip else ("w2", "w")), 1e-3)
    b.add_capacitor("J2", "w2", "gnd", 1e-4)
    b.add_resistor("B2", "w2", "gnd", 1e3)
    r = _run(b, 1e-4, "trbdf2")
    assert (r.unit("v(w2)"), r.unit("i(J2)"), r.unit("i(B2)"), r.unit("i(K)")) == (
        "rad/s", "N·m", "N·m", "N·m")
    loss = {e["name"]: e["units"] for e in p.device_loss_summary(b, r)}
    assert (loss["B2"]["P_avg"], loss["B2"]["i_rms"]) == ("W", "N·m")


def test_a_device_between_two_units_reads_unknown():
    b = _im()
    b.add_resistor("R1", "M_psi_ra", "ua", 1e6)
    b.add_resistor("R2", "ub", "M_psi_rb", 1e6)
    r = _run(b, 1e-4, "trbdf2")
    assert (r.unit("i(R1)"), r.unit("p(R1)"), r.unit("i(R2)"), r.unit("p(R2)")) == ("?",) * 4
    assert (r.unit("v(ua)"), r.unit("v(M_psi_ra)")) == ("V", "V*s")


# --- review 2026-12-28 n2 leftovers


@pytest.mark.parametrize("machine", ["pmsm", "im"])
def test_machine_phase_channels_have_units_as_res_reads_them(machine):
    b = _pmsm() if machine == "pmsm" else _im()
    r = _run(b, 2e-4, "trbdf2")
    assert np.isfinite(np.asarray(r["M_a.power"])).all()   # res[...] reads it
    assert r.unit("M_a.power") == "W"
    with pytest.raises(ValueError, match="no power channel"):
        r.unit("Bload.power")   # res[...] refuses this one


def test_changelog_names_the_phase_current_spelling_both_readers_accept():
    """The CHANGELOG promised ``M_a.i(from)``, which neither ``res.unit`` nor
    ``res[...]`` reads; the spelling it names must be one both accept."""
    import pathlib
    log = (pathlib.Path(__file__).resolve().parents[2] / "CHANGELOG.md").read_text(encoding="utf-8")
    unreleased = log.split("## [Unreleased]", 1)[1].split("\n## [", 1)[0]
    assert "`i(M_a.from)`" in unreleased and "M_a.i(from)" not in unreleased
    r = _run(_pmsm(), 2e-4, "trbdf2")
    assert r.unit("i(M_a.from)") == "A"
    assert np.isfinite(np.asarray(r["i(M_a.from)"])).all()
    for read in (r.unit, r.__getitem__):
        with pytest.raises(ValueError):
            read("M_a.i(from)")


def test_unit_answers_are_cached_with_the_run_and_free_it():
    import gc
    import weakref
    b, fn = _buck()
    r = _run(b, 2e-5, "pwl", switch_fn=fn)
    assert "_unit_cache" not in r.__dict__   # simulate() computes no unit
    assert r.unit("v(out)") == "V" and r.state_units == r.state_units
    assert r._unit_cache["v(out)"] == "V"
    su = r.state_units
    su[0] = "x"   # a copy: the cache is not the caller's list
    assert r.state_units[0] == "V"
    w = weakref.ref(r)
    del r, su
    gc.collect()
    assert w() is None


def _clutch():
    """A DC machine's shaft coupled to a second inertia by an ideal switch
    (a clutch): closing it joins two capacitors with different speeds."""
    b = _dcm()
    b.add_ideal_switch("S", "w", "w2")
    b.add_capacitor("J2", "w2", "gnd", 1e-4, 0.0)
    b.add_resistor("B2", "w2", "gnd", 1e3)
    k = b.switch_index_of("S")

    def gate(t):
        m = p.SwitchStateMask(1)
        m.set(k, t > 2e-4)
        return m
    return b, gate


def test_a_clutch_record_never_reads_coulomb():
    b, gate = _clutch()
    r = _run(b, 4e-4, "pwl", dt=1e-6, switch_fn=gate, auto_regularize=False,
             on_impulse="record", discontinuity_restart=True)
    recs = [x for x in r.reinit_records if x.kind == "capacitor_loop"]
    assert recs, [x.kind for x in r.reinit_records]
    for rec in recs:
        u = r.record_units(rec)
        assert rec.devices == ["S"], rec.devices
        # S joins w (rad/s) to w2 (behind the switch: V): no one unit, never C
        assert u["charges"] == u["lambda_"] == "?", u
        # S's own unit is "?": the circuit does not establish the energy's unit either
        assert u["dW"] == u["energies"] == "?", u
        assert rec.units["dW"] == "J"   # the bare record cannot see the domain
        assert "C" not in rec.units.values()
    with pytest.raises(p.NetlistError, match='"S": pin to'):   # the far side cannot be declared
        b.node("w2", "mechanical")
        _run(b, 1e-5, "trbdf2", switch_fn=gate)


# --- review 2026-12-28 N3 leftovers


@pytest.mark.parametrize("order", ["none_first", "number_first"])
def test_loss_unit_cache_keys_on_which_values_are_numbers(order, monkeypatch):
    """The loss-unit cache is shared across calls: an entry seen once with
    ``P_avg=None`` must not leave a later numeric ``P_avg`` without a unit
    (nor the reverse give a ``None`` key a unit)."""
    from pulsim import _units
    monkeypatch.setattr(_units, "_LOSS_CACHE", {})
    b, _ = _buck()
    bid = b.branch_id_of("D")
    shapes = [{"kind": "diode", "branch_id": bid, "P_avg": None, "E_total": 1.0},
              {"kind": "diode", "branch_id": bid, "P_avg": 2.0, "E_total": 1.0}]
    if order == "number_first":
        shapes.reverse()
    for e in shapes:
        _units.add_loss_units([e], b)
        numeric = {k for k in ("P_avg", "E_total") if e[k] is not None}
        assert set(e["units"]) == numeric, e
        assert all(e["units"][k] == {"P_avg": "W", "E_total": "J"}[k] for k in numeric)


def test_record_units_refuses_a_record_of_another_circuit():
    """A record from another run's circuit was answered by device name only
    (or raised an unknown-node NetlistError): it is refused, naming what
    this circuit does not hold."""
    b, gate = _clutch()
    r = _run(b, 4e-4, "pwl", dt=1e-6, switch_fn=gate, auto_regularize=False,
             on_impulse="record", discontinuity_restart=True)
    (rec, *_) = [x for x in r.reinit_records if x.kind == "capacitor_loop"]
    assert r.record_units(rec)["dW"] == "?"   # its own run reads it (S: no one unit)
    other = _run(_thermal(), 1e-4, "pwl")
    with pytest.raises(p.NetlistError, match=r"names \['S'\], which this result's circuit "
                                             r"does not hold") as ei:
        other.record_units(rec)
    assert ei.value.device == "S"


def test_record_units_reads_a_dsed_node_row_record_of_its_own_run():
    """dsed names a constraint row "node b" (not a device): its own run's
    record is never refused as another circuit's."""
    b = p.CircuitBuilder()
    b.add_resistor("R1", "a", "gnd", 1.0)
    b.add_inductor("L1", "a", "b", 1e-3, 1.0)
    b.add_inductor("L2", "b", "gnd", 1e-3, 0.0)
    r = _run(b, 1e-4, "dsed")
    (rec,) = r.reinit_records
    assert rec.devices == ["node b"]
    assert r.record_units(rec)["dW"] == "J"
    other = _run(_thermal(), 1e-4, "pwl")
    with pytest.raises(p.NetlistError, match=r"names \['b'\]"):
        other.record_units(rec)


def test_a_thermal_impulse_energy_reads_degc_joule():
    """In a thermal network the record's dW is (1/2) C dT^2 in J/degC x degC^2:
    record_units names it degC*J; the bare record says J (it cannot see the
    domain) and its docs say so."""
    b = p.CircuitBuilder()
    b.node("t1", "thermal")
    b.node("t2", "thermal")
    b.add_resistor("Rth", "t1", "t2", 1.0)
    b.add_capacitor("Cth", "t2", "gnd", 1.0, 0.0)
    b.add_voltage_source("Tamb", "t2", "gnd", 25.0)
    r = _run(b, 1e-3, "dsed")
    (rec,) = r.reinit_records
    assert rec.dW == pytest.approx(0.5 * 1.0 * 25.0**2, rel=1e-6)
    u = r.record_units(rec)
    assert u["dW"] == u["energies"] == "degC*J", u
    assert "thermal" in type(rec).units.__doc__


@pytest.mark.parametrize("devices, unit", [
    (["Cj"], "degC*J"), (["Cj", "Rjc"], "degC*J"), (["Vp"], "J"),
    (["Cj", "Vp"], "?"),   # a thermal and an electrical device: no one unit (read degC*J)
])
def test_record_energy_unit_needs_one_domain(devices, unit):
    """Review of 6844e6f66: dW / energies read J only when every device's
    impulse energy is in joules, degC*J only when all are thermal; a mix of
    domains (or a device of unknown unit, the clutch above) reads "?"."""
    import types
    b = p.CircuitBuilder()   # the battery's thermal RC: heat from Vp's VCCS into degC nodes
    b.add_voltage_source("Ta", "ta", "gnd", 25.0)
    b.add_pwm_voltage_source("Vp", "x", "gnd", 10.0, 0.0, 1e3, 0.5)
    b.add_vccs("P", "x", "gnd", "gnd", "tj", 1.0)
    b.add_resistor("Rjc", "tj", "ta", 0.5)
    b.add_capacitor("Cj", "tj", "ta", 1e-3)
    for n in ("tj", "ta"):
        b.node(n, "thermal")
    r = _run(b, 1e-4, "pwl", dt=1e-6)
    rec = types.SimpleNamespace(kind="start_projection", devices=devices, area_nodes=[])
    u = r.record_units(rec)
    assert u["dW"] == u["energies"] == unit, u
