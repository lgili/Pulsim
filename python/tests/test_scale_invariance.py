"""Scale-invariance battery (add-variable-nominal-and-units design 4, task 2.4).

One circuit scaled over decades: impedance level kz (R, L x kz; C, g / kz),
voltage level kv (sources, V_f, V_T x kv). Per unit: v / kv, i kz / kv,
P kz / kv^2. A scale-free engine reads the same per-unit numbers and takes
the same steps at every level. Each cell is graded against its engine's own
kz = kv = 1 run:

1. the run completes;
2. every per-unit reading is within 2x the base run's own distance to the
   dsed base reading, floored at 1e-6 relative (the cross-platform band);
3. step / reject / edge counts are within 5 % (at least 2) of the base.

Nominals are declared on every cell (nu_v = 100 kv on nodes, nu_i = 10 kv/kz
on state branches). pwl reads them in Newton's step test (5.2), trbdf2 /
esdirk43 in the local-error floor (3.1, T1); dsed stores them only: the
control test pins what a run with them equals. The cells that fail
today fail exactly as ``MEASURED`` pins them (kind, and the number measured
on the 2026-12-29 build within a band): a crash or a new failure fails the
test; a cell that no longer fails passes. Each later phase of the change flips its
own (phase 3: the rest of the trbdf2 count spread and dsed's; phase 4: the
1e6 bridge refusals).
"""
from __future__ import annotations

import functools
import re
import warnings

import numpy as np
import pytest

import pulsim as p

KZ = (1e-3, 1.0, 1e6)
KV = (1e-6, 1.0, 1e4)
ENGINES = {
    "pwl": dict(engine="pwl"),
    "trbdf2": dict(engine="trbdf2"),
    "esdirk43": dict(engine="trbdf2", integrator="esdirk43"),
    "dsed": dict(engine="dsed"),
}


# --- circuits: (builder, t_end, pwl dt, readings(res, b, kz, kv))


def _diode(b, name, a, k, kz, kv):
    b.add_diode(name, a, k, 1e3 / kz, 1e-9 / kz, 0.0, 0.7 * kv, form="conductance")


def _loss(b, res, name):
    e = {x["name"]: x for x in p.device_loss_summary(b, res)}[name]
    return e["P_avg"]


def _edges(res):
    s = np.asarray(res.switch_states)
    s = s.reshape(len(res.times), -1)
    return int(np.count_nonzero(np.diff(s, axis=0)))


def halfwave(kz, kv):
    """100 V / 1 kHz, D1 + freewheel D2, 1 mH, 10 uF, 10 Ohm (design 3.1)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0 * kv, 1e3, 0.0)
    _diode(b, "D1", "a", "k", kz, kv)
    _diode(b, "D2", "gnd", "k", kz, kv)
    b.add_inductor("L", "k", "o", 1e-3 * kz)
    b.add_capacitor("C", "o", "gnd", 10e-6 / kz)
    b.add_resistor("R", "o", "gnd", 10.0 * kz)

    def read(r):
        return {"vo": r.avg("v(o)", 5e-3, 10e-3) / kv,
                "iL_rms": r.rms("i(L)", 5e-3, 10e-3) * kz / kv,
                "P_D2": _loss(b, r, "D2") * kz / kv**2,
                "edges": _edges(r)}
    return b, 10e-3, 1e-6, read


def bridge(kz, kv):
    """The light-load diode bridge of test_trbdf2_bridge_light_load at 1e4 Ohm."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0 * kv, 50.0, 0.0)
    for n, a, c in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        _diode(b, n, a, c, kz, kv)
    b.add_capacitor("C", "p", "n", 1e-3 / kz)
    b.add_resistor("R", "p", "n", 1e4 * kz)

    def read(r):
        return {"vC": (r.avg("v(p)", 0.05, 0.1) - r.avg("v(n)", 0.05, 0.1)) / kv,
                "edges": _edges(r)}
    return b, 0.1, 1e-5, read


def buck_l1(kz, kv):
    """24 V buck with a level-1 MOSFET (no body diode) and a freewheel diode,
    gate 0/10 V PWM 50 kHz, 100 uH, 20 uF, 4 Ohm."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 24.0 * kv)
    b.add_pwm_voltage_source("Vg", "g", "gnd", 10.0 * kv, 0.0, 50e3, 0.4)
    b.add_mosfet_level1("M", "in", "sw", "g", 20.0 / (kz * kv), 2.0 * kv,
                        0.02 / kv, 15.0 / kv, False)
    _diode(b, "D", "gnd", "sw", kz, kv)
    b.add_inductor("L", "sw", "o", 100e-6 * kz)
    b.add_capacitor("C", "o", "gnd", 20e-6 / kz)
    b.add_resistor("R", "o", "gnd", 4.0 * kz)

    def read(r):
        return {"vo": r.avg("v(o)", 0.5e-3, 1e-3) / kv,
                "iL_rms": r.rms("i(L)", 0.5e-3, 1e-3) * kz / kv,
                "P_D": _loss(b, r, "D") * kz / kv**2}
    return b, 1e-3, 1e-7, read


def thermal_rc(kz, kv):
    """A 10 W heat flow (half-wave pulsed: 5 W average) drawn OUT of tj (the
    VCCS's output runs gnd -> tj: tj averages about 20 degC) through a
    two-stage thermal RC (degC nodes) at 25 degC ambient: kv is the
    temperature level, kz the thermal resistance level."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Ta", "ta", "gnd", 25.0 * kv)
    b.add_pwm_voltage_source("Vp", "x", "gnd", 10.0 * kv, 0.0, 1e3, 0.5)
    b.add_vccs("P", "x", "gnd", "gnd", "tj", 1.0 / kz)
    b.add_resistor("Rjc", "tj", "tc", 0.5 * kz)
    b.add_capacitor("Cj", "tj", "ta", 1e-3 / kz)
    b.add_resistor("Rca", "tc", "ta", 1.0 * kz)
    b.add_capacitor("Cc", "tc", "ta", 1e-2 / kz)
    for n in ("tj", "tc", "ta"):
        b.node(n, "thermal")

    def read(r):
        return {"tj": r.avg("v(tj)", 5e-3, 10e-3) / kv,
                "tc": r.avg("v(tc)", 5e-3, 10e-3) / kv}
    return b, 10e-3, 1e-6, read


CIRCUITS = {"halfwave": halfwave, "bridge": bridge, "buck_l1": buck_l1, "thermal_rc": thermal_rc}
# the value oracle of each circuit's band; dsed refuses a level-1 MOSFET, so
# the buck is graded against pwl (whose own band is then the 1e-6 floor)
REFERENCE = {"buck_l1": "pwl"}


def _engines(circuit):
    return [e for e in ENGINES if not (circuit == "buck_l1" and e == "dsed")]


def declare_nominals(b, kz, kv):
    """nu_v = 100 kv on every node, nu_i = 10 kv / kz on every state branch."""
    for name in b.state_var_names():
        if name.startswith("V("):
            b.set_nominal(f"v({name[2:-1]})", 100.0 * kv)
        else:
            b.set_nominal(f"i({name[name.index('(') + 1:-1]})", 10.0 * kv / kz)


def run_cell(circuit, engine, kz, kv, *, nominals=True):
    """(readings, counts, warnings) of one cell; raises what the run raises."""
    b, t_end, dt, read = CIRCUITS[circuit](kz, kv)
    if nominals:
        declare_nominals(b, kz, kv)
    kw = dict(ENGINES[engine])
    if engine == "pwl":
        kw["dt"] = dt
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end, **kw)
        vals = read(r)
    counts = {"steps": int(r.num_steps())}
    st = getattr(r, "_trbdf2_stats", None)
    if isinstance(st, dict) and "n_reject" in st:
        counts["rejects"] = int(st["n_reject"])
    if "edges" in vals:
        counts["edges"] = vals.pop("edges")
    return vals, counts, [str(w.message) for w in caught], r


@functools.lru_cache(maxsize=None)
def _base(circuit, engine):
    vals, counts, _, _ = run_cell(circuit, engine, 1.0, 1.0)
    return vals, counts


def grade(circuit, engine, kz, kv):
    """The failures of one cell against the battery's three rules (a list
    of strings; empty = the cell passes)."""
    base_vals, base_counts = _base(circuit, engine)
    ref_vals, _ = _base(circuit, REFERENCE.get(circuit, "dsed"))
    try:
        vals, counts, warns, _ = run_cell(circuit, engine, kz, kv)
    except Exception as exc:   # rule 1: the run completes (a refusal is the reading)
        return [f"refused: {type(exc).__name__}: {str(exc)[:80]}"]
    bad = []
    for k, v in vals.items():
        band = max(2.0 * abs(base_vals[k] - ref_vals[k]), 1e-6 * max(abs(base_vals[k]), 1e-3))
        if not abs(v - base_vals[k]) <= band:
            bad.append(f"{k} {(v - base_vals[k]) / max(abs(base_vals[k]), 1e-3):+.2e} rel")
    for k, n in counts.items():
        if not abs(n - base_counts[k]) <= max(0.05 * base_counts[k], 2):
            bad.append(f"{k} {n} vs {base_counts[k]}")
    if circuit != "thermal_rc":   # a forbidden-state warning at one level only (design 3.1)
        bad += [f"warns: {w[:60]}" for w in warns if "forbids" in w]
    return bad


# Measured on the 2026-12-28 build (feat/nominal-phase2, nominals stored
# only): the failing cells and what they read. A cell not listed passes.
# N5 (2026-12-29): the fixed engine's nominal step test (5.2) cured the pwl
# buck_l1 cells at kv = 1e4 (P_D +5.61e-4 / +3.40e-4 at kz = 1e-3 / 1).
# N7 (2026-12-29): trbdf2 / esdirk43 read the nominals in the local-error floor
# (3.1, T1): 62 -> 42 failing cells, re-measured on that build. The halfwave's
# step counts (1081 .. 2647 against 2045) are within 5 % on every cell but one
# reject count; the readings that moved 1e-5 .. 1e-3 are inside the band except
# the buck at kz 1e6 / kv 1e-6. New, and pinned as measured: a few rejects where
# the base has none (thermal_rc and buck at kv = 1e-6: 4 .. 8 against 0), the
# tests of the engine that are still absolute (T3 .. T8, N12) seeing the level.
MEASURED: "dict[tuple, str]" = {
    ('bridge', 'dsed', 0.001, 1e-06): 'steps 4250 vs 4751',
    ('bridge', 'dsed', 0.001, 10000): 'steps 9898 vs 4751',
    ('bridge', 'dsed', 1, 1e-06): 'steps 3900 vs 4751',
    ('bridge', 'dsed', 1000000.0, 1e-06): 'steps 3493 vs 4751',
    ('bridge', 'dsed', 1000000.0, 1): 'steps 4510 vs 4751',
    # passes unperturbed (13 vs 14); the base reads 16 at some fuzz seeds
    ('bridge', 'esdirk43', 0.001, 1e-06): 'rejects 13 vs 16 at an ulp perturbation (round-off)',
    ('bridge', 'esdirk43', 0.001, 1): "warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'esdirk43', 0.001, 10000): "warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'esdirk43', 1, 1e-06): 'rejects 13 vs 16 at an ulp perturbation (round-off)',
    ('bridge', 'esdirk43', 1, 10000): "warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'esdirk43', 1000000.0, 1): "warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'esdirk43', 1000000.0, 10000): "warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'trbdf2', 0.001, 1e-06): 'rejects 73 vs 62',
    ('bridge', 'trbdf2', 0.001, 1): "rejects 93 vs 62; warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'trbdf2', 0.001, 10000): "rejects 73 vs 62; warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'trbdf2', 1, 1e-06): 'rejects 84 vs 62',
    ('bridge', 'trbdf2', 1, 10000): "rejects 84 vs 62; warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'trbdf2', 1000000.0, 1): "warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('bridge', 'trbdf2', 1000000.0, 10000): "warns: simulate(engine='trbdf2'): the variable-step engine held dio",
    ('buck_l1', 'esdirk43', 0.001, 1e-06): 'rejects 19 vs 22',
    ('buck_l1', 'esdirk43', 1, 1e-06): 'rejects 1 vs 22',
    ('buck_l1', 'esdirk43', 1000000.0, 1e-06): 'vo -6.04e-04 rel; iL_rms -5.77e-04 rel; P_D -5.32e-04 rel; rejects 153 vs 22',
    ('buck_l1', 'esdirk43', 1000000.0, 1): 'rejects 1 vs 22',
    ('buck_l1', 'pwl', 1000000.0, 1e-06): 'vo -4.90e-04 rel; iL_rms -4.83e-04 rel; P_D -4.17e-04 rel',
    ('buck_l1', 'trbdf2', 1000000.0, 1e-06): 'steps 1455 vs 1156; rejects 642 vs 9',
    # N9 (nominal as declared over the first 1e-6 of the span): a count only, fewer rejects
    # than the base cell (4 against 8; steps 1122 vs 1126); vo, iL_rms and P_D equal the base
    # cell's to 6 digits. Before: 11 vs 9 (inside the rule). Same on fuzz seeds 0..60.
    ('buck_l1', 'trbdf2', 1, 1e-06): 'rejects 4 vs 8',
    ('buck_l1', 'trbdf2', 1000000.0, 1): 'rejects 4 vs 8',
    ('halfwave', 'dsed', 0.001, 1e-06): 'steps 10422 vs 11312',
    ('halfwave', 'dsed', 1, 1e-06): 'steps 10062 vs 11312',
    ('halfwave', 'dsed', 1000000.0, 1e-06): 'steps 10062 vs 11312',
    ('halfwave', 'trbdf2', 0.001, 1e-06): 'rejects 156 vs 121',
    ('halfwave', 'trbdf2', 0.001, 10000): 'rejects 156 vs 121',
    ('halfwave', 'trbdf2', 1, 10000): 'rejects 156 vs 121',
    ('thermal_rc', 'dsed', 0.001, 1e-06): 'steps 441 vs 2668',
    ('thermal_rc', 'dsed', 1, 1e-06): 'steps 442 vs 2668',
    ('thermal_rc', 'dsed', 1000000.0, 1e-06): 'steps 441 vs 2668',
    # decided at round-off: 0 rejects unperturbed, 52 on 15 of 61 fuzz seeds (tools/fuzzplug.py)
    ('thermal_rc', 'trbdf2', 1000000.0, 10000): 'rejects 52 vs 0 at an ulp perturbation (round-off)',
    # decided at round-off (fuzz seeds 0..60 on the N8 build, tools/fuzzplug.py): the halfwave's reject count on
    # trbdf2 is 121 or 156, the bridge's 62 / 73 / 84 / 117 (esdirk43 14 / 17); these cells pass unperturbed and
    # fail on 29 .. 36 of 61 seeds (the esdirk43 bridge on 4)
    ('halfwave', 'trbdf2', 1000000.0, 1e-06): 'rejects 156 vs 121 at an ulp perturbation (round-off)',
    ('halfwave', 'trbdf2', 1000000.0, 1): 'rejects 156 vs 121 at an ulp perturbation (round-off)',
    ('halfwave', 'trbdf2', 1000000.0, 10000): 'rejects 156 vs 121 at an ulp perturbation (round-off)',
    ('halfwave', 'trbdf2', 1, 1e-06): 'rejects 156 vs 121 at an ulp perturbation (round-off)',
    ('halfwave', 'trbdf2', 0.001, 1): 'rejects 121 vs 156 at an ulp perturbation (round-off)',
    ('bridge', 'trbdf2', 1000000.0, 1e-06): 'rejects 62 vs 117 at an ulp perturbation (round-off)',
    ('bridge', 'esdirk43', 1000000.0, 1e-06): 'rejects 14 vs 17 at an ulp perturbation (round-off)',
}


def _cells():
    for c in CIRCUITS:
        for e in _engines(c):
            for kz in KZ:
                for kv in KV:
                    if kz == kv == 1.0:
                        continue
                    yield pytest.param(c, e, kz, kv, id=f"{c}-{e}-kz{kz:g}-kv{kv:g}")


_COUNTS = ("steps", "rejects", "edges")


def _kind(item):
    """(kind, number, base) of one grade() failure: a refusal or a warning is
    its own text (the exception type and the message head up to its first
    digit, 60 chars at most);
    ``"P_D +5.61e-04 rel"`` -> ("drift", 5.61e-4, None);
    ``"steps 1326 vs 2045"`` -> ("count", 1326, 2045)."""
    if item.startswith(("refused:", "warns:")):
        # the head before any number: an event time printed in the message
        # differs at round-off across platforms
        return re.split(r"\d", item[:60], maxsplit=1)[0], None, None
    key, num, *rest = item.split()
    if key in _COUNTS:
        return "count", float(num), float(rest[1])
    return "drift", abs(float(num)), None


def failure_kind_problems(bad, pinned):
    """What in a cell's failures ``bad`` is not the kind ``pinned`` records.
    Refusals and warnings must be the pinned ones (type and message head).
    Drifts and counts are decided at round-off (measured under fuzz seeds
    0..60: a pinned P_D +3.4e-4 read +1.8e-4, rejects 85 read 145, and a
    count can fail on a cell pinned for its warning only), so they are
    bounded, not matched: a drift at most 10x the largest pinned drift
    (1e-3 where none is pinned), a count at most 4x the larger of its
    base and its pinned value (50 at least). A failure the cell no longer
    has is not a problem (the cell got better)."""
    want = [_kind(x) for x in pinned.split("; ")]
    texts = {k for k, _, _ in want if k not in ("drift", "count")}
    drift_cap = 10.0 * max([v for k, v, _ in want if k == "drift"], default=1e-4)
    count_pin = max([v for k, v, _ in want if k == "count"], default=0.0)
    out = []
    for item in bad:
        k, v, base = _kind(item)
        if k == "drift":
            ok = v <= drift_cap
        elif k == "count":
            ok = v <= max(4.0 * max(base, count_pin), 50.0)
        else:
            ok = k in texts
        if not ok:
            out.append(f"{item!r} is not the failure pinned for this cell ({pinned!r})")
    return out


@pytest.mark.parametrize("circuit,engine,kz,kv", list(_cells()))
def test_scale_invariance_cell(circuit, engine, kz, kv):
    """A cell passes the battery's rules, or fails exactly the way MEASURED
    pins it (review of 6844e6f66: an xfail cell that crashed stayed XFAIL)."""
    bad = grade(circuit, engine, kz, kv)
    pinned = MEASURED.get((circuit, engine, kz, kv))
    if pinned is None:
        assert not bad, bad
    else:
        problems = failure_kind_problems(bad, pinned)
        assert not problems, problems


def test_failure_kind_check_catches_a_crash_and_a_moved_drift():
    pinned = "P_D +5.61e-04 rel; steps 1326 vs 2045"
    assert not failure_kind_problems(["P_D +1.8e-04 rel", "rejects 145 vs 84"], pinned)
    assert not failure_kind_problems([], pinned)   # cured: not a problem
    assert failure_kind_problems(["refused: RuntimeError: boom"], pinned)
    assert failure_kind_problems(["vo -1.0e-01 rel"], pinned)   # a blow-up
    assert failure_kind_problems(["steps 90000 vs 2045"], pinned)
    assert failure_kind_problems(["warns: held in a state its commutation rule forbids"], pinned)
    assert failure_kind_problems(["refused: ValueError: x"],
                                 "refused: SingularError: run_transient: the step ending at t ")
    # an event time in the message is not part of the kind
    assert not failure_kind_problems(["refused: UnsupportedError: dsed at t = 4.456483992e-05 s"],
                                     "refused: UnsupportedError: dsed at t = 4.456483993e-05 s: th")


@pytest.mark.parametrize("circuit,engine",
                         [(c, e) for c in CIRCUITS for e in _engines(c) if e != "pwl"])
def test_declared_nominals_change_no_number(circuit, engine):
    """A nominal of 1 on every unknown against nothing declared. dsed reads
    nominals in its pivot test only (4.1), which a healthy factor never
    reaches: every time and state is bit-identical. trbdf2 / esdirk43 read
    them in every atol test (3.1, atol * nu) under the cap (10 x the largest
    magnitude of the kind so far; as declared over the first 1e-6 of the span):
    a run that starts from zero is judged more tightly than atol until its
    values arrive, so at the base level the readings agree within 1e-5
    (measured worst 2.7e-7, halfwave P_D2 on trbdf2, 2031 steps for 2045; 2.5e-6
    before the start rule; the others <= 2.2e-9) and are not bit-equal.
    At the microvolt level they are not compared: 1 is a nominal 1e4 times
    too large there and is capped, and the undeclared run is the one that is
    off (P_D2 2.0e-3, iL_rms 4.9e-4 apart). The fixed engine reads them in
    its Newton step test (5.2): test_newton_nominal_scaling.py."""
    def declared(kz, kv):
        if engine == "dsed":
            return run_cell(circuit, engine, kz, kv)
        b, t_end, _, _ = CIRCUITS[circuit](kz, kv)
        for name in b.state_var_names():
            b.set_nominal(("v" if name.startswith("V(") else "i") + name[name.index("("):], 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end, **ENGINES[engine])
            return CIRCUITS[circuit](kz, kv)[3](r), r

    for kz, kv in ((1.0, 1.0), (1e6, 1e-6)):
        try:
            va, *_, a = run_cell(circuit, engine, kz, kv, nominals=False)
        except Exception as exc:
            if engine == "dsed":   # the microampere bridge: refused bare, factored declared (4.1)
                assert "singular" in str(exc)
                declared(kz, kv)
            else:                  # nominals of 1 scale no pivot: refused the same way
                with pytest.raises(type(exc)):
                    declared(kz, kv)
            continue
        vd, *_, d = declared(kz, kv)
        if engine == "dsed":
            assert np.array_equal(np.asarray(a.times), np.asarray(d.times))
            assert np.array_equal(np.asarray(a.states), np.asarray(d.states))
        elif kv == 1.0:
            for k, ref in va.items():
                assert vd[k] == pytest.approx(ref, rel=1e-5, abs=1e-300), k
