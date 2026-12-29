"""Bad input is refused or told at the entry every engine shares (wave 64a-7 item 5).

On 94aee20b9 (and 3.1.0) all of it was accepted silently: add_resistor(R=0) read i = inf,
R = NaN a NaN result, C = 0 ran, simulate(t_end=1e-3, dt=2e-3) returned one row at t = 0,
make_pwm_switch_fn(frequency=-1) built a flat-OFF schedule and duty=1.5 a held switch.
The check sits in CircuitBuilder.build(), which simulate() calls once per run above the
engine dispatch. The 114 references and the 78 GUI example conversions pass it with no
warning and no refusal (measured with the same rule before it landed).
"""
import math
import warnings

import numpy as np
import pytest

import pulsim as p

ENGINES = [("pwl", dict(dt=1e-6)), ("trbdf2", {}), ("dsed", {})]


def _rc(R=1e3, C=1e-6, L=None, V=10.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", V)
    b.add_resistor("R1", "a", "k", R)
    if L is not None:
        b.add_inductor("L1", "k", "m", L)
        b.add_resistor("R2", "m", "gnd", 1.0)
    b.add_capacitor("C1", "k", "gnd", C)
    return b


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("build, device, text", [
    (lambda: _rc(R=math.nan), "R1", "R = nan"),
    (lambda: _rc(R=math.inf), "R1", "not a finite number"),   # stored G = 0 is finite: see below
    (lambda: _rc(C=math.nan), "C1", "C_farads = nan"),
    (lambda: _rc(L=math.inf), "L1", "L_henries = inf"),
    (lambda: _rc(V=math.nan), "V1", "V = nan"),
    (lambda: _rc(R=0.0), "R1", "R = 0 is no resistor"),
], ids=["R_nan", "R_inf", "C_nan", "L_inf", "V_nan", "R_zero"])
def test_a_value_no_run_can_use_is_refused_naming_device_and_parameter(engine, kw, build, device, text):
    if text == "not a finite number":
        pytest.skip("R = inf is stored as G = 0, an open branch: finite, kept")
    with pytest.raises(p.NetlistError, match=text) as e:
        p.simulate(build(), 1e-4, engine=engine, **kw)
    assert e.value.device == device and f"'{device}'" in str(e.value)


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_negative_or_zero_elements_run_with_one_warning_naming_them(engine, kw):
    b = _rc(R=-5.0, C=1e-6, L=1e-3)
    b.add_capacitor("C0", "m", "gnd", 0.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            p.simulate(b, 1e-5, engine=engine, **kw)
        except p.PulsimError:
            pass   # what the engine makes of a negative resistor is its own matter
    told = [str(x.message) for x in w if "negative or zero element value" in str(x.message)]
    assert len(told) == 1, told
    assert "R1 (R = -5)" in told[0] and "C0 (C = 0)" in told[0] and "L1" not in told[0]


def test_ordinary_values_say_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rc(L=1e-3).build()


def test_a_step_longer_than_the_run_is_refused_on_the_fixed_step_engine():
    with pytest.raises(p.OptionsError, match="dt = 0.002 s is longer than the run") as e:
        p.simulate(_rc(), 1e-3, engine="pwl", dt=2e-3)
    assert e.value.option == "dt"
    r = p.simulate(_rc(), 1e-3, engine="pwl", dt=1e-3)     # one step fits
    assert len(r.times) == 2
    # the variable-step engines read dt as a ceiling: a complete run, kept
    assert float(p.simulate(_rc(), 1e-3, engine="trbdf2", dt=2e-3).times[-1]) == pytest.approx(1e-3)


@pytest.mark.parametrize("make", [
    lambda f, d: p.make_pwm_switch_fn(frequency=f, duty=d, switch_idx=0, num_switches=2),
    lambda f, d: p.make_dead_time_pwm_pair_fn(f, d, 0, 1, 2, 1e-7),
], ids=["pwm", "dead_time_pair"])
def test_pwm_frequency_and_duty_are_checked(make):
    for f in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(p.OptionsError, match="frequency") as e:
            make(f, 0.5)
        assert e.value.option == "frequency"
    with pytest.raises(p.OptionsError, match="duty = nan"):
        make(1e3, math.nan)
    for d, read, held in ((1.5, 1, "ON"), (-0.25, 0, "OFF")):
        with pytest.warns(UserWarning, match=rf"duty = {d} is outside \[0, 1\]; it is read as {read} .*held {held}"):
            make(1e3, d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for d in (0.0, 0.4, 1.0):
            make(1e3, d)


# ---- review 2026-12-29a7 (M1, M2): every numeric field of every device ------------------

_WALK_SKIP = {   # kinds add_<kind> cannot give a bad scalar: why
    "nonlinear_diode": "retired: add_nonlinear_diode raises RetiredDeviceError",
    "pwl_current_source": "no scalar field (its tables are checked by add_pwl_current_source)",
    "external_device": "no scalar field (the model library's own contract check)",
}
_WALK_EXTRA = {"pmsm_mna": dict(J=1e-3), "induction_machine_mna": dict(J=1e-3)}   # required, not a field
_WALK_BASE = {("igbt_level1", "k_tail"): 0.5}   # the table's 0 default made usable is 1: outside [0, 1)


def _walk_signature(kind):
    import re
    doc = getattr(p.CircuitBuilder, "add_" + kind).__doc__ or ""
    line = next(ln for ln in doc.split("\n") if f"add_{kind}(self" in ln)   # overload 1 where overloaded
    nodes = [n for n in re.findall(r"(\w+): str(?! =)", line) if n != "name"]
    return nodes, set(re.findall(r"(\w+): typing.SupportsFloat", line))


def _walk_build(kind, fields, bad_key=None, bad=math.nan):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vs", "n0", "gnd", 1.0)
    b.add_resistor("Rs", "n0", "gnd", 1.0)
    if kind == "transmission_line":   # a Python-level add_ with keyword-only values
        kw = {f["key"]: (bad if f["key"] == bad_key else 1.0) for f in fields}
        b.add_transmission_line("X", "n0", "gnd", "n1", "gnd", model="bergeron", **kw)
        return b, set(kw)
    nodes, sig = _walk_signature(kind)
    plain = sig & {f["key"] for f in fields if not f["derived"]}
    kw = {}
    for f in fields:
        if f["key"] not in sig or (f["derived"] and plain):
            continue   # R_on beside g_on: one of the two spellings
        d = f["default"]
        kw[f["key"]] = bad if f["key"] == bad_key else _WALK_BASE.get(
            (kind, f["key"]), d if math.isfinite(d) and d != 0.0 else 1.0)
    args = ["Vs" if n == "control" else f"n{i}" for i, n in enumerate(nodes)]
    getattr(b, "add_" + kind)("X", *args, **kw, **_WALK_EXTRA.get(kind, {}))
    return b, set(kw)


def test_every_device_kind_refuses_a_value_that_is_no_number():
    """Walks pulsim's own field table (ir::kKindFields): a new device kind, or a new field,
    is in the walk without a line here, and fails it if add_<kind> + build() accept NaN or
    inf. R = +-inf is the one accepted value: stored as G = 0, an open branch (finite)."""
    from pulsim import _pulsim as k
    rows = {r["kind"]: r["fields"] for r in k.device_field_table()}
    assert set(_WALK_SKIP) <= set(rows)
    accepted, walked = [], 0
    for kind, fields in rows.items():
        if kind in _WALK_SKIP:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b, keys = _walk_build(kind, fields)
            b.build()   # the base circuit is usable: a refusal below is the bad value's
            assert keys, f"{kind}: add_{kind} takes none of its fields"
            for key in sorted(keys):
                for bad in (math.nan, math.inf, -math.inf):
                    if (kind, key) == ("resistor", "R_ohms") and math.isinf(bad):
                        continue
                    walked += 1
                    try:
                        _walk_build(kind, fields, key, bad)[0].build()
                    except (p.NetlistError, ValueError):
                        continue
                    accepted.append((kind, key, bad))
    assert not accepted, accepted
    assert walked > 250   # 28 kinds, ~100 fields, three bad values each


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "+inf", "-inf"])
@pytest.mark.parametrize("which", ["c0", "i0", "set_ic"])
def test_an_initial_condition_that_is_no_number_is_refused(which, bad):
    """Review v3c.py / v3d.py: it passed build() and pwl / dsed finished with every row NaN
    under a warning."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 10.0)
    b.add_resistor("R1", "a", "k", 1e3)
    b.add_capacitor("C1", "k", "gnd", 1e-6, bad if which == "c0" else 0.0)
    b.add_inductor("L1", "k", "m", 1e-3, bad if which == "i0" else 0.0)
    b.add_resistor("R2", "m", "gnd", 1.0)
    if which == "set_ic":
        b.set_initial("C1", bad)
    with pytest.raises(p.NetlistError, match="initial value") as e:
        p.simulate(b, 1e-4, engine="pwl", dt=1e-6)
    assert e.value.device == ("L1" if which == "i0" else "C1")


def _xfmr(k):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 10.0, 5e3)
    b.add_resistor("Rs", "a", "p", 1.0)
    b.add_transformer("T", "p", "gnd", "s", "gnd", 1e-3, 1e-3, k)
    b.add_resistor("RL", "s", "gnd", 10.0)
    return b


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("k, text", [(math.nan, "k = nan"), (math.inf, "k = inf"), (1.5, r"outside \[-1, 1\]"),
                                     (-1.5, r"outside \[-1, 1\]")], ids=["nan", "inf", "1.5", "-1.5"])
def test_a_coupling_outside_minus_one_to_one_is_refused(engine, kw, k, text):
    """Review v3b.py: k = inf and k = 1.5 ran silently on pwl and trbdf2."""
    with pytest.raises((p.NetlistError, ValueError), match=text):
        p.simulate(_xfmr(k), 2e-4, engine=engine, **kw)


@pytest.mark.parametrize("k", [math.nan, math.inf, 1.5, -1.5])
def test_coupling_two_inductors_by_name_refuses_the_same_values(k):
    """The sign range of add_transformer: [-1, 1], a negative k the second winding reversed
    (the by-name form refused k < 0 by convention only)."""
    b = p.CircuitBuilder()
    b.add_inductor("La", "a", "gnd", 1e-3)
    b.add_inductor("Lb", "b", "gnd", 1e-3)
    with pytest.raises(ValueError, match="k must be in"):
        b.add_inductor_coupling("La", "Lb", k)


@pytest.mark.parametrize("k", [0.0, -0.5, 0.98, 1.0, -1.0])
def test_a_coupling_inside_the_band_builds_as_before(k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _xfmr(k).build()


def _pwm_rc(f, d):
    b = p.CircuitBuilder()
    b.add_pwm_voltage_source("V", "a", "gnd", 10.0, 0.0, f, d)
    b.add_resistor("R", "a", "k", 10.0)
    b.add_capacitor("C", "k", "gnd", 1e-6)
    return b


@pytest.mark.parametrize("f, d, text", [(0.0, 0.5, "frequency = 0"), (-1e4, 0.5, "frequency = -10000"),
                                        (math.nan, 0.5, "frequency = nan"), (1e4, math.nan, "duty = nan")])
def test_the_pwm_source_device_is_checked_like_the_pwm_factories(f, d, text):
    """Review v3b.py: frequency <= 0 gave a flat 0 V without a word: refused, like a value
    that is no number."""
    with pytest.raises(p.NetlistError, match=text) as e:
        _pwm_rc(f, d).build()
    assert e.value.device == "V"


@pytest.mark.parametrize("d, read, level, volts", [(1.5, 1, "high", 10.0), (-0.5, 0, "low", 0.0)])
def test_a_pwm_source_duty_outside_zero_to_one_warns_and_is_held(d, read, level, volts):
    """The factories' rule (second review): a duty outside [0, 1] is read as 0 or 1 under a
    warning naming the device, not refused: the source is held at one level."""
    with pytest.warns(UserWarning, match=rf"device 'V': duty = {d} is outside \[0, 1\]; it is read as {read} "
                                         rf".*held at its {level} level"):
        r = p.simulate(_pwm_rc(1e4, d), 5e-4, engine="pwl", dt=1e-6)
    assert np.allclose(np.asarray(r.v("a")), volts)


def test_a_pwm_source_inside_zero_to_one_builds_without_a_word():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for dd in (0.0, 0.4, 1.0):
            b2 = p.CircuitBuilder()
            b2.add_pwm_voltage_source("V", "a", "gnd", 10.0, 0.0, 1e4, dd)
            b2.add_resistor("R", "a", "gnd", 10.0)
            b2.build()


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_coupling_one_rounding_error_above_one_is_one(sign):
    """Second review: 1 + 2e-16 (0.1 * 10, a square root of a ratio) is rounding, read as +-1
    in both builders; 1 + 1e-9 is a value and is refused, naming device 'T' and 'k'."""
    k = sign * (1.0 + 4e-16)
    r1 = p.simulate(_xfmr(k), 2e-4, engine="pwl", dt=1e-6)
    r0 = p.simulate(_xfmr(sign), 2e-4, engine="pwl", dt=1e-6)
    assert np.asarray(r1.states).tobytes() == np.asarray(r0.states).tobytes()
    b = p.CircuitBuilder()
    b.add_inductor("La", "a", "gnd", 1e-3)
    b.add_inductor("Lb", "b", "gnd", 1e-3)
    b.add_inductor_coupling("La", "Lb", k)
    b.add_inductor_coupling("La", "Lb", -0.5 * sign)   # either sign, like add_transformer
    with pytest.raises(p.NetlistError, match=r"device 'T': k = .* is outside \[-1, 1\]") as e:
        p.simulate(_xfmr(sign * (1.0 + 1e-9)), 2e-4, engine="pwl", dt=1e-6)
    assert e.value.device == "T"
