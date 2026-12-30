"""Usage errors that were untyped (release audit 2026-12-29, wave 64a-7 item 6).

On 94aee20b9: simulate(b, "1ms") -> TypeError "'>' not supported between instances of
'str' and 'float'"; switch_index_of("nope") -> bare IndexError; device_loss_summary(b, "x")
-> AttributeError "'str' object has no attribute 'times'"; add_switch("S", "a", "b") ->
"(R_on is the branch form's ...)" although no R_on was passed.
"""
import pytest

import pulsim as p


def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_switch("S1", "a", "k", 1e3, 1e-9)
    b.add_resistor("R", "k", "c", 1e3)
    b.add_capacitor("C", "c", "gnd", 1e-6)
    return b


@pytest.mark.parametrize("kw, option", [
    (dict(t_end="1ms"), "t_end"),
    (dict(t_end="1ms", dt=1e-6), "t_end"),
    (dict(t_end=1e-3, dt="1u"), "dt"),
])
def test_a_time_given_as_text_names_the_argument(kw, option):
    with pytest.raises(p.OptionsError, match=rf"{option} = '1(ms|u)' \(str\) is not a number") as e:
        p.simulate(_rc(), **kw)
    assert e.value.option == option


def test_an_unknown_or_non_switch_name_is_a_typed_lookup_error():
    b = _rc()
    with pytest.raises(p.NameNotFoundError) as e:
        b.switch_index_of("S11")
    assert e.value.kind == "switch" and e.value.suggestions == ["S1"]
    assert isinstance(e.value, IndexError)       # what it raised before: still caught
    with pytest.raises(p.NameNotFoundError, match="not a switching device.*S1"):
        b.switch_index_of("R")
    assert b.switch_index_of("S1") == 0


def test_a_loss_summary_of_no_result_names_the_argument():
    with pytest.raises(p.OptionsError, match=r"result must be the result of a run.*got str 'x'") as e:
        p.device_loss_summary(_rc(), "x")
    assert e.value.option == "result"


@pytest.mark.parametrize("add, name", [("add_switch", "S"), ("add_diode", "D")])
def test_a_missing_conductance_is_named_not_R_on(add, name):
    b = p.CircuitBuilder()
    with pytest.raises(ValueError, match="g_on and g_off are missing") as e:
        getattr(b, add)(name, "a", "b")
    assert "R_on" not in str(e.value)
    with pytest.raises(ValueError, match="g_off is missing"):
        getattr(b, add)(name, "a", "b", 1e3)
    with pytest.raises(ValueError, match="R_on is the branch form's argument"):
        getattr(b, add)(name, "a", "b", 1e3, 1e-9, R_on=1e-3)


def test_the_lookup_error_survives_pickle():
    import pickle
    b = p.CircuitBuilder()
    b.add_resistor("R1", "a", "gnd", 1.0)
    b.add_switch("S1", "a", "gnd", 1e3, 1e-9)
    with pytest.raises(IndexError) as e:
        b.switch_index_of("S11")
    back = pickle.loads(pickle.dumps(e.value))
    assert isinstance(back, (p.NameNotFoundError, IndexError))
    assert (back.name, back.kind, back.suggestions, back.args) == ("S11", "switch", ["S1"], e.value.args)
