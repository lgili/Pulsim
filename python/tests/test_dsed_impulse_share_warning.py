"""dsed books a projected collapse whole to one device: a second device that switches
inside it gets the wrong loss share, and the run says so (wave 46, flyback row 81).

flyback_converter (1e-6 S off conductances, no snubber): the rectifier opens 19 ps into
the 9.75 ps leakage collapse at each switch turn-off. A closed form (the two windings,
the off conductances and the diode's PWL law, crossing on the exact exponentials) gives
the rectifier 1.4439 W; trbdf2 1.4443 W; dsed 1.409 W (-2.4 %)."""

import sys
import warnings
from pathlib import Path

import pulsim as p

_BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def _flyback():
    sys.path[:0] = [str(_BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(_BENCH / "circuits/switching/isolated/flyback_converter.yaml")
    b, sfn, _ = case.build()
    return b, sfn


def _impulse_messages(engine, t_end=1e-4):
    b, sfn = _flyback()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.simulate(b, t_end, switch_fn=sfn, engine=engine)
    return [str(x.message) for x in w if "instantaneous current cut" in str(x.message)]


def test_dsed_names_the_device_that_switched_inside_the_collapse():
    msgs = _impulse_messages("dsed")
    assert len(msgs) == 1
    assert "not exact on dsed" in msgs[0] and "'Drect'" in msgs[0]
    assert "engine='trbdf2'" in msgs[0]


def test_pwl_message_is_unchanged_by_the_dsed_sentence():
    b, sfn = _flyback()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.simulate(b, 1e-4, switch_fn=sfn, engine="pwl", dt=1e-7)
    assert not any("not exact on dsed" in str(x.message) for x in w)
