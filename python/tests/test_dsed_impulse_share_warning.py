"""dsed splits a projected collapse between the devices that carry it (wave 47, flyback row 81).

flyback_converter (1e-6 S off conductances, no snubber): the rectifier opens 19 ps into
the 9.75 ps leakage collapse at each switch turn-off. A closed form (the two windings,
the off conductances and the diode's PWL law, crossing on the exact exponentials) gives
the rectifier 1.4439 W and the switch 24.957 W; trbdf2 1.4443 W. dsed booked the whole
collapse to the switch and read the rectifier 1.409 W (-2.4 %) before it cut the collapse
at the rectifier's reversal and split each projected collapse per device."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pulsim as p

_BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def _flyback():
    sys.path[:0] = [str(_BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(_BENCH / "circuits/switching/isolated/flyback_converter.yaml")
    b, sfn, _ = case.build()
    return case, b, sfn


def _impulse_messages(engine, t_end=1e-4, **kw):
    _, b, sfn = _flyback()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.simulate(b, t_end, switch_fn=sfn, engine=engine, **kw)
    return [str(x.message) for x in w if "instantaneous current cut" in str(x.message)]


def test_dsed_books_the_rectifier_its_share_of_each_collapse():
    """Closed form: rectifier 1.4439 W (docs/known-limitations.md). A whole-collapse booking
    reads 1.4091 W (-2.4 %, 24x the bound); dsed now reads 1.44396 W. The switch against
    trbdf2 at rtol=1e-7, atol=1e-10 (25.0193 W; the old booking read 25.058 W, +1.6e-3):
    the 24.957 W of the closed form is 2.5e-3 below both engines' total and is not pinned."""
    case, b, sfn = _flyback()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, case.t_end, t_start=case.t_start, switch_fn=sfn, engine="dsed")
        s = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sfn)}
    tot = {k: s[k]["P_avg"] + s[k].get("P_impulse_avg", 0.0) for k in ("SW", "Drect")}
    assert abs(tot["Drect"] / 1.4439 - 1) < 1e-3, tot
    assert abs(tot["SW"] / 25.0193 - 1) < 1e-3, tot
    # the split moves energy between devices, never in or out: the cause keeps dW minus the
    # other devices' shares, so the impulse total plus the negative shares (moved into the
    # sampled conduction they correct) is still the records' dW
    recs = [q for q in r.reinit_records if q.kind != "start_projection"]
    assert any(q.energies for q in recs)
    imp = p.losses.impulse_losses(b, r)
    e_imp = sum(v["E_impulse_total"] + v.get("E_cond_correction", 0.0) for v in imp.values())
    assert np.isclose(e_imp, sum(q.dW for q in recs), rtol=1e-9)


def test_dsed_forward_converter_rectifier_share():
    """forward_converter (finite g_off, no reset winding): each turn-off collapses the open
    transformer's current into the off conductances, shared by both diodes and the switch.
    0.1 ms: dsed resolved step by step (output_rtol=0, dt=2e-10) reads D_rect 0.50757 W,
    trbdf2 0.50767 W; the whole-collapse booking read 0.57282 W (+12.9 %), now 0.50753 W."""
    sys.path[:0] = [str(_BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(_BENCH / "circuits/switching/isolated/forward_converter.yaml")
    b, sfn, _ = case.build()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, switch_fn=sfn, engine="dsed")
        s = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sfn)}
    tot = {k: s[k]["P_avg"] + s[k].get("P_impulse_avg", 0.0) for k in ("SW", "D_rect", "D_fw")}
    assert abs(tot["D_rect"] / 0.50757 - 1) < 1e-3, tot
    assert abs(tot["SW"] / 17.25079 - 1) < 1e-3, tot
    assert abs(tot["D_fw"] / 0.078 - 1) < 1e-3, tot


def test_dsed_no_longer_says_the_share_is_off():
    msgs = _impulse_messages("dsed")
    assert len(msgs) == 1
    assert "not exact on dsed" not in msgs[0]


def test_pwl_message_is_unchanged_by_the_dsed_sentence():
    msgs = _impulse_messages("pwl", dt=1e-7)
    assert not any("not exact on dsed" in m for m in msgs)
