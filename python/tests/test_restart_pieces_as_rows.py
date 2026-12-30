"""``pwl``: a sub-stepped restart interval's pieces are rows for the readers after the run.

A diode closing onto an uncharged capacitor (a rectifier's inrush at t = 0, a snubber
dump) makes the restart rule sub-step the interval (pieces of dt/64). The result stored
one line over the whole interval, so a product read after the run (``res.rms``,
``res.avg("p(D)")``, ``device_loss_summary``'s i_rms / P_avg) took the dump on one line:
the three-phase rectifier reference's Dbh P_avg read 11.33 W (1.119 W with the pieces
folded into one start) for ``dsed``'s 2.69 W. The pieces are now inner-event rows
(solved states) with their own quadrature starts, as the in-loop recorder reads them.
"""

from __future__ import annotations

import pathlib
import sys
import warnings

import pytest

import pulsim as p

_BENCH = pathlib.Path(__file__).resolve().parents[2] / "benchmarks"
_REF = _BENCH / "circuits/three_phase/three_phase_diode_rectifier.yaml"


def _halfwave():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 24.0, 100.0, 1.0)
    b.add_diode("D", "a", "out", 200.0, 1e-6)
    b.add_capacitor("C", "out", "gnd", 1e-3, 0.0)
    b.add_resistor("R", "out", "gnd", 100.0)
    return b


def _run(b, t_end, engine, dt=None):
    kw = {"dt": dt} if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, engine=engine, **kw,
                       recorders=[p.Recorder("r", ["p(D)", "i(D)"], keep="none", windows=[(0.0, t_end)])])
        s = {e["name"]: e for e in p.device_loss_summary(b, r)}
    return r, s["D"]


def test_an_inrush_dumps_rms_and_loss_read_the_pieces():
    """Half-wave rectifier into 1 mF at 0 V (24 V at 1 rad, 200 S diode): against dsed,
    i_rms +158 % / P_avg +565 % before (the line from the right limit), +4.7e-4 / +9.4e-4
    now. Bound 3e-3 (about 3x); res.rms equals the in-loop recorder (measured bit-equal; base
    +158 %), bound 1e-6. Round 64a-8: res.avg('p(D)') integrates the product of the two
    lines exactly per step: 5.130964 W, the loss summary's P_avg to the last digit and
    +0.094 % against dsed's 5.126169 W; the in-loop window still joins the product's samples
    by a line: 5.151084 W (+0.486 % against dsed; the two were bit-equal before)."""
    r, e = _run(_halfwave(), 0.04, "pwl", 50e-6)
    d, ed = _run(_halfwave(), 0.04, "dsed")
    assert e["i_rms"] == pytest.approx(ed["i_rms"], rel=3e-3)
    assert e["P_avg"] == pytest.approx(ed["P_avg"], rel=3e-3)
    assert r.rms("i(D)") == pytest.approx(d.rms("i(D)"), rel=3e-3)
    w = r.recorded["r"].windows
    assert r.avg("p(D)") == pytest.approx(e["P_avg"], rel=1e-6)
    assert r.avg("p(D)") == pytest.approx(d.avg("p(D)"), rel=3e-3)
    assert float(w["p(D)"]["avg"][0]) == pytest.approx(d.avg("p(D)"), rel=8e-3)   # the line: +0.486 %
    assert r.rms("i(D)") == pytest.approx(float(w["i(D)"]["rms"][0]), rel=1e-6)
    assert r.avg("i(D)") == pytest.approx(d.avg("i(D)"), rel=1e-5)   # 1.2e-6 measured


def test_the_three_phase_rectifiers_inrush_diode_loss():
    """The reference: Dbh against dsed, i_rms 47.60 / 14.96 / 23.21 (old / folded / now;
    dsed 23.198), P_avg 11.33 / 1.119 / 2.694 W (dsed 2.6915). Bound 3e-3 (3x)."""
    pytest.importorskip("yaml")
    if str(_BENCH / "tools") not in sys.path:
        sys.path.insert(0, str(_BENCH / "tools"))
    import v1_reader
    case = v1_reader.load(_REF)
    out = {}
    for eng in ("pwl", "dsed"):
        b, _, _ = case.build()
        kw = {"dt": case.dt} if eng == "pwl" else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, case.t_end, engine=eng, **kw)
            out[eng] = {e["name"]: e for e in p.device_loss_summary(b, r)}["Dbh"]
    for k in ("i_rms", "P_avg", "i_avg"):
        assert out["pwl"][k] == pytest.approx(out["dsed"][k], rel=3e-3), k
