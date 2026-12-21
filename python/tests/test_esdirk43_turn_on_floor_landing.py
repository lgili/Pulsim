"""esdirk43: a diode turn-on inside the localization floor is retaken, not landed at the floor.

boost_pfc_open_loop's floating bridge: after a gate edge a 31.25 us trial step put D4's crossing
inside its floor (1e-4 h = 3.125 ns); landed there, the left-limit row was the all-OFF mode
relaxed for 3.125 ns, the g_off island at ac_n -7.11 V (ac_p -8.48 V at another edge), where the
exact engine crosses 15 ps after the edge and stays near 0 V. Oracle: the exact engine's
envelope of every node voltage.
"""

import sys
import warnings
from pathlib import Path

import pytest

import pulsim as p


def _run(case, **kw):
    b, sfn, _ = case.build()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, case.t_end, t_start=case.t_start, switch_fn=sfn, **kw)


def test_esdirk43_rows_stay_inside_the_exact_envelope():
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench / "tools")]
    import v1_reader
    case = v1_reader.load(bench / "circuits/switching/boost/boost_pfc_open_loop.yaml")
    es = _run(case, engine="trbdf2", integrator="esdirk43")
    ex = _run(case, engine="dsed")
    for n in ("v(ac_n)", "v(ac_p)", "v(bus_p)", "v(out)"):
        lo, hi = ex.minmax(n)
        mlo, mhi = es.minmax(n)
        # measured within 1.2e-4 V of the envelope; the floor-landed spike was 7.1 V outside
        assert mlo >= lo - 1e-3, (n, mlo, lo)
        assert mhi <= hi + 1e-3, (n, mhi, hi)
    assert es.minmax("v(ac_n)")[0] == pytest.approx(ex.minmax("v(ac_n)")[0], abs=1e-3)
