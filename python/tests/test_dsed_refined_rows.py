"""`engine='dsed'`: the stored rows of a mode whose reduction was refined are rounded
once from the mode's double-double recovery map (`refine_full_into`).

`psfb_full_bridge_zvs`: while one rectifier diode alone carries the output inductor,
L_o sits in series with the leakage inductor through that ON diode and the rest of the
cut-set is held by g_off = 1e-9 S. The recovery map of such a mode has entries of
1/g_off (1e9 V/A); the plain sums cancel 2e10 V down to 36 V and left about 2e-6 V on
the two nodes of the diode, i.e. 2e-3 A at g_on = 1 kS: the diode current read from
the rows missed KCL at the rectifier node by 2.1e-3 A, and its peak was the largest of
those noisy rows (19.89554 A for 19.89652 A).
"""
from __future__ import annotations

import functools
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
PSFB = BENCH / "circuits" / "switching" / "isolated" / "psfb_full_bridge_zvs.yaml"


@functools.lru_cache(maxsize=None)
def _psfb():
    sys.path.insert(0, str(BENCH / "tools"))
    import v1_reader
    case = v1_reader.load(PSFB)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, sfn, _ = case.build()
        res = p.simulate(b, case.t_end, engine="dsed", t_start=case.t_start, switch_fn=sfn)
    return b, res


def _alone(res, names, a, o):
    """Rows where the diode at node `a` alone feeds node r, and KCL's miss there."""
    st = np.asarray(res.states)
    va, vo, vr, ilo = (st[:, names.index(nm)] for nm in (f"V({a})", f"V({o})", "V(r)", "I(Lo)"))
    on = (va - vr > 1e-3) & (vo - vr < -1e-2)
    return on, (ilo - 1e-9 * (vo - vr) - 1e3 * (va - vr))[on]


@pytest.mark.parametrize("a,o", [("s1", "s2"), ("s2", "s1")])
def test_psfb_rectifier_rows_obey_kcl(a, o):
    """I(Lo) = i(D_on) + i(D_off) on every stored row where one diode conducts alone.
    Seen 3e-11 A (trbdf2 at rtol 1e-9: 3e-11 A); 2.1e-3 A before, 3.3e-3 A in 3.1.0."""
    b, res = _psfb()
    on, r = _alone(res, list(b.state_var_names()), a, o)
    assert on.sum() > 500
    assert np.abs(r).max() < 1e-7


def test_psfb_diode_peaks_are_the_inductor_current():
    """Peak, average and RMS of D5 / D6 against trbdf2 at rtol 1e-9 (equal at 1e-12 within
    1e-7): the peaks within 1e-4 A (a real miss measured 1e-3 A; the stored rows sample
    the peak 2e-5 A low), and no diode peaks above the inductor that feeds it."""
    b, res = _psfb()
    s = {e["name"]: e for e in p.device_loss_summary(b, res)}
    assert s["D5"]["i_peak"] == pytest.approx(19.89652, abs=1e-4)
    assert s["D6"]["i_peak"] == pytest.approx(20.33177, abs=1e-4)
    assert s["D5"]["i_avg"] == pytest.approx(8.170633, rel=5e-6)
    assert s["D6"]["i_avg"] == pytest.approx(8.091131, rel=5e-6)
    assert s["D5"]["i_rms"] == pytest.approx(11.545895, rel=5e-6)
    assert s["D6"]["i_rms"] == pytest.approx(11.463464, rel=5e-6)
    ilo_max = float(res.minmax("i(Lo)")[1])
    assert max(s["D5"]["i_peak"], s["D6"]["i_peak"]) <= ilo_max + 1e-6
