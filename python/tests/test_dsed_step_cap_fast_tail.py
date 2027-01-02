"""dsed with a step cap (``dt``): a mode decaying within one step is sampled, not drawn as one chord.

Flyback reference: after each switch-off the cut collapse leaves a 195 ps magnetizing tail.
With ``dt=1e-9`` the engine's rows after the event resolved only the modes faster than
8/dt (125 ps), so the tail went from 0.11 ns to the next step end (1.1 ns) as one straight
line and the sampled losses read the rectifier 1.645 W and the switch 25.224 W against
1.44396 W and 25.0228 W without ``dt`` (exact: 1.4439 W / 25.023 W). The fast samples now
cover every mode faster than 1/dt when no output rule places the rows.
"""

import sys
import warnings
from pathlib import Path

import pulsim as p
import pytest

_BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def _losses(**kw):
    sys.path[:0] = [str(_BENCH / "tools")]
    import v1_reader
    case = v1_reader.load(_BENCH / "circuits/switching/isolated/flyback_converter.yaml")
    b, sfn, _ = case.build()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 4e-4, switch_fn=sfn, engine="dsed", **kw)
        s = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sfn)}
    return {n: s[n]["P_avg"] + s[n].get("P_impulse_avg", 0.0) for n in ("SW", "Drect")}


@pytest.mark.parametrize("dt", [1e-9, 1e-8, 1e-7])
def test_step_cap_reads_the_losses_of_the_run_without_it(dt):
    """Bound 1e-3 relative (the target). Before: Drect +13.9 % and SW +0.8 % at 1e-9."""
    ref = _losses()
    got = _losses(dt=dt)
    for n in ref:
        assert abs(got[n] / ref[n] - 1) < 1e-3, (dt, n, got[n], ref[n])
