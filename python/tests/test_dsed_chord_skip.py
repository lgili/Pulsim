"""`engine='dsed'`, output rule: the second solve of a stored row's step (with the decaying
parts g, F-X-8) is skipped when g fails every probe the measured solve failed, read on the
failing row alone. The skip is exact: `PULSIM_TEST_CHORD_FULL_G_PASS` runs the pass whole
and the run must be the same to the bit (times, rows, events)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
CODE = (
    "import hashlib, sys, warnings\n"
    f"sys.path[:0] = {[str(BENCH / 'tools'), str(BENCH)]!r}\n"
    "import numpy as np, v1_reader\n"
    "warnings.simplefilter('ignore')\n"
    "r = v1_reader.load(sys.argv[1]).run('dsed')\n"
    "h = hashlib.md5()\n"
    "for a in (r.times, r.states, r.event_times):\n"
    "    h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())\n"
    "print(len(r.times), h.hexdigest())\n")


@pytest.mark.parametrize("rel", [
    "circuits/switching/basic/chopper_with_rc_snubber.yaml",  # 1.5x the engine time of 3.1.0 before
    "circuits/switching/isolated/psfb_full_bridge_zvs.yaml",    # capacitor loops, refined modes
    "circuits/switching/inverter/half_bridge_inverter_lc.yaml",  # a sinusoidal reference: g differs from z
])
def test_chord_skip_is_exact(rel):
    out = []
    for full in (False, True):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        env.pop("PULSIM_TEST_CHORD_FULL_G_PASS", None)
        if full:
            env["PULSIM_TEST_CHORD_FULL_G_PASS"] = "1"
        p = subprocess.run([sys.executable, "-c", CODE, str(BENCH / rel)], env=env,
                           capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
        out.append(p.stdout.strip().splitlines()[-1])
    assert int(out[0].split()[0]) > 100
    assert out[0] == out[1]
