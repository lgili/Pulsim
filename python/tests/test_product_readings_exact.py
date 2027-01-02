"""res.avg / res.integral / res.rms of a PRODUCT of readings (round 64a-8, item 4).

Between two stored rows every reading is a line, so ``p(X) = v * i`` is a parabola; the readers
joined the product's samples by a line (per step off by -h/6 * dv * di: ``p(Q1)`` of a pulsed
buck at dt 1e-7 read +2.35e-5). They hold each interval at its 3-point Gauss values now, which
is exact for a product of two lines and for its square.

Oracle: for a resistor ``p = R * i^2``, and ``res.rms("i(R)")`` integrates the square of the
line exactly (``h(a^2 + ab + b^2)/3``), on any window. Before: +6e-6 at dt 2e-6 on pwl,
+1.6e-6 on trbdf2 (measured 2026-12-29 on 47603364b); now 1e-15. The bound 1e-9 is an identity
between two readings of the same stored rows, not a pinned value.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p
from pulsim import _recorders as R

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(BENCH / "tools"))


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 24.0)
    b.add_switch("Q1", "in", "sw", 1e2, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e2, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6, 0.0)
    b.add_capacitor("C", "out", "gnd", 100e-6, 0.0)
    b.add_resistor("R", "out", "gnd", 2.0)
    return b, p.make_pwm_switch_fn(50e3, 0.4, b.switch_index_of("Q1"), b.graph.num_switches, 0.0)


@pytest.fixture(scope="module", params=[("pwl", dict(dt=2e-6)), ("trbdf2", {})], ids=["pwl", "trbdf2"])
def run(request):
    b, fn = _buck()
    eng, kw = request.param
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, 1e-3, engine=eng, switch_fn=fn, **kw)


# the whole run, a window whose bounds fall inside steps, one inside a single step
WINDOWS = [(None, None), (1.234567e-4, 7.654321e-4), (3.1e-4, 3.1e-4 + 0.37e-7)]


@pytest.mark.parametrize("win", WINDOWS, ids=["run", "cut", "inside_a_step"])
@pytest.mark.parametrize("probe", ["p(R)", "v(out)*i(R)"])
def test_power_of_a_resistor_is_r_times_its_exact_mean_square(run, win, probe):
    a, b = win
    span = 1e-3 if a is None else b - a
    exact = run.rms("i(R)", a, b) ** 2 * 2.0 * span
    assert run.integral(probe, a, b) == pytest.approx(exact, rel=1e-9)
    assert run.avg(probe, a, b) * span == pytest.approx(exact, rel=1e-9)


def test_a_bare_reading_never_takes_the_product_pass(run, monkeypatch):
    """One bare v() / i() is read as before, bit for bit (the reference readings)."""
    def refuse(*a, **k):
        raise AssertionError("a bare reading took the product pass")
    monkeypatch.setattr(R, "_product_pass", refuse)
    assert run.avg("v(out)") > 0 and run.rms("i(L)") > 0 and run.integral("i(Q1)", 1e-4, 2e-4) > 0


def _integral(probe, atoms, t, left, right, pf, mode=None):
    q = R._product_pass(np.asarray(t, float), np.asarray(left, float), np.arange(len(t)),
                        np.asarray(right, float), pf, [t[0], t[-1]], mode)
    d = R._feed_q(([probe], "none", 1, [(float(t[0]), float(t[-1]))], 0.0, 0.0, atoms), q, [])
    return float(d["windows"]["integral"][0][0])


def test_the_product_pass_streams_bit_for_bit():
    """The product pass feeds its rows a chunk at a time (wave 64a-9: a 400k-row buck held
    the whole expansion, 457 MB for 155 MB): chunks of any size give the one-pass fields
    bit for bit (the same recorder calls in the same order)."""
    rng = np.random.default_rng(7)
    t = np.cumsum(rng.uniform(0.5, 1.5, 41))
    rows = rng.normal(size=(41, 3))
    rows[:, 0] = rows[:, 1] * rows[:, 2]
    args = ("p(X)", ["p(X)", "u(X)", "i(X)"], t, rows, rows, [(0, 1, 2)])
    whole = _integral(*args)
    keep = R._CHUNK
    try:
        for n in (1, 2, 7):
            R._CHUNK = n
            assert _integral(*args) == whole
    finally:
        R._CHUNK = keep


def test_the_product_pass_is_simpson_on_two_lines():
    # u: 1 -> 3, i: 2 -> 5 over 1 s: the integral of (1 + 2s)(2 + 3s) is 2 + 7/2 + 2 = 7.5
    # (the samples' line reads (2 + 15) / 2 = 8.5)
    rows = [[2.0, 1.0, 2.0], [15.0, 3.0, 5.0]]
    assert _integral("p(X)", ["p(X)", "u(X)", "i(X)"], [0.0, 1.0], rows, rows, [(0, 1, 2)]) == pytest.approx(7.5, rel=1e-12)
    assert _integral("v(x)*i(X)", ["p(X)", "v(x)", "i(X)"], [0.0, 1.0], rows, rows, []) == pytest.approx(7.5, rel=1e-12)


def test_a_device_that_changes_mode_inside_the_step_keeps_the_line_of_its_samples():
    """ll13's Shockley freewheel diode, the step it turns off in: 0.83 V, 0.38 A -> -12.8 V,
    -1e-12 A. The two lines' product is negative (-0.71 J here); the device dissipated at
    both ends, so p keeps the samples' line: (0.3154 + 1.28e-11) / 2."""
    rows = [[0.83 * 0.38, 0.83, 0.38], [12.8e-12, -12.8, -1e-12]]
    got = _integral("p(X)", ["p(X)", "u(X)", "i(X)"], [0.0, 1.0], rows, rows, [(0, 1, 2)])
    assert got == pytest.approx(0.5 * 0.83 * 0.38, rel=1e-9)
    # a row pair flagged as two modes (trbdf2's 1 ps gate-edge interval) does the same
    rows = [[2.0, 1.0, 2.0], [15.0, 3.0, 5.0]]
    for probe, pf in (("p(X)", [(0, 1, 2)]), ("v(x)*i(X)", [])):
        got = _integral(probe, ["p(X)", "v(x)", "i(X)"], [0.0, 1.0], rows, rows, pf, np.array([True, False]))
        assert got == pytest.approx(8.5, rel=1e-12)


def test_a_newton_devices_absurd_quadrature_start_is_bounded_by_the_steps_ends():
    """The reader's bound, on the three rows ll13 stores around the turn-off (i, then p)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_shockley_diode("D", "a", "k")
    b.add_resistor("R", "k", "gnd", 10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, 1e-6, engine="pwl", dt=1e-7)
    left = np.array([[0.0, 0.0], [0.89063, 0.76], [0.37974, 0.31], [-0.0, 0.0]])
    right = np.array([[1.44158963, 1.25], [0.97735046, 0.84], [1.67666565e8, 1.08e9]])
    want = right.copy()
    want[2] = [0.37974, 0.31]   # 1.7e8 A against ends of 0.38 A and 0: bounded; the others kept
    with pytest.warns(RuntimeWarning, match=r"reading 'D': 1 step\(s\) start in a state its Newton law"):
        R._bound_newton_starts(res, ["i(D)", "p(D)"], left, np.array([0, 1, 2]), right)
    assert right == pytest.approx(want)
    # a linear device's start is the line's own: never touched
    right = np.array([[5.0e3, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # nothing bounded, nothing said
        R._bound_newton_starts(res, ["i(R)", "p(R)"], left, np.array([2]), right)
    assert right[0, 0] == 5.0e3


def test_ll13_freewheel_diode_power_reads_the_same_on_every_reader():
    """ll13 active clamp, [0, 6 us]: the in-loop Recorder read avg p(D_free) 4.51e6 W, res.avg
    0.014454 W (bounded) and device_loss_summary 0.00491 W (a product of the v and i lines
    across the turn-off: negative energy). The step the diode turns off in starts from the
    restart rule's stage combination q = c*X1 + (1 - c)*X2; the law AT q (1.42 V) is no state
    the circuit was in. Every reader takes c*p(X1) + (1 - c)*p(X2) there now, the step's own
    quadrature (the engine's lines carry c and X1). Oracles (2026-12-30): pwl dt/10
    0.0136545 W, dt/100 0.0136506 W; trbdf2 default 0.0141030 W. Measured at dt: three
    readers 0.01380 W (+1.1 %), equal to each other within 1e-6. Bands: 2 % between
    readers, 5 % to dt/10 (the brief's); a reader that missed the stage values reads -64 %
    or +3e8 %."""
    import v1_reader
    case = v1_reader.load(BENCH / "circuits/switching/isolated/ll13_active_clamp_forward.yaml")
    b, sfn, obs = case.build()
    kw = dict(engine="pwl", dt=case.dt, t_start=case.t_start)
    if sfn is not None:
        kw["switch_fn"] = sfn
    if obs is not None:
        kw["step_observer"] = obs
    x0 = None if case.uic else case._dc_start(b, sfn)
    if x0 is not None:
        kw["initial_state"] = x0
    kw["recorders"] = [p.Recorder("r", ["p(D_free)", "i(D_free)"], keep="none",
                                  windows=[(0.0, 6e-6)])]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(b, 6e-6, **kw)
        avg = r.avg("p(D_free)", 0.0, 6e-6)
        summ = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=sfn)}["D_free"]
    loop = float(r.recorded["r"].windows["p(D_free)"]["avg"][0])
    assert avg == pytest.approx(0.0136545, rel=5e-2)
    assert loop == pytest.approx(avg, rel=2e-2)
    assert summ["P_avg"] == pytest.approx(avg, rel=2e-2)
    # the charge reads the same stage values
    assert float(r.recorded["r"].windows["i(D_free)"]["avg"][0]) == pytest.approx(
        r.avg("i(D_free)", 0.0, 6e-6), rel=2e-2)
    # ... in the summary too (round 64a-10): its current integrated the line from the plain
    # start, i_avg 0.0142974 A (-11.7 %) and i_rms 0.102733 A (-16 %) against res.avg / res.rms
    # 0.0162009 / 0.122334 A (pwl dt/10 0.0160246 / 0.122337, trbdf2 rtol 1e-9 0.0160193 /
    # 0.122336). Now equal to res.avg / res.rms: same stored rows, same lines (1e-6 band).
    assert summ["i_avg"] == pytest.approx(r.avg("i(D_free)", 0.0, 6e-6), rel=1e-6)
    assert summ["i_rms"] == pytest.approx(r.rms("i(D_free)", 0.0, 6e-6), rel=1e-6)
    assert summ["i_avg"] == pytest.approx(0.0160246, rel=5e-2)
    # no step needed the bound (its warning names the device)
    assert not [x for x in w if "Newton law cannot be read" in str(x.message)]


def test_a_shockley_diode_turning_off_inside_a_plain_step_reads_the_same_in_the_summary():
    """A rectifier (20 V 1 kHz sine, 0.5 Ohm, Shockley diode, 100 uF || 50 Ohm) at dt 50 us:
    the diode turns off inside five ordinary steps (no restart). The summary multiplied its v
    and i lines there (negative energy, -0.13 W*step) and read P_avg 0.641917 W; res.avg keeps
    the line of p on such a step (_product_pass's sign rule): 0.647122 W. pwl dt/10 0.652087 W,
    trbdf2 rtol 1e-9 0.652147 W: the summary moved toward both. Now the same rule: equal to
    res.avg within 1e-6 (same stored rows). The in-loop Recorder (0.65186 W) keeps the line of
    p on EVERY step (a documented O(h^2) shortcut, record/loop_feed.hpp), so it is not
    compared here."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 20.0, 1e3)
    b.add_resistor("Rs", "a", "x", 0.5)
    b.add_shockley_diode("D", "x", "o")
    b.add_capacitor("C", "o", "gnd", 100e-6, 0.0)
    b.add_resistor("RL", "o", "gnd", 50.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 3e-3, engine="pwl", dt=5e-5)
        s = {e["name"]: e for e in p.device_loss_summary(b, r)}["D"]
    assert s["P_avg"] == pytest.approx(r.avg("p(D)", 0.0, 3e-3), rel=1e-6)
    assert s["i_avg"] == pytest.approx(r.avg("i(D)", 0.0, 3e-3), rel=1e-6)
    assert s["i_rms"] == pytest.approx(r.rms("i(D)", 0.0, 3e-3), rel=1e-6)
    # the witness: dt/10 0.652087 W; a summary without the rule reads -1.56 % from it
    assert s["P_avg"] == pytest.approx(0.652087, rel=1.2e-2)
