"""LiveScope readouts (cursor / ripple mean and RMS, duty, math-channel
``mean`` / ``rms``) are time averages.

A live stream is not always a uniform grid: ``Recorder(stream=
NativeLiveStream)`` on ``engine='trbdf2'`` or the exact engine pushes the
engine's own steps, clustered at the commutations (a 50 Hz bridge
rectifier read 63.41 V instead of 63.66 V through the old sample mean on
trbdf2). The oracle here is a trapezoidal PWM whose corners all sit on a
clustered grid, so its piecewise-linear integral is exact in closed form.
"""

import importlib
import sys
import types

import numpy as np
import pytest

V, T, D, TR, NPER = 12.0, 10e-6, 0.3, 0.2e-6, 5


@pytest.fixture
def scope_mod(monkeypatch):
    """``pulsim.scope``; with a stub ``pyqtgraph`` (enough for the module
    to import: its helpers are pure numpy) where none is installed."""
    stubbed = importlib.util.find_spec("pyqtgraph") is None
    if stubbed:
        class _Any(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                cls = type(name, (), {})
                setattr(self, name, cls)
                return cls
        pg, qt = types.ModuleType("pyqtgraph"), types.ModuleType("pyqtgraph.Qt")
        for n in ("QtWidgets", "QtCore", "QtGui"):
            setattr(qt, n, _Any("pyqtgraph.Qt." + n))
        pg.Qt = qt
        monkeypatch.setitem(sys.modules, "pyqtgraph", pg)
        monkeypatch.setitem(sys.modules, "pyqtgraph.Qt", qt)
    mod = importlib.import_module("pulsim.scope")
    yield mod
    if stubbed:  # a later real import must not find the stubbed module
        sys.modules.pop("pulsim.scope", None)


def _pwm(t):
    """Trapezoidal PWM: ramp up over [0, TR], high to D*T, ramp down over
    [D*T, D*T + TR], low to T. Crosses V/2 at TR/2 and D*T + TR/2."""
    tau = np.mod(t, T)
    up = np.clip(tau / TR, 0.0, 1.0)
    down = np.clip((tau - D * T) / TR, 0.0, 1.0)
    return V * (up - down)


def _clustered_grid():
    """Every corner on the grid; 60 samples inside each ramp and 40 more
    in the 0.5 us after it (where a variable-step engine refines), three
    on each flat."""
    pts = []
    for k in range(NPER):
        t0 = k * T
        for e in (0.0, D * T):
            pts.append(t0 + e + np.linspace(0.0, TR, 61))
            pts.append(t0 + e + TR + np.linspace(0.0, 0.5e-6, 41))
        pts.append(t0 + np.linspace(TR + 0.5e-6, D * T, 4))
        pts.append(t0 + np.linspace(D * T + TR + 0.5e-6, T, 4))
    t = np.unique(np.concatenate(pts + [[NPER * T]]))
    return t, _pwm(t)


MEAN = V * D                                   # (1/T) * V * (D*T)
RMS = V * np.sqrt((D * T - TR / 3.0) / T)      # flat V^2 (D*T - TR) + 2 ramps V^2*TR/3


def test_readouts_on_a_clustered_grid_are_the_time_averages(scope_mod):
    t, y = _clustered_grid()
    # the grid discriminates: the sample statistics are far off
    assert abs(np.mean(y) - MEAN) > 0.5 * MEAN, np.mean(y)
    old_duty = np.mean(y > np.median(y))
    assert abs(old_duty - D) > 0.1, old_duty

    s = scope_mod._ripple_stats(t, y)
    assert s["mean"] == pytest.approx(MEAN, rel=1e-6)
    assert s["rms"] == pytest.approx(RMS, rel=1e-6)
    assert (s["min"], s["max"], s["pp"]) == (0.0, V, V)
    assert scope_mod._mean_rms(t, y) == pytest.approx((MEAN, RMS), rel=1e-6)
    assert scope_mod._detect_duty(t, y) == pytest.approx(D, rel=1e-6)

    ctx = {"v": y}
    for expr, want in (("mean(v)", MEAN), ("rms(v)", RMS)):
        out = scope_mod._math_eval(scope_mod._math_compile(expr), ctx, t)
        assert out.shape == y.shape
        assert out[0] == pytest.approx(want, rel=1e-6), expr


def test_uniform_grid_readings_are_unchanged(scope_mod):
    # the sample formulas the scope used before, bit for bit
    t = np.linspace(0.0, NPER * T, 5001)
    y = _pwm(t)
    s = scope_mod._ripple_stats(t, y)
    assert s["mean"] == float(np.mean(y))
    assert s["rms"] == float(np.sqrt(np.mean(y * y)))
    assert scope_mod._mean_rms(t, y) == (float(np.mean(y)),
                                         float(np.sqrt(np.mean(y * y))))
    assert scope_mod._detect_duty(t, y) == float(np.mean(y > np.median(y)))
    for expr, want in (("mean(v)", np.mean(y)),
                       ("rms(v)", np.sqrt(np.mean(np.asarray(y) ** 2)))):
        out = scope_mod._math_eval(scope_mod._math_compile(expr), {"v": y}, t)
        assert out[0] == float(want), expr
    # without times (a caller that has none) the sample reduction stays
    out = scope_mod._math_eval(scope_mod._math_compile("mean(v)"), {"v": y})
    assert out[0] == float(np.mean(y))


def test_rows_at_one_instant_read_their_sample_statistics(scope_mod):
    # cursors A = B on an event time holding 3 rows: no span to weight by
    t, y = np.full(3, 1e-3), np.array([0.0, 1.0, 2.0])
    assert scope_mod._mean_rms(t, y) == (1.0, float(np.sqrt(5.0 / 3.0)))


def test_fft_resamples_a_non_uniform_stream(scope_mod):
    # a 1 kHz sine of amplitude 2 over 10 periods, sampled on a strongly
    # non-uniform grid (t = span * u**2: 40x denser at the start). Closed
    # form: the fundamental is the 1 kHz bin (span 10 ms, bins 100 Hz) with
    # amplitude 2 (read 1.99991). Reading the samples as uniform (the old
    # FFT) gave 0.89 there. The bound: the linear interpolation's
    # h_max^2 w^2 / 8 (5e-4 relative here) plus the Hann window's O(1/n)
    f0, a0, span, n = 1e3, 2.0, 10e-3, 4001
    t = span * np.linspace(0.0, 1.0, n) ** 2
    y = a0 * np.sin(2 * np.pi * f0 * t)
    freqs, spec = scope_mod._fft_spectrum(t, y)
    k = int(np.argmax(spec[1:])) + 1
    assert freqs[k] == pytest.approx(f0, rel=1e-3)   # bins are 10 % apart
    assert spec[k] == pytest.approx(a0, rel=2e-3)
    # the uniform path is unchanged: the same sine on a uniform grid
    tu = np.linspace(0.0, span, n)
    fu, su = scope_mod._fft_spectrum(tu, a0 * np.sin(2 * np.pi * f0 * tu))
    ku = int(np.argmax(su[1:])) + 1
    assert fu[ku] == pytest.approx(f0, rel=1e-3) and su[ku] == pytest.approx(a0, rel=2e-3)
