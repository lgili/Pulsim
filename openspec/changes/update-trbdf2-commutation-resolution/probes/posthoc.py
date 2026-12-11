"""Post-hoc emulation of candidate step tests on a trbdf2 run (no engine change).

A default run's rows are its accepted steps. Each step [t, t + h] is tested against a
fine reference run (the "truth" at the stage point t + gamma*h), and a failing step is
replaced by the greedy partition an ideal controller obeying the test would take
(largest sub-step that passes, by bisection). Energies on the predicted grid are read
from the reference sampled there, with the loss summary's rule (product of the per-step
lines of v and i) and with the sample trapezoid of p; `emulation_check` compares that
emulation with the real default run's own readings."""
import numpy as np

GAMMA = 2.0 - np.sqrt(2.0)
_g = GAMMA
CLTE = (-3 * _g * _g + 4 * _g - 2) / (12 * (2 - _g))
RTOL, ATOL = 1e-5, 1e-8     # sim::Defaults::rtol_variable / atol_variable


class Truth:
    """Reference waveforms: node voltages, device v / i / p, interpolated in time."""

    def __init__(self, r, b=None, dev=None, dev_nodes=None):
        self.t = np.asarray(r.times, float)
        x = np.asarray(r.states, float)
        self.X = x                                       # every unknown (nodes + branch currents)
        # a constant unknown's range is round-off: floor it at 1e-6 of its size
        self.rngX = np.maximum(x.max(0) - x.min(0), 1e-6 * np.abs(x).max(0) + 1e-12)
        # the causal scale: each unknown's range over the rows so far (floored as above)
        self.run_rng = np.maximum(np.maximum.accumulate(x) - np.minimum.accumulate(x),
                                  1e-6 * np.maximum.accumulate(np.abs(x)) + 1e-12)
        names = b.state_var_names() if b is not None else None
        # a causal circuit-wide scale: the largest |value| seen so far among the unknowns of
        # the same kind (node voltages / branch currents)
        volt = np.array([n.startswith("V(") for n in names]) if names else np.ones(x.shape[1], bool)
        amax = np.maximum.accumulate(np.abs(x))
        self.kind_scale = np.empty_like(x)
        for m in (volt, ~volt):
            if m.any():
                self.kind_scale[:, m] = amax[:, m].max(1, keepdims=True) + 1e-12
        self.node_idx = ([k for k, n in enumerate(names) if n.startswith("V(")] if names
                         else list(range(x.shape[1])))
        self.Y = x[:, self.node_idx]                     # node voltages (all unknowns without b)
        self.rng = self.rngX[self.node_idx]
        dt = np.diff(self.t)
        keep = np.concatenate(([True], dt > 0))          # event rows repeat t: drop for the gradient
        dY = np.gradient(self.Y[keep], self.t[keep], axis=0)
        self.dY = np.empty_like(self.Y)
        self.dY[keep] = dY
        self.dY[~keep] = dY[np.cumsum(keep)[~keep] - 1]
        if dev is None:
            return
        a, c = dev_nodes
        va = np.asarray(r.v(a)) if a != "gnd" else 0.0 * self.t
        vc = np.asarray(r.v(c)) if c != "gnd" else 0.0 * self.t
        self.v = va - vc
        self.i = np.asarray(r.i(dev), float)
        self.p = np.asarray(r[f"p({dev})"], float)
        self.i_rng = max(np.ptp(self.i), 1e-30)
        self.p_rng = max(np.ptp(self.p), 1e-30)

    def at(self, arr, tq):
        """Linear interpolation in time (vectorised over columns)."""
        tq = np.atleast_1d(np.asarray(tq, float))
        k = np.clip(np.searchsorted(self.t, tq, side="right") - 1, 0, len(self.t) - 2)
        d = self.t[k + 1] - self.t[k]
        w = np.clip(np.where(d > 0, (tq - self.t[k]) / np.where(d > 0, d, 1.0), 0.0), 0.0, 1.0)
        if arr.ndim == 1:
            return arr[k] * (1 - w) + arr[k + 1] * w
        return arr[k] * (1 - w)[:, None] + arr[k + 1] * w[:, None]


def make_test(T, design, tau):
    """A predicate ok(t0, h) for one step. A step with no truth row strictly inside passes
    (the truth is a straight line across it and cannot judge it). The ends snap to a truth
    row within 1e-5 h inside the step, so an event the two runs placed a few ps apart is
    read on the same side of its jump."""
    test = _make_test(T, design, tau)

    def ok(t0, h):
        e = 1e-5 * h
        ka = int(np.searchsorted(T.t, t0, side="left"))
        kc = int(np.searchsorted(T.t, t0 + h, side="right")) - 1
        ta = T.t[ka] if ka < len(T.t) and T.t[ka] <= t0 + e else t0
        tc = T.t[kc] if kc >= 0 and T.t[kc] >= t0 + h - e else t0 + h
        if np.searchsorted(T.t, tc, side="left") - np.searchsorted(T.t, ta, side="right") <= 0:
            return True
        return test(ta, t0 + GAMMA * h, tc)
    return ok


def _make_test(T, design, tau):
    def interp_err(arr, ta, tg, tc, rng):
        y = T.at(arr, [ta, tg, tc])
        lin = y[0] + (tg - ta) / (tc - ta) * (y[2] - y[0])
        return np.max(np.abs(y[1] - lin) / rng)

    if design == "b_nodes":
        return lambda ta, tg, tc: interp_err(T.Y, ta, tg, tc, T.rng) <= tau
    if design == "b_states":
        return lambda ta, tg, tc: interp_err(T.X, ta, tg, tc, T.rngX) <= tau
    if design == "b_states_run":
        def ok(ta, tg, tc):
            k = max(int(np.searchsorted(T.t, ta, side="right")) - 1, 0)
            return interp_err(T.X, ta, tg, tc, T.run_rng[k]) <= tau
        return ok
    if design == "b_states_kind":
        def ok(ta, tg, tc):
            k = max(int(np.searchsorted(T.t, ta, side="right")) - 1, 0)
            return interp_err(T.X, ta, tg, tc, T.kind_scale[k]) <= tau
        return ok
    if design == "b_nodes_i":
        return lambda ta, tg, tc: (interp_err(T.Y, ta, tg, tc, T.rng) <= tau
                                   and interp_err(T.i, ta, tg, tc, T.i_rng) <= tau)
    if design == "d_power":
        return lambda ta, tg, tc: interp_err(T.p, ta, tg, tc, T.p_rng) <= tau
    if design == "a_lte":
        def ok(ta, tg, tc):
            h = tc - ta
            y = T.at(T.Y, [ta, tc])
            f = T.at(T.dY, [ta, ta + GAMMA * h, tc])
            lte = 2 * CLTE * h * (f[0] / GAMMA - f[1] / (GAMMA * (1 - GAMMA)) + f[2] / (1 - GAMMA))
            sc = ATOL + RTOL * np.maximum(np.abs(y[0]), np.abs(y[1]))
            return np.sqrt(np.mean((lte / sc) ** 2)) <= 1.0
        return ok
    raise ValueError(design)


def predicted_grid(t_def, ok, h_floor=1e-13):
    """Default rows, with each failing step split greedily. Returns (grid, n_failing).
    A step under 1e-3 of the run's median step is exempt: it is an event's restart step
    (an L-stable SDIRK step with no trapezoidal stage, update-trbdf2-post-event-restart),
    whose interior is a stiff mode the truth resolves differently."""
    out = [t_def[0]]
    n_fail = 0
    d = np.diff(t_def)
    h_exempt = 1e-3 * float(np.median(d[d > 0]))
    for a, c in zip(t_def[:-1], t_def[1:]):
        if c - a <= 0:
            continue
        if c - a < h_exempt or ok(a, c - a):
            out.append(c)
            continue
        n_fail += 1
        s = a
        while s < c - 1e-18:
            if ok(s, c - s):
                h = c - s
            else:
                lo, hi = 0.0, c - s
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if ok(s, mid):
                        lo = mid
                    else:
                        hi = mid
                h = max(lo, h_floor)
            s = min(s + h, c)
            out.append(s)
    return np.asarray(out), n_fail


def grid_energies(T, grid, windows):
    """(summary-rule, trapezoid) energies of the reference sampled on `grid`, per window."""
    res = {}
    for w, (a, c) in windows.items():
        g = np.union1d(grid[(grid > a) & (grid < c)], [a, c])
        v, i, p = T.at(T.v, g), T.at(T.i, g), T.at(T.p, g)
        h = np.diff(g)
        ll = float(np.dot(h, (2 * v[:-1] * i[:-1] + v[:-1] * i[1:] + v[1:] * i[:-1] + 2 * v[1:] * i[1:]) / 6))
        res[w] = (ll, float(np.trapezoid(p, g)))
    return res
