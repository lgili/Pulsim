"""The referee of the exact engine's output rule (group F, session 7).

The rule promises: the straight line between two consecutive stored samples is within
``max(output_rtol * range, atol, floor)`` of the exact flow at EVERY instant of the line,
for every stored column (``range``: the column's range over the run so far, at least 1e-3 of
its peak; ``floor``: the column's rounding floor when the engine reports one,
``diagnostics['output_grid']['output_floor_by_column']``).

How it reads the flow, so that no stored line can go unread:
* the reference is the SAME route with the rule off, run as a chain of windows
  (``resume_from`` the previous window's snapshot); each window's ``dt`` is the shortest
  stored line in it over ``K`` -- every line holds at least ``K - 1`` reference instants,
  wherever they fall (not only its midpoint, and never only where a dense run happens to have
  a sample: a dense run that shares the line reads 0 there). The sub-ps lines after an event
  set the dt too: the rule-off engine settles every mode faster than ``dt / 100``
  (``project_``'s cut), so a coarse window stores the settled value where the rule run
  resolves the ramp (cl_buck_pi's DCM switch node: 4e4 x read against a settled 5.02 V);
  ``dt = L / K`` keeps every mode a line of length ``L`` resolves (tau >~ L) 600x above the cut;
* a seam never sits on an event or inside its transient: a window that refines the dt starts
  ``LEAD`` of its instants before the seam (inside the smooth line before the event), and the
  refined window runs on ``TAIL`` x its span past its last fine line (the fast mode's decay)
  before a coarse window resumes; a seam may fall inside a stored line, which is then read
  from both windows (the "missing" check is per stored line of the whole run);
* a line with no reference instant inside, a NaN, other events, a window that cannot resume
  or a column without a floor mapping is a FAILURE of the harness (``comparable`` False, the
  reason given), never a 0 or a pass;
* every line counts (the trace carries both limits of a jump; only reference instants
  within ``EVENT_TOL`` of an event are skipped, a line wholly inside that neighbourhood is
  counted as ``n_lines_at_event``; the cell's first line after an event, its <= 2 ps sample,
  is read APART: ``post_event_first_line``, counted, its worst reported, not in ``ratio``
  (cl_buck_pi read ~60 x there at the old fixed 2 ps; the rule now places that sample, and a
  line it cut below EVENT_TOL is counted in ``n_lines_at_event``); instants
  within ``SETTLE`` of the run after one are read apart: the rule settles the parasitic
  cluster at the event, the rule-off reference lets it decay -- ``ratio_incl_settle``);
* the denominator is the promise itself with the RUN's range, no added slack (the promise's
  range is "so far, through the end of the exact step holding the line"; the stored trace does
  not show the steps, so the so-far reading through the line's end, :func:`promise`, is
  reported beside it as ``ratio_range_so_far``: it can only be stricter);
* every STORED column is read (``x[j]``), not only the benchmark's declared observables;
* beside the raw reading (``ratio``: line minus reference) it reads the CHORD of the reference
  between the line's two instants (session 12): the reference is another run (events ~1e-15 s
  off), and on a steep ramp that offset times the slope reads as chord error (cl_buck_pi 1.082
  raw; the flow's chord from the cell's own exact samples is 0.989). The ends are the reference
  extrapolated from its instants inside the line (degree <= 4), its next-term estimate the band
  (``ratio_chord`` upper, ``ratio_chord_lower``). The chord is an estimate blind to the stored
  values, the raw reading carries the two runs' distance (``end_mismatch``), so ``verdict`` is
  "pass" only when both are <= 1, "fail" when raw and the chord's lower reading are > 1, else
  "inside_band" (the tool cannot resolve it: never a pass);
* a unit not passing on the reference is decided on the cell's own flow (:func:`dense_truth`,
  ``verdict_reference`` keeps the reference's verdict); a unit whose reference cannot be
  compared is read on that flow on every line (``comparable_by: "dense"``), else
  ``not_comparable_reason``; a declared observable that is not a stored column is outside the
  written promise (``outside_promise``; verdict "outside_promise" when only it reads > 1).

    python benchmarks/tools/output_rule_referee.py run --units FILE --out OUT.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import differential_runner as dr  # noqa: E402
import next_defaults as nd  # noqa: E402
import next_defaults_rehearsal as R  # noqa: E402
import v1_reader  # noqa: E402

EVENT_TOL = 1e-12     # s: reference instants this close to an event are not read; events further apart differ
# the two runs' events may differ by up to this (a slow sine's diode root, resumed ps before it,
# lands 1e-11 s off: half_wave_rectifier_sine, voltage_doubler); the reference's flow after each
# event is translated onto the cell's instant of it, and the largest offset is reported
EVENT_MATCH = 1e-9
# a stored line this short (a source corner landed fs short of its instant, ll02 at 12 ms: 2.8e-15 s)
# is below any reference instant grid: not read, counted (``n_lines_sub_resolution``)
MIN_LINE = 1e-14
K = 6                 # each line holds >= K - 1 reference instants
WINDOW_POINTS = 40_000   # planned instants (a gate poll can add ~10x samples)
ATOL = 1e-9
# The rule's event projection removes the parasitic cluster (time constants below 1e-6 of the
# run's resolved scale) over 40 of its time constants: at most 4e-5 of the run after an event,
# where the rule-off reference still shows that decay (diode_half_wave_rl_load: 0.31 V over
# ~7 ns). Reference instants inside that window are read separately (``ratio_incl_settle``).
SETTLE = 4e-5
# Since session 9 the window is per projected event, from the engine's projection record
# (diagnostics['output_grid']['projections']): [t, t + SETTLE_TAUS * tau], tau the projected
# cluster's slowest time constant; an event with no record has no window. Past the record's cap
# (1000) the old run-span window is used and the row says so (``settle_fallback``).
SETTLE_TAUS = 40.0
LEAD = 1000      # reference instants of a refining window before its seam (smooth stretch before the event)
TAIL = 4.0       # a refined window runs on TAIL x its span past its last fine line (the fast mode's decay)
# the dense truth (dense_truth): the cell's own flow at output_rtol / DENSE, ~10 points per line
DENSE = 100.0
REFINE = 4.0     # a dt change by more than this factor moves the seam off the stored instant


class RefereeError(Exception):
    """The harness could not read the flow on every line (a failure, not a pass)."""


def _in_windows(tq, windows):
    """tq inside any [a, b] of ``windows`` (an (n, 2) array)."""
    w = np.asarray(windows, dtype=float).reshape(-1, 2)
    if not w.size:
        return np.zeros(np.shape(tq), bool)
    w = w[np.argsort(w[:, 0])]
    k = np.searchsorted(w[:, 0], tq, side="right") - 1
    return (k >= 0) & (tq <= np.maximum.accumulate(w[:, 1])[np.clip(k, 0, None)])


def _ulp(t):
    """Per stored line: a jump's pair (its two limits a few ulps apart), no line."""
    return np.diff(t) <= np.maximum(64 * np.finfo(float).eps * np.abs(t[:-1]), 1e-300)


def _breaks(r):
    """A run's sample breaks: its events and the instants of dsed's diode predicates that
    kept the mode (res.diagnostics['event_breaks']; no event, but the line after one is
    read as the first after an event as before they left res.event_times)."""
    ev = np.asarray(r.event_times if r.event_times is not None else [], dtype=float)
    b = (getattr(r, "diagnostics", None) or {}).get("event_breaks")
    return ev if b is None else np.union1d(ev, np.asarray(b, dtype=float))


def _at_event(t0, t1, ev):
    """Lines [t0, t1] within EVENT_TOL of one event but for under 1/K of their length (the
    rule's adaptive first samples: cl_buck_pi's 0.35 ps lines, one 0.05 ps past EVENT_TOL):
    they can hold no read instant at the window's dt (instants that land there are read)."""
    out = np.zeros(np.shape(t0), bool)
    if not ev.size:
        return out
    k = np.searchsorted(ev, t0)
    for o in (-1, 0):
        e = ev[np.clip(k + o, 0, ev.size - 1)]
        out |= np.maximum(np.abs(t0 - e), np.abs(t1 - e)) <= EVENT_TOL + np.abs(t1 - t0) / K
    return out


def _lagrange(X, Y, x0):
    """Per row: the polynomial through (X[i], Y[i]) (an (m, p+1) pair) at x0 (scalar or (m,))."""
    x0 = np.broadcast_to(np.asarray(x0, dtype=float), X.shape[:1])[:, None]
    out = np.zeros(X.shape[0])
    for i in range(X.shape[1]):
        w = np.ones(X.shape[0])
        for k in range(X.shape[1]):
            if k != i:
                w *= (x0[:, 0] - X[:, k]) / (X[:, i] - X[:, k])
        out += w * Y[:, i]
    return out


def _verdict(raw, chord, chord_lower):
    """"pass" only when both readings are <= 1 (raw: line vs the other run, sees the stored
    values; chord: the flow's own chord, blind to them); "fail" when both are > 1 (raw, and
    the chord's lower reading); otherwise the tool cannot resolve it: "inside_band"."""
    c = raw if chord is None else chord
    if raw <= 1.0 and c <= 1.0:
        return "pass"
    return "fail" if raw > 1.0 and chord_lower > 1.0 else "inside_band"


def lines_ratio(t, y, tg, yg, tol, *, events=(), settle=0.0, windows=None):
    """Worst ``|line(tg) - yg| / tol`` over the stored lines of (t, y), read at every
    reference instant ``tg`` strictly inside a line. Raises RefereeError when a line of
    non-zero length holds no reference instant, or on a NaN."""
    acc = _Lines(np.asarray(t, dtype=float))
    acc.add(t, y, tg, yg, tol, events=events, settle=settle, windows=windows)
    return acc.result()


class _Lines:
    """:func:`lines_ratio` added up over pieces of the trace ``T`` (the whole run's stored
    instants), each piece the stored lines a reference window overlaps, with that window's
    instants: a line cut by a seam is read from both windows, and a line is "missing" only when
    no piece read it (F-R-1: the referee no longer keeps every window's reference). ``first``
    (per stored line): the cell's first line after an event, read apart (``first_result``)."""

    def __init__(self, T, first=None):
        self.T, self.first = T, first
        n = max(T.size - 1, 0)
        self.hit, self.at_ev, self.in_settle = (np.zeros(n, bool) for _ in range(3))
        self.e = self.at = self.fe = self.fat = None
        self.nan, self.n_read, self.n_first_read = False, 0, 0
        # the chord reading (upper cu at cat, lower elo), the ends' mismatch mm (all / tol, the
        # post-event first lines excluded) and the lines with no chord reading (read raw)
        self.elo, self.mm, self.n_raw, self.cu, self.cat = 0.0, 0.0, 0, None, None
        self.lmax = np.zeros(n)   # per stored line: the larger of its raw and chord-upper readings

    def result(self):
        if self.nan:
            raise RefereeError("NaN in the trace or the reference, or no tolerance")
        free = _ulp(self.T) | self.at_ev | self.in_settle | (np.diff(self.T) <= MIN_LINE)
        if self.first is not None:
            free |= self.first
        missing = np.flatnonzero(~self.hit & ~free)
        if missing.size:
            a = int(missing[0])
            raise RefereeError(f"{missing.size} line(s) without a reference instant, first "
                               f"[{self.T[a]:.17g}, {self.T[a + 1]:.17g}]")
        if not self.n_read:   # nothing read is not a pass
            raise RefereeError("no reference instant read on any line")
        return self.e, self.at

    def counts(self):
        """The lines not in the verdict, by reason (each counted, none silent)."""
        n_first = int(self.first.sum()) if self.first is not None else 0
        sub = (np.diff(self.T) <= MIN_LINE) & ~_ulp(self.T)
        return dict(n_lines_at_event=int((self.at_ev & ~self.hit & ~_ulp(self.T) & ~sub).sum()),
                    n_lines_sub_resolution=int((sub & ~self.hit).sum()),
                    n_lines_in_settle_unread=int((self.in_settle & ~self.hit).sum()),
                    n_post_event_first_lines=n_first, n_post_event_first_read=self.n_first_read,
                    post_event_first_ratio=self.fe, post_event_first_at=self.fat)

    def add(self, t, y, tg, yg, tol, *, lo=0, events=(), settle=0.0, windows=None):
        t, y, tg, yg = (np.asarray(a, dtype=float) for a in (t, y, tg, yg))
        tol = np.broadcast_to(np.asarray(tol, dtype=float), t.shape)   # per stored sample (a line reads its end's)
        if np.isnan(y).any() or np.isnan(yg).any() or not np.isfinite(tol).all() or (tol <= 0).any():
            self.nan = True
            return
        if t.size < 2:
            return
        self._add(t, y, tg, yg, tol, events, settle, windows, lo)

    def _add(self, t, y, tg, yg, tol, events, settle, windows, lo):
        ev = np.asarray(events, dtype=float)
        n = t.size - 1
        j = np.searchsorted(t, tg, side="right") - 1
        inside = (j >= 0) & (j < n)
        j = np.where(inside, j, 0)
        inside &= tg > t[j]
        inside &= tg < t[np.minimum(j + 1, n)]
        if ev.size:
            k = np.searchsorted(ev, tg)
            near = np.zeros(tg.shape, bool)
            for o in (-1, 0):
                kk = np.clip(k + o, 0, ev.size - 1)
                near |= np.abs(tg - ev[kk]) <= EVENT_TOL
            # the rule's event projection settles the parasitic cluster at once; the rule-off
            # reference lets it decay: instants inside that window are not the same flow
            if windows is not None:
                near |= _in_windows(tg, windows)
            elif settle > 0:
                d = tg - ev[np.clip(k - 1, 0, ev.size - 1)]
                near |= (d >= 0) & (d <= settle)
            inside &= ~near
        g = lo + j[inside]
        self.hit[g] = True
        # a line wholly inside an event's skipped neighbourhood holds no instant to read
        self.at_ev[lo:lo + n] |= _at_event(t[:-1], t[1:], ev)
        if windows is not None:   # a line that starts inside a settle window may hold no instant outside it
            self.in_settle[lo:lo + n] |= _in_windows(t[:-1], windows)
        elif settle > 0 and ev.size:
            ka = np.clip(np.searchsorted(ev, t[:-1], side="right") - 1, 0, ev.size - 1)
            self.in_settle[lo:lo + n] |= (t[:-1] >= ev[ka]) & (t[:-1] <= ev[ka] + settle)
        jj = j[inside]
        tq, yq = tg[inside], yg[inside]
        tau, L = tq - t[jj], t[jj + 1] - t[jj]
        lin = y[jj] + (y[jj + 1] - y[jj]) * tau / L
        raw = np.abs(lin - yq) / tol[jj + 1]
        # the chord reading (session 12): the reference is ANOTHER run of the flow (its events
        # ~1e-15 s off, its state at them rounding apart), so line - reference = chord error +
        # the line through the two runs' mismatch at the ends; on cl_buck_pi's 0.09 V/ps ramp a
        # 1e-16 s offset alone is 0.09 x the promise (raw 1.082 where the flow's own chord, from
        # the stored samples, is 0.989). The chord of the REFERENCE between the cell's two
        # instants takes the mismatch out: e(tau) = |ref(tau) - [ra + (rb - ra) tau / L]|, with
        # ra, rb the reference at the line's ends by degree-p Lagrange extrapolation from its
        # p + 1 instants inside the line nearest each end (one flow: no event inside a line);
        # band = |P_p - P_(p-1)| at the worse end (the extrapolation's next-term estimate; the
        # chord's error from its ends is at most the larger): e + band upper, e - band lower.
        # It is an ESTIMATE, not a bound: it ignores the cell's stored values (an engine whose
        # samples are off the flow reads 0) and a mode the reference under-resolves at a line's
        # end can extrapolate wrong with a small band (review: a 4 x line read 0.75). So it never
        # passes a line alone: the verdict needs raw AND chord <= 1 (see _verdict). A line with
        # < 2 instants inside, or a seam inside it (nearest instant > 2 spacings from an end), is
        # read raw only.
        e, elo, mm = raw.copy(), raw.copy(), np.zeros_like(raw)
        if jj.size:
            u, f0, cnt = np.unique(jj, return_index=True, return_counts=True)
            f1 = f0 + cnt - 1
            RA, RB, BD = (np.zeros(u.size) for _ in range(3))
            OK = np.zeros(u.size, bool)
            for p in range(1, 5):
                m = (np.minimum(cnt - 1, 4) == p)
                if not m.any():
                    continue
                a0, a1, Lm = f0[m], f1[m], L[f0[m]]
                ia = a0[:, None] + np.arange(p + 1)          # nodes nearest the start, nearest first
                ib = a1[:, None] - np.arange(p + 1)          # nodes nearest the end
                xa, xb = tau[ia], tau[ib]
                sp_a, sp_b = xa[:, 1] - xa[:, 0], xb[:, 0] - xb[:, 1]
                ok = (xa[:, 0] <= 2 * sp_a) & (Lm - xb[:, 0] <= 2 * sp_b)
                ra, rb = _lagrange(xa, yq[ia], 0.0), _lagrange(xb, yq[ib], Lm)
                band = np.maximum(np.abs(ra - _lagrange(xa[:, :p], yq[ia[:, :p]], 0.0)),
                                  np.abs(rb - _lagrange(xb[:, :p], yq[ib[:, :p]], Lm)))
                RA[m], RB[m], BD[m], OK[m] = ra, rb, band, ok
            self.n_raw += int((~OK).sum())
            pos = np.searchsorted(u, jj)
            c = OK[pos]
            ch = np.abs(yq - (RA[pos] + (RB[pos] - RA[pos]) * tau / L))
            tl = tol[jj + 1]
            e = np.where(c, (ch + BD[pos]) / tl, raw)
            elo = np.where(c, np.maximum(ch - BD[pos], 0.0) / tl, raw)
            mm = np.where(c, np.maximum(np.abs(y[jj] - RA[pos]), np.abs(y[jj + 1] - RB[pos])) / tl, 0.0)
        if self.first is not None:
            f = self.first[g]
            if f.any():   # read apart, raw (the line through the jump's stored limit)
                self.n_first_read += int(f.sum())
                q = int(np.argmax(raw[f]))
                if self.fe is None or raw[f][q] > self.fe:
                    self.fe, self.fat = float(raw[f][q]), float(tq[f][q])
                raw, e, tq, elo, mm, g = raw[~f], e[~f], tq[~f], elo[~f], mm[~f], g[~f]
        np.maximum.at(self.lmax, g, np.maximum(raw, e))
        self.n_read += int(raw.size)
        if raw.size:
            # the verdict's reading stays the raw one (it sees the stored values); the chord
            # reading beside it (upper e, lower elo, at cat) and the ends' mismatch mm
            self.elo, self.mm = max(self.elo, float(elo.max())), max(self.mm, float(mm.max()))
            q = int(np.argmax(e))
            if self.cu is None or e[q] > self.cu:
                self.cu, self.cat = float(e[q]), float(tq[q])
            q = int(np.argmax(raw))
            if self.e is None or raw[q] > self.e:
                self.e, self.at = float(raw[q]), float(tq[q])


def promise(y, rt, floor):
    """The promise at each stored sample, exactly as the option states it:
    ``max(rt * range, ATOL, floor)``, ``range`` the column's range over the run SO FAR (through
    that sample; the engine's own goes on to the end of the step holding the line, so this
    reading is never looser than the engine's), at least 1e-3 of its peak so far. A
    diagnostic beside the verdict, which uses the run's range."""
    y = np.asarray(y, dtype=float)
    hi, lo = np.maximum.accumulate(y), np.minimum.accumulate(y)
    rng = np.maximum(hi - lo, 1e-3 * np.maximum(np.abs(hi), np.abs(lo)))
    return np.maximum(rt * rng, max(ATOL, floor))


def _windows(t, span_end, ev=()):
    """Window ends and each window's dt: dt = shortest line / K (jump pairs and lines wholly
    inside an event's neighbourhood hold no read instant and set none), at most WINDOW_POINTS
    reference instants per window before the seams move. A seam where the dt refines by more
    than REFINE (or at a jump) moves LEAD fine instants earlier, into the smooth line before;
    one where it coarsens moves TAIL x the refined window's span later (each move at most 0.45
    of the line it enters): the fast transient is run straight through, never resumed from."""
    t = np.asarray(t, dtype=float)
    ev = np.asarray(ev, dtype=float)
    lines = np.diff(t)
    skip = _ulp(t) | _at_event(t[:-1], t[1:], ev) | (lines <= MIN_LINE)
    w0, dmin, out = t[0], np.inf, []
    for a in range(t.size - 1):
        if skip[a]:
            continue
        L = lines[a]
        nd_ = min(dmin, L / K)
        if (t[a + 1] - w0) / nd_ > WINDOW_POINTS and np.isfinite(dmin) and t[a] > w0:
            out.append([float(t[a]), dmin, a])
            w0, nd_ = t[a], L / K
        dmin = nd_
    out.append([float(span_end), dmin if np.isfinite(dmin) else (span_end - w0) / K, t.size - 1])
    starts = [float(t[0])] + [o[0] for o in out[:-1]]
    ulp = _ulp(t)
    for i in range(len(out) - 1):
        b, d_l, a = out[i]
        d_r = out[i + 1][1]
        at_jump = (a > 0 and ulp[a - 1]) or (a < ulp.size and ulp[a])
        if d_r * REFINE < d_l or at_jump:
            # the line ending at the seam, past the jump's pair and a sub-ps first line after
            # the event (else the seam sits inside the transient: buck_dcm read 9.6e4 x)
            p = a - 1
            while p > 0 and skip[p]:
                p -= 1
            out[i][0] = b - min(0.45 * lines[p], LEAD * min(d_l, d_r))
        elif d_l * REFINE < d_r:
            q = a                          # the line starting at the seam
            while q < ulp.size - 1 and skip[q]:
                q += 1
            out[i][0] = b + min(0.45 * lines[q], max(LEAD * d_l, TAIL * (b - starts[i])))
    return [(o[0], o[1]) for o in out]


def _column_floor(res, col, fl):
    """A column's rounding floor from the per-stored-column floors (|.|-summed through the
    observable's map; an observable the map cannot express raises)."""
    if fl is None or not np.any(fl):
        return 0.0
    from pulsim import SimulationResult
    proxy = SimulationResult()
    proxy._adapter_fill(np.zeros(1), np.abs(np.asarray(fl, dtype=float))[None, :], None, [])
    proxy._builder = res._builder
    kind, _, rest = col.partition("(")
    name = rest.rstrip(")")
    if kind.upper() == "V":
        nodes = [x.strip() for x in name.split(",")]
        return float(sum(abs(v1_reader.observable(proxy, f"V({n})")[0]) for n in nodes))
    raise RefereeError(f"no floor mapping for {col} (floored columns reported)")


def _run_rule(case, config, scale=1.0):
    """run_cell with the profile's output_rtol divided by ``scale``."""
    if scale == 1.0:
        return R.run_cell(case, config)
    pk0 = nd.profile_kwargs

    def pk(engine, only=None):
        d = pk0(engine, only)
        if "output_rtol" in d:
            d["output_rtol"] = d["output_rtol"] / scale
        return d
    nd.profile_kwargs = pk
    try:
        return R.run_cell(case, config)
    finally:
        nd.profile_kwargs = pk0


def dense_truth(case, res, config, rt, flagged=None):
    """The promise read on the cell's OWN flow, independent of the rule-off reference: the same
    run at ``output_rtol / DENSE`` (session 13). Its exact steps and events are the rule-free
    ones of the cell (the rule only reads samples inside them), so its samples are points of the
    same flow, ~DENSE**0.5 inside each cell line (chord ~ L**2). Per line and stored column:
    ``lower`` = max |line - dense| / tol over the points inside (a lower bound of the sup);
    the upper estimate is the sup over the line of a polynomial (degree <= 6) through the error
    at those points and the line's two ends (0 there: the ends are flow points), plus its largest
    fit residual. ``flagged`` ({j: lines}): only those lines; None: every line (a unit whose
    reference cannot be compared). Lines out of the promise are skipped as in the reference
    reading (a jump's pair, <= MIN_LINE, the first <= 2 ps line after an event). A line with
    < 3 points inside is unresolved. None and the reason when the dense run's events differ."""
    kind, rd, _, msg, _ = _run_rule(case, config, DENSE)
    if kind != "ran":
        return None, f"dense run: {kind}: {msg}"[:200]
    ev, evd = (_breaks(r) for r in (res, rd))
    if ev.size != evd.size or (ev.size and float(np.abs(ev - evd).max()) > EVENT_MATCH):
        return None, f"dense run events differ: {ev.size} vs {evd.size}"
    rl, rld = dr.with_right_limits(res), dr.with_right_limits(rd)
    t, X = np.asarray(rl.times, dtype=float), np.asarray(rl.states, dtype=float)
    td, Xd = np.asarray(rld.times, dtype=float), np.asarray(rld.states, dtype=float)
    del rd, rld
    if Xd.shape[1] != X.shape[1]:
        return None, f"dense run stores {Xd.shape[1]} columns, the cell {X.shape[1]}"
    if not (np.isfinite(X).all() and np.isfinite(Xd).all()):
        return None, "NaN or inf in the cell's or the dense run's states"
    fl = res.diagnostics["output_grid"].get("output_floor_by_column")
    tols = np.array([max(rt * max(float(np.ptp(X[:, j])), 1e-3 * float(np.abs(X[:, j]).max())), ATOL,
                         float(fl[j]) if fl is not None else 0.0) for j in range(X.shape[1])])
    # one flow, not just one event list: where the rule cuts the steps themselves (a state
    # kick: out_steps) the dense run is another trajectory. The instants both runs store
    # (events, corners, the rule-free step ends) must hold the same state to rounding
    both, ia, ib = np.intersect1d(t, td, return_indices=True)
    gap = float((np.abs(X[ia] - Xd[ib]) / tols).max()) if both.size else np.inf
    if both.size < max(ev.size, 2) or gap > 1e-3:
        return None, f"dense run is not the cell's flow: {both.size} shared instants, max |dx| / tol {gap:.3g}"
    L = np.diff(t)
    ulp = _ulp(t)
    first = np.r_[False, ulp[:-1]] | _at_event(t[:-1], t[:-1], ev)
    free = ulp | (L <= MIN_LINE) | (first & (L <= 2 * EVENT_TOL))
    k = np.searchsorted(t, td, side="right") - 1          # the cell line holding each dense point
    ins = (k >= 0) & (k < L.size)
    k = np.where(ins, k, 0)
    ins &= (td > t[k]) & (td < t[np.minimum(k + 1, t.size - 1)]) & ~free[k]
    kk, tq = k[ins], td[ins]
    cnt = np.bincount(kk, minlength=L.size)
    lo = up = 0.0
    at, n_unres, n_lines = None, 0, 0
    for j in range(X.shape[1]):
        tol = tols[j]
        sel = np.zeros(L.size, bool)
        if flagged is None:
            sel[:] = ~free
        elif j in flagged:
            sel[flagged[j]] = True
            sel &= ~free
        if not sel.any():
            continue
        xdj = Xd[ins, j]
        e = np.abs(xdj - (X[kk, j] + (X[kk + 1, j] - X[kk, j]) * (tq - t[kk]) / L[kk])) / tol
        lmax = np.zeros(L.size)
        np.maximum.at(lmax, kk, e)
        n_lines += int(sel.sum())
        un = sel & (cnt < 3)
        n_unres += int(un.sum())
        ok = sel & ~un
        q = int(np.argmax(np.where(ok, lmax, -1.0)))
        if ok.any() and lmax[q] > lo:
            lo, at = float(lmax[q]), (f"x[{j}]", float(t[q]))
        # the upper estimate (an estimate, not a bound) on every line whose points read > 0.9:
        # a mode peaking between two points of a line can sit ~10 % above them
        for a in np.flatnonzero(ok & (lmax > 0.9)):
            m = slice(int(np.searchsorted(kk, a)), int(np.searchsorted(kk, a, side="right")))  # kk is sorted
            s = np.r_[0.0, (tq[m] - t[a]) / L[a], 1.0]
            y = np.r_[0.0, (xdj[m] - (X[a, j] + (X[a + 1, j] - X[a, j]) * s[1:-1])) / tol, 0.0]
            P = np.polynomial.Polynomial.fit(s, y, min(6, s.size - 2))
            up = max(up, float(np.abs(P(np.linspace(0, 1, 401))).max() + np.abs(P(s) - y).max()))
        up = max(up, float(np.where(ok, lmax, 0.0).max()))
    if not n_lines:
        return None, "dense run: no line read"
    return dict(ratio_dense_lower=lo, ratio_dense_upper=up, ratio_dense_at=at, n_lines_dense=n_lines,
                n_lines_dense_unresolved=n_unres, dense_rtol_factor=DENSE, n_dense=int(td.size)), None


def _dense_verdict(d):
    return ("fail" if d["ratio_dense_lower"] > 1.0 else
            "pass" if d["ratio_dense_upper"] <= 1.0 and not d["n_lines_dense_unresolved"] else "inside_band")


def check(unit: str, config: str = R.RULE_CELL) -> dict:
    warnings.simplefilter("ignore")
    case = v1_reader.load(R.ROOT / unit)
    cols = dr.observables_of(case)
    kind, res, _, msg, info = R.run_cell(case, config)
    rt = R._rule_rtol(res) if kind == "ran" else None
    if not rt:
        why = f"no rule cell ({kind}: {msg})"
        return dict(unit=unit, comparable=False, why=why, not_comparable_reason=why)
    try:
        out = referee(case, res, info, cols, rt, config)
    except (RefereeError, RuntimeError) as ex:   # the reference failed: the dense reading may still compare
        out = dict(comparable=False, why=f"{type(ex).__name__}: {ex}"[:300])
    if not out["comparable"]:
        # the reference cannot be compared (its events differ, its run refused): read every
        # line of every stored column on the cell's own dense flow instead
        d, why = dense_truth(case, res, config, rt)
        if d is None:
            return dict(unit=unit, **out, not_comparable_reason=f"{out['why']}; {why}")
        # read on the stored columns only: an observable outside them is unread here (never a
        # pass then), and the first <= 2 ps line after an event is outside the promise
        xs = np.asarray(dr.with_right_limits(res).states, dtype=float)
        _, ys, _ = dr.traces(res, cols)
        unread = [c for c in cols if np.shape(ys[c]) != (xs.shape[0],)
                  or not (xs == np.asarray(ys[c], dtype=float)[:, None]).all(axis=0).any()]
        v = _dense_verdict(d)
        return dict(unit=unit, comparable=True, comparable_by="dense", reference_why=out["why"],
                    ratio=None, verdict="outside_promise" if unread and v == "pass" else v,
                    outside_promise={}, outside_promise_unread=unread, **d)
    flagged = out.pop("_flagged")
    out.pop("_x_tols")
    # a line the reference reads above the promise is decided on the cell's own flow
    if flagged and out["verdict"] != "pass":
        d, why = dense_truth(case, res, config, rt, flagged)
        out["verdict_reference"] = out["verdict"]
        if d is None:
            out["dense_why"] = why
        else:
            out.update(d)
            out["verdict"] = _dense_verdict(d)
    if out["verdict"] == "pass" and any(r > 1.0 for r in out["outside_promise"].values()):
        out["verdict"] = "outside_promise"   # in-promise columns pass; a column outside it does not
    return dict(unit=unit, **out)


def referee(case, res, info, cols, rt, config: str = R.RULE_CELL) -> dict:
    """The promise on one rule run ``res`` of ``case`` (``info``: run_cell's, for the
    route): ``comparable`` with ``ratio`` (worst over ``cols``), or not with ``why``."""
    spec = R.CONFIGS[config]
    og = res.diagnostics["output_grid"]
    if og.get("n_output_capped") or og.get("n_output_unbounded") or og.get("output_budget_t") is not None:
        return dict(comparable=False, why=f"rule suspended (cap/unbounded/budget): "
                    f"{ {k: og.get(k) for k in ('n_output_capped', 'n_output_unbounded', 'output_budget_t')} }")
    t, ys, _ = dr.traces(res, cols)
    ev = _breaks(res)
    eng = info.get("route") or info.get("engine_used") or "dsed"
    eng = "dsed" if eng == "exact" else eng
    t0 = time.perf_counter()
    import pulsim
    fl = og.get("output_floor_by_column")
    settle = SETTLE * float(t[-1] - t[0])
    # the settle windows: one per projected event, from the engine's record
    pr = og.get("projections") or []
    win = [(q["t"], q["t"] + SETTLE_TAUS * q["tau"]) for q in pr]
    fallback = int(og.get("n_projections") or 0) > len(pr)
    if fallback:   # past the record's cap: the run-span window for the later events
        t_last = max((q["t"] for q in pr), default=-np.inf)
        win += [(e, e + settle) for e in ev if e > t_last]
    win = np.asarray(win, dtype=float).reshape(-1, 2)

    # a source corner is no event, but both runs store a jump there (its two limits a few ulps
    # apart, the rule run's corner landed ulps from the reference's): reference instants within
    # EVENT_TOL of a jump of either trace are not read (pwm_voltage_rc's PWM source column read
    # 1e5 x at 40 us: the reference's left limit against the rule's right one)
    # 1 mantissa: a few-ulp pair is a jump; a fine reference grid (dt <= 2 ps) or the rule's
    # 2 ps sample past an event is not (it hid every instant of rlc_step's first 28 ps)
    def _jumps(s):
        return s[:-1][np.diff(s) <= np.maximum(64 * np.finfo(float).eps * np.abs(s[:-1]), 1e-300)]

    # the promise per column (the rule run's own trace and floors); a floor that cannot be
    # mapped fails in the column's turn, as the whole-run reading did
    # The written promise (docs/solvers.md) is per STORED column. A declared observable that is
    # not one of them (a switch current g (V_a - V_b), a node difference) is outside it: read and
    # reported (``outside_promise``), never in ``ratio`` / ``verdict`` and never silent; one that
    # IS a stored column x[j] is held to that column's floor (fl[j], the engine's own)
    xs = np.asarray(dr.with_right_limits(res).states, dtype=float)
    stored = {}
    for c in cols:
        v = np.asarray(ys[c], dtype=float)
        hit = np.flatnonzero((xs == v[:, None]).all(axis=0)) if v.shape == (xs.shape[0],) else []
        stored[c] = int(hit[0]) if len(hit) else None
    tols, floors, order = {}, {}, []
    for c in cols:
        try:
            floors[c] = (float(fl[stored[c]]) if fl is not None else 0.0) if stored[c] is not None \
                else _column_floor(res, c, fl)
        except Exception:  # noqa: BLE001 - outside the promise: read without a floor
            floors[c] = 0.0
        # the range of the rule run's own (projected) trace: the unprojected reference's
        # parasitic excursions would widen the tolerance (session 9 reviewer)
        allv = np.asarray(ys[c], dtype=float)
        rng = max(float(np.ptp(allv)), 1e-3 * float(np.abs(allv).max()))
        tols[c] = max(rt * rng, ATOL, floors[c])
        order += [(c, "r"), (c, "whole"), (c, "so_far")]
    # the cell's first line after an event (its <= 2 ps sample past the jump): read apart
    L_t = np.diff(t)
    ulp_t = _ulp(t)
    starts_jump = np.r_[False, ulp_t[:-1]] | _at_event(t[:-1], t[:-1], ev)
    first = starts_jump & ~ulp_t & (L_t > EVENT_TOL) & (L_t <= 2 * EVENT_TOL)
    acc = {k: _Lines(t, first) for k in order if isinstance(k, tuple)}
    sofar_tol = {c: promise(ys[c], rt, floors[c]) for c in tols}
    x_tols = None          # set at the first window, which gives the reference's column count
    jumps_t = _jumps(t)

    def read(w):
        """One window's verdict parts; ``w``: (t0, t1, tg, {col: yg}, xg) of the window."""
        # the stored lines the window overlaps (a seam inside a line: that line from both)
        lo = 0 if w[0] is None else max(int(np.searchsorted(t, w[0], side="right")) - 1, 0)
        hi = min(int(np.searchsorted(t, w[1], side="left")) + 1, t.size)
        ts, tg_w = t[lo:hi], w[2]
        evx = np.unique(np.r_[ev, jumps_t, jumps_tg])
        for c in tols:
            yc, yg = np.asarray(ys[c], dtype=float)[lo:hi], w[3][c]
            acc[(c, "r")].add(ts, yc, tg_w, yg, tols[c], lo=lo, events=evx, windows=win)
            acc[(c, "whole")].add(ts, yc, tg_w, yg, tols[c], lo=lo, events=evx)
            acc[(c, "so_far")].add(ts, yc, tg_w, yg, sofar_tol[c][lo:hi], lo=lo, events=evx, windows=win)
        for j, tol_j in enumerate(x_tols or ()):
            acc[f"x[{j}]"].add(ts, xs[lo:hi, j], tg_w, w[4][:, j], tol_j, lo=lo, events=evx, windows=win)

    # the reference: the same route, rule off, chained windows (one build: a closed loop's
    # controller lives in its Python objects and continues across windows). Streamed (F-R-1):
    # a window is read once the next one is known (a jump of the reference at the seam belongs
    # to both), then released; only the event times and jump instants are kept.
    eg_all, jumps_tg, pending, last = [], np.zeros(0), None, None
    snap, n_windows, n_ref, n_seams, t_prev = None, 0, 0, 0, None
    shift, dte_max, base_ev, n_align_dropped = 0.0, 0.0, -np.inf, 0   # the event alignment (below)
    with warnings.catch_warnings(), nd.builder_form(spec["form"]), nd.plan_defaults(spec.get("plan", False)):
        warnings.simplefilter("ignore")
        # built under the cell's builder form (as run_cell builds the rule run): built outside
        # it, the reference was another circuit form with another column set, and no stored
        # column was read (cl_buck_pi: 13 columns against 11)
        b, sw, obs = case.build()
        args = dict(engine=eng, t_start=case.t_start)
        if sw is not None:
            args["switch_fn"] = sw
        if obs is not None:
            args["step_observer"] = obs
        if not case.uic:
            b0, sw0, _ = case.build()
            x0 = case._dc_start(b0, sw0)
            if x0 is not None:
                args["initial_state"] = x0
        kw = ({k: v for k, v in nd.profile_kwargs(eng).items() if k != "output_rtol"}
              if spec.get("profile") else dict(spec.get("kw") or {}))
        kw.pop("output_rtol", None)
        for t_w, dt in _windows(t, float(t[-1]), ev):
            a = dict(args, **kw, dt=float(dt))
            if snap is not None:
                a.pop("initial_state", None)
                a.pop("t_start", None)
                a["resume_from"] = snap
            g = pulsim.simulate(b, t_w, **a)
            snap = g.final_snapshot
            if not getattr(snap, "valid", False):
                raise RefereeError(f"window ending {t_w:.6g} keeps no snapshot")
            tg = np.asarray(g.times, dtype=float)
            xg = np.asarray(g.states, dtype=float)
            yg = {c: np.asarray(v1_reader.observable(g, c), dtype=float) for c in cols}
            e_w = _breaks(g)
            eg_all.append(e_w)
            del g
            n_windows += 1
            # a seam of the window chain (the resumed window's first sample repeats the last
            # one, every value bit-equal) is no jump: read as one, it hid every instant of a
            # 2 ps line between two seams (ll03_rl_step's source corner at 100 ns, session 10)
            if last is None:
                seam = np.zeros(tg.size, bool)
                seam[1:] = ((np.diff(tg) == 0) & (xg[1:] == xg[:-1]).all(axis=1)
                            & np.all([yg[c][1:] == yg[c][:-1] for c in cols], axis=0))
            else:
                pt = np.r_[last[0], tg]
                px = np.vstack([last[1], xg])
                py = {c: np.r_[last[2][c], yg[c]] for c in cols}
                seam = ((np.diff(pt) == 0) & (px[1:] == px[:-1]).all(axis=1)
                        & np.all([py[c][1:] == py[c][:-1] for c in cols], axis=0))
            last = (tg[-1], xg[-1:].copy(), {c: yg[c][-1:].copy() for c in cols})
            n_seams += int(seam.sum())
            tg, xg = tg[~seam], xg[~seam]
            yg = {c: v[~seam] for c, v in yg.items()}
            n_ref += int(tg.size)
            # the reference's flow after each of its events, translated onto the cell's instant of
            # that event: the two runs locate a diode zero ~1e-13 s apart, and on the switch node's
            # 0.2 V/ps ramp that offset alone read 400 x (cl_buck_pi, an uninterrupted fine run)
            # (an instant the translation carries past the cell's next event is not read: the
            # previous event's offset carried 0.0295 s's pre-event zeros 11 ps onto voltage_doubler's
            # post-event ramp, 2.3 x)
            if e_w.size and ev.size:
                m = np.clip(np.searchsorted(ev, e_w), 1, ev.size) - 1
                m = np.where(np.abs(ev[np.minimum(m + 1, ev.size - 1)] - e_w) < np.abs(ev[m] - e_w),
                             np.minimum(m + 1, ev.size - 1), m)
                d = np.where(np.abs(ev[m] - e_w) <= EVENT_MATCH, ev[m] - e_w, 0.0)
                dte_max = max(dte_max, float(np.abs(d).max()))
                ki = np.searchsorted(e_w, tg, side="right") - 1
                kc = np.clip(ki, 0, None)
                tg = tg + np.where(ki >= 0, d[kc], shift)
                base = np.where(ki >= 0, ev[m[kc]], base_ev)
                shift, base_ev = float(d[-1]), float(ev[m[-1]])
            else:
                tg = tg + shift
                base = np.full(tg.shape, base_ev)
            if ev.size:
                nxt = np.searchsorted(ev, base, side="right")
                keep = (nxt >= ev.size) | (tg < ev[np.minimum(nxt, ev.size - 1)])
                n_align_dropped += int((~keep).sum())
                tg, xg = tg[keep], xg[keep]
                yg = {c: v[keep] for c, v in yg.items()}
            # the jumps of the seam-free reference, its pair across the seam included
            jumps_tg = np.r_[jumps_tg, _jumps(np.r_[pending[2][-1:], tg] if pending is not None else tg)]
            if x_tols is None:
                # every stored column, or no verdict: a reference with another column set read
                # nothing of the stored columns and passed on the observables (cl_buck_pi, 11/13)
                if xs.shape != (t.size, xg.shape[1]) or (fl is not None and len(fl) != xs.shape[1]):
                    raise RefereeError(f"reference stores {xg.shape[1]} columns, the cell {xs.shape} "
                                       f"(floors {None if fl is None else len(fl)}): stored columns unread")
                x_tols = [max(rt * max(float(np.ptp(xs[:, j])), 1e-3 * float(np.abs(xs[:, j]).max())), ATOL,
                              float(fl[j]) if fl is not None else 0.0) for j in range(xs.shape[1])]
                for j in range(len(x_tols)):
                    acc[f"x[{j}]"] = _Lines(t, first)
                    order.append(f"x[{j}]")
            # the seam copies (pt, px, py) and the alignment arrays are this window's
            # temporaries: released before the previous window is read (F-R-6: they held
            # ~3 window sizes through that read, the traced peak's margin)
            seam = pt = px = py = m = d = ki = kc = base = nxt = keep = None
            if pending is not None:
                read(pending)
            pending = (t_prev, t_w, tg, yg, xg)
            t_prev = t_w
            del tg, xg, yg
        if pending is not None:
            read(pending)
        pending = None
    eg = np.unique(np.concatenate(eg_all)) if eg_all else np.zeros(0)
    if eg.size != ev.size or (ev.size and float(np.abs(eg - ev).max()) > EVENT_MATCH):
        n = min(eg.size, ev.size)
        return dict(comparable=False, why=f"reference events differ: {ev.size} vs {eg.size}, "
                    f"max |dt_e| {float(np.abs(eg[:n] - ev[:n]).max()) if n else float('nan'):.3g}")
    # the verdicts in the whole-run reading's order (its first failure is raised)
    got = {}
    for k in order:
        if isinstance(k, Exception):
            raise k
        got[k] = acc[k].result()
    worst, where, per, worst_whole, outside = 0.0, None, {}, 0.0, {}
    for c in tols:
        r, at = got[(c, "r")]
        whole = got[(c, "whole")][0]
        worst_whole = max(worst_whole, whole)
        # also against the range SO FAR through the line's end sample: stricter than the
        # engine's own (which goes on to the end of the exact step holding the line, a step
        # the stored trace does not show), so above 1 early in a run without a violation
        per[c] = dict(ratio=r, floor=floors[c], tol=tols[c], ratio_incl_settle=whole,
                      ratio_range_so_far=got[(c, "so_far")][0], stored_column=stored[c])
        if stored[c] is None:
            outside[c] = r
            continue
        if r > worst:
            worst, where = r, (c, at)
    # every stored column, each against its own promise and floor
    worst_x, n_x = (0.0, len(x_tols)) if x_tols else (None, 0)
    for j in range(n_x):
        r, at = got[f"x[{j}]"]
        worst_x = max(worst_x, r)
        if r > worst:
            worst, where = r, (f"x[{j}]", at)
    # the lines out of the verdict, by reason, over every column read; the post-event first
    # line is an open ENGINE item (cl_buck_pi x[3]: ~60 x the promise), reported, not hidden
    keys = [k for k in order if not isinstance(k, Exception)
            and (not isinstance(k, tuple) or (k[1] == "r" and stored[k[0]] is not None))]
    cs = [(k if isinstance(k, str) else k[0], acc[k].counts()) for k in keys]
    pf = max(((c, d) for c, d in cs if d["post_event_first_ratio"] is not None),
             key=lambda z: z[1]["post_event_first_ratio"], default=(None, None))
    unchecked = dict(n_lines_at_event=max(d["n_lines_at_event"] for _, d in cs),
                     n_lines_sub_resolution=max(d["n_lines_sub_resolution"] for _, d in cs),
                     n_lines_in_settle_unread=max(d["n_lines_in_settle_unread"] for _, d in cs),
                     post_event_first_line=dict(
                         n=int(first.sum()), ratio=None if pf[1] is None else pf[1]["post_event_first_ratio"],
                         at=None if pf[1] is None else (pf[0], pf[1]["post_event_first_at"]),
                         n_read=sum(d["n_post_event_first_read"] for _, d in cs)))
    # the chord reading beside the raw one (see _Lines._add and _verdict)
    va = [(k if isinstance(k, str) else k[0], acc[k]) for k in keys]
    cw = max(((c, a) for c, a in va if a.cu is not None), key=lambda z: z[1].cu, default=(None, None))
    cu = None if cw[1] is None else cw[1].cu
    lower = max(a.elo for _, a in va)
    # the lines a reading puts above the promise, per stored column (check() re-reads them)
    flagged = {j: np.flatnonzero(acc[f"x[{j}]"].lmax > 1.0) for j in range(n_x)}
    for c in tols:
        if stored[c] is not None:
            flagged[stored[c]] = np.union1d(flagged[stored[c]], np.flatnonzero(acc[(c, "r")].lmax > 1.0))
    chord = dict(verdict=_verdict(worst, cu, lower), ratio_chord=cu,
                 ratio_chord_at=None if cw[1] is None else (cw[0], cw[1].cat), ratio_chord_lower=lower,
                 end_mismatch=max(a.mm for _, a in va), n_lines_raw_reading=max(a.n_raw for _, a in va))
    return dict(comparable=True, ratio=worst, at=where, **chord, outside_promise=outside,
                _flagged={j: v for j, v in flagged.items() if v.size}, _x_tols=x_tols, ratio_incl_settle=worst_whole, settle_s=settle,
                settle_windows=int(win.shape[0]), settle_fallback=fallback, ratio_stored_columns=worst_x, n_columns=n_x, n_lines=int(np.sum(np.diff(t) > 0)),
                n_ref=n_ref, n_windows=n_windows, n_seams=n_seams, rtol=rt, per=per, not_in_ratio=unchecked,
                max_event_offset=dte_max, n_ref_dropped_by_alignment=n_align_dropped,
                n_output_floored=og.get("n_output_floored"), output_floor_max=og.get("output_floor_max"),
                wall_ref_s=round(time.perf_counter() - t0, 2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--units", required=True, help="file with one benchmark unit per line")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for u in Path(a.units).read_text(encoding="utf-8").split():
        try:
            rec = check(u)
        except Exception as ex:  # noqa: BLE001 - a harness failure is reported, never a pass
            why = f"{type(ex).__name__}: {ex}"[:300]
            rec = dict(unit=u, comparable=False, why=why, not_comparable_reason=why)
        with open(a.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
