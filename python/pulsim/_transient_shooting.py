"""Periodic steady state on the fixed (``pwl``) and variable (``trbdf2``)
engines: add-periodic-steady-state-shooting group 5.

The unknown is the TRUE state at the section ``t0 = 0`` -- capacitor
voltages and inductor currents (design D1). A period run starts from the
MNA vector ``X(x)`` that carries exactly that state (minimum norm, every
other entry zero) and reads the state back at ``T``:

* ``pwl`` runs with ``discontinuity_restart=True`` and
  ``enable_substep_state_correction=True``: the first steps after ``t0``
  are the restart rule's SDIRK steps, which read no derivative history,
  so ``P`` is a function of the true state alone (measured: bit for bit
  the map from the engine's own full vector at ``kT``). That is the
  transient's own map only when the transient restarts at ``t0`` too,
  i.e. when a gate edge falls at ``t0``; without one the fixed engine is
  refused (feature ``'section'``), never answered with an orbit its
  transient does not reach.
* ``trbdf2`` runs at ``rtol = 1e-10``, ``atol = 1e-13`` unless the
  caller's ``options`` say otherwise, with the step ceiling ``dt``
  (default ``T/100``): with ``dt`` unset ``simulate`` caps the step at
  ``t_end/1000``, so a one-period run and a long transient would be two
  different integrations with two different orbits.

``M`` is a forward-difference Jacobian of ``P`` (``n`` period runs),
updated by Broyden rank-one steps between refreshes; it is refreshed when
the scaled residual falls by less than a factor 10 in an accepted step, when no
backtracking step is accepted, and always at the candidate orbit before
the stopping rule reads it, so the reported multipliers and the step
test are those of a fresh difference Jacobian (design D3). The Newton
iteration, its globalisation and its stopping rule are those of the
exact path (D4).
"""

from __future__ import annotations

import numpy as np

# Forward-difference step, of (scale_j + |x_j|), and the relative noise
# of one period run it divides: the fixed engine is deterministic to
# rounding; a variable-step run moves by its tolerance when x moves (its
# step sequence changes), so it takes a larger step (DECISIONS 20).
_FD_REL = {"pwl": 1e-6, "trbdf2": 1e-4}
_RUN_NOISE_PWL = 1e-14
# The band at the route's own trbdf2 rtol (1e-10): 100 x 1e-10 / 1e-4.
# An explicit, looser rtol takes a band measured from the Jacobian
# itself, never below this one (_measured_band).
_BAND_TRBDF2 = 1e-4
_SLOW = 0.1             # residual ratio above which M is refreshed


def _unsup(feature, msg):
    from .periodic_steady_state import _unsup as u
    return u(feature, msg)


class TransientMap:
    """One period of ``engine`` from the true state (the map ``P``)."""

    loop = "fd-broyden"

    def __init__(self, builder, T, switch_fn, engine, dt=None, options=None,
                 *, closed_loops=None, step_observer=None,
                 controller_period=None, control=None):
        from .periodic_steady_state import (_check_circuit, _check_schedule,
                                            _err, _refuse_closed_loop)
        from .periodic_steady_state import _from_circuit
        from ._control_plan import compose_control
        from ._control_pss import (
            ControlGraphStateMapper, active_graph_ids, active_sink_sources,
            check_hidden_controller_state, normalize_control_args,
        )
        builder, circuit = _from_circuit(builder)
        # the runs take the Circuit itself: one symbolic analysis for all
        self._src = builder if circuit is None else circuit
        self.builder, self.T, self.engine = builder, float(T), engine
        switch_fn, closed_loops, step_observer, controller_period = \
            normalize_control_args(
                builder, switch_fn=switch_fn, closed_loops=closed_loops,
                step_observer=step_observer,
                controller_period=controller_period, control=control)
        has_ctrl = bool(closed_loops) or step_observer is not None
        check_hidden_controller_state(
            switch_fn=switch_fn, closed_loops=closed_loops,
            step_observer=step_observer,
            refuse_closed_loop_fn=None if has_ctrl else _refuse_closed_loop,
            period=self.T)
        self.user_sf = switch_fn
        self.user_loops = closed_loops
        self.user_obs = step_observer
        self.controller_period = controller_period
        if engine not in ("pwl", "trbdf2"):
            raise _err(f"engine must be 'exact', 'dsed', 'pwl' or "
                       f"'trbdf2', got {engine!r}")
        names = getattr(builder, "_device_loss_names", lambda: [])()
        if names:
            # each period is a fresh run from a seeded state: the turn-on
            # at t = 0 is never a commutation and the last step's heat is
            # dropped, so the orbit would omit loss energy silently
            raise _unsup("device_losses", f"the loss port of {names[0]!r} "
                         "(set_device_losses): each period is a fresh run, "
                         "which drops the turn-on at the period start and "
                         "the heat in flight at its end. Use one long "
                         "simulate(engine='pwl') run.")
        comps = list(builder.components())
        for c in comps:
            if (c.get("params") or {}).get("gate") == 2:   # Gate::Latching
                # the latch is not in x: every period run starts it OFF,
                # so a thyristor fired before t = 0 would be cut off
                raise _unsup("gated_diode", f"the latching device "
                             f"{c['name']!r} (thyristor / TRIAC): its latch "
                             "is not part of the state each period run "
                             "starts from. Use one long simulate() run.")
        opts = dict(options or {})
        from .periodic_steady_state import _closed_loop_source
        if _closed_loop_source(opts.get("b_extra_fn")):
            raise _unsup("closed_loop", "options['b_extra_fn'] is a control "
                         "graph's driven-source overlay; the period runs run "
                         "no controller.")
        for k in ("initial_state", "t_end", "engine", "switch_fn",
                  "resume_from", "closed_loops", "step_observer"):
            if k in opts:
                raise _unsup(k, f"options[{k!r}]: the period runs set the "
                             "start, the end and the schedule themselves; "
                             "a controller with hidden state has no place "
                             "in the true state of the section.")
        plan = compose_control(
            builder, closed_loops, step_observer, controller_period,
            switch_fn, resume=False, snapshot=None)
        self._active_graphs = active_graph_ids(plan)
        active_sinks = active_sink_sources(plan)
        from .periodic_steady_state import _refuse_graph_driven
        _refuse_graph_driven(builder, active_sinks=active_sinks)
        _check_circuit(builder, self.T, comps)
        self.sf = plan.switch_fn if has_ctrl else switch_fn
        self.mapper = ControlGraphStateMapper(plan.graphs, self.T)
        if engine == "pwl":
            if dt is None or not (dt > 0):
                raise _err("engine='pwl' needs dt > 0.")
            N = self.T / dt
            if abs(N - round(N)) > 1e-9 * N:
                raise _err(f"engine='pwl': period/dt = {N!r} is not an "
                           "integer, so the section does not fall on the "
                           "grid.")
            self.n_grid = int(round(N))
            for k in ("discontinuity_restart",
                      "enable_substep_state_correction"):
                if k in opts and not opts[k]:
                    raise _unsup(k, f"options[{k!r}]=False: the fixed "
                                 "engine's map needs the restart rule and "
                                 "event splitting (a period then depends on "
                                 "the true state alone); the orbit is the "
                                 "one simulate(engine='pwl', dt=dt, "
                                 "discontinuity_restart=True, "
                                 "enable_substep_state_correction=True) "
                                 "reaches.")
            opts.update(dt=float(dt), discontinuity_restart=True,
                        enable_substep_state_correction=True)
            if has_ctrl:
                opts.setdefault("control_tick", "state")
        else:
            if has_ctrl:
                # Validate variable-step compatibility (e.g. compute_delay)
                plan_v = plan.for_variable_step("trbdf2")
                if plan_v.every_step:
                    raise _unsup(
                        "step_observer",
                        "a step_observer without a Rate or controller_period "
                        "has no cadence on engine='trbdf2'.")
            for k, v in (("rtol", 1e-10), ("atol", 1e-13)):
                if opts.get(k) is None:     # None is unset, as in simulate
                    opts[k] = v
            opts["dt"] = float(dt) if dt is not None else self.T / 100.0
        self.kw = opts
        # |mu| within `marginal` of 1 cannot be told from 1 by a difference
        # Jacobian: 100 x (run noise / step) (measured noise 0.4 rtol/h)
        self.fd_rel = _FD_REL[engine]
        noise = (_RUN_NOISE_PWL if engine == "pwl"
                 else float(opts.get("rtol", 1e-10)))
        self.marginal = max(1e-10, 100.0 * noise / self.fd_rel)
        # rtol as the run noise is a bound, not a measurement: at rtol 1e-5
        # it gives a band of 10, so every orbit read "I - M is singular",
        # while the multipliers were 3e-6 from the exact ones (DCM / CCM
        # buck, T/100 step ceiling). Such a band is measured instead.
        self.band_pending = engine == "trbdf2" and \
            self.marginal > 1.5 * _BAND_TRBDF2   # not at 1e-10 by rounding
        from . import _pulsim
        controlled = _pulsim._switch_census(builder.graph, builder.pool)[2]
        if self.sf is None and len(controlled):
            raise _err(f"the circuit has {len(controlled)} controlled "
                       "switch(es) and no switch_fn: there is no gate "
                       "schedule to be periodic in.")
        self._check_gate(self.sf, _check_schedule, _err)

        # the true state: capacitor voltages and inductor currents
        n_full = len(builder.state_var_names())
        rows, labels, devs = [], [], []
        graph = builder.graph
        for c in comps:
            if c["kind"] == "capacitor":
                a, k = (int(v) for v in c["nodes"])
                r = np.zeros(n_full)
                if a >= 0:
                    r[a] += 1.0
                if k >= 0:
                    r[k] -= 1.0
                rows.append(r)
                labels.append(f"v({graph.node_name(a)})" if k < 0 and a >= 0
                              else f"v({c['name']})")
                devs.append([c["name"]])
            elif c["kind"] == "inductor":
                r = np.zeros(n_full)
                r[int(builder.pool.branch_var_id_for_inductor(
                    c["branch_id"], graph))] = 1.0
                rows.append(r)
                labels.append(f"i({c['name']})")
                devs.append([c["name"]])
        if not rows:
            raise _err("the circuit has no capacitors or inductors, so it "
                       "has no periodic state: its solution is algebraic "
                       "at every instant.")
        self.Cm = np.array(rows)
        if np.linalg.matrix_rank(self.Cm) < len(rows):
            raise _unsup("state", "the capacitor voltages and inductor "
                         "currents are not independent (a capacitor loop or "
                         "an inductor cut-set), so they are not a state.")
        self.pinv = np.linalg.pinv(self.Cm)
        self.n_circuit = len(rows)
        self.n_ctrl = self.mapper.n_ctrl
        self.ctrl_labels = list(self.mapper.labels)
        self.labels = [*labels, *self.mapper.labels]
        self.label_devices = [*devs, *self.mapper.devices]
        self.n = self.n_circuit + self.n_ctrl
        self.n_runs = self.n_steps = 0
        self.n_jacobians = self.n_broyden = 0

    def _check_gate(self, sf, check_schedule, err):
        from .periodic_steady_state import _refuse_closed_loop
        _refuse_closed_loop(sf, active_graphs=self._active_graphs)
        T = self.T
        if sf is None:
            if self.engine == "pwl":
                raise _unsup("section", self._no_edge())
            return
        if hasattr(sf, "next_edge_after"):
            check_schedule(sf, T, active_graphs=self._active_graphs)
            edge0 = not (sf(0.0) == sf(T * (1.0 - 1e-9)))
        elif self.engine == "pwl":
            # an opaque gate is sampled at the grid points (the restart
            # rule's step-start sampling): periodic on the grid or refused
            dt = T / self.n_grid
            if any(not (sf(k * dt) == sf(T + k * dt))
                   for k in range(self.n_grid)):
                raise err(f"the gate schedule is not periodic with "
                          f"period={T!r} on the grid dt={dt!r}.")
            edge0 = not (sf(0.0) == sf(T - dt))
        else:
            raise _unsup("switch_fn", "switch_fn is an opaque Python "
                         "callable (no next_edge_after(t)): the variable-step "
                         "engine finds its edges by sampling, which is not "
                         "reproducible between map evaluations. Give it a "
                         "next_edge_after(t) method or use a built-in "
                         "schedule.")
        if self.engine == "pwl" and not edge0:
            raise _unsup("section", self._no_edge())

    def _no_edge(self):
        return ("no gate edge at the section t = 0. The fixed engine's map "
                "restarts its trapezoidal history at t = 0, which its "
                "transient does only at a discontinuity, so the orbit would "
                "not be the one the transient reaches. Put a gate edge at "
                "t = 0 (the built-in PWM helpers' rising edge is there) or "
                "use engine='exact' or 'trbdf2'.")

    # -- the map -------------------------------------------------------
    def full(self, x):
        """The MNA vector that carries the true circuit state."""
        x_circ = np.asarray(x, dtype=float)[:self.n_circuit]
        return self.pinv @ x_circ

    def simulate(self, x, periods=1):
        from . import simulate
        from ._control_state import suppress_sweep_points
        x = np.asarray(x, dtype=float)
        if self.n_ctrl > 0:
            self.mapper.seed(x[self.n_circuit:])
            with suppress_sweep_points():
                return simulate(
                    self._src, t_end=periods * self.T, engine=self.engine,
                    switch_fn=self.user_sf, closed_loops=self.user_loops,
                    step_observer=self.user_obs,
                    controller_period=self.controller_period,
                    initial_state=self.full(x), **self.kw)
        return simulate(self._src, t_end=periods * self.T,
                        engine=self.engine, switch_fn=self.sf,
                        initial_state=self.full(x), **self.kw)

    def run(self, x):
        """``(x(T), max |x_i(t)|, the run)``; a failed run raises."""
        from ._result_views import states_as_array
        from .periodic_steady_state import _conv
        x = np.asarray(x, dtype=float)
        self.n_runs += 1
        try:
            res = self.simulate(x)
        except RuntimeError as e:
            if isinstance(e, (NotImplementedError, RecursionError)) or \
                    type(e).__name__ == "_CxxCancelled":
                raise
            raise _conv(f"a period run failed: {e}") from e
        t = np.asarray(res.times, dtype=float)
        if not abs(t[-1] - self.T) <= 1e-9 * self.T:
            raise _conv(f"a period run ended at t = {t[-1]!r}, not at the "
                        f"period {self.T!r}.")
        Y = states_as_array(res) @ self.Cm.T
        x_circ_end = Y[-1].copy()
        sc_circ = np.abs(Y).max(axis=0)
        if self.n_ctrl > 0:
            x_ctrl_0 = x[self.n_circuit:]
            x_ctrl_end = self.mapper.read()
            x_end = np.concatenate([x_circ_end, x_ctrl_end])
            ref_sc = (float(sc_circ.max())
                      if sc_circ.size and float(sc_circ.max()) > 0 else 1.0)
            sc_ctrl = np.maximum(
                np.maximum(np.abs(x_ctrl_0), np.abs(x_ctrl_end)),
                1e-3 * ref_sc)
            sc = np.concatenate([sc_circ, sc_ctrl])
        else:
            x_end = x_circ_end
            sc = sc_circ
        self.n_steps += max(len(t) - 1, 0)
        return x_end, sc, res

    # -- diagnostics shared with the exact path's messages --------------
    def name_states(self, v, scale=None):
        from .periodic_steady_state import _Solver
        return _Solver.name_states(self, v, scale)


def _measured_band(m, M, M10, scale, x):
    """The marginal band of an explicit trbdf2 rtol, from the run itself:
    ``100 x |M(10h) - M(h)|`` (the Jacobian's noise ``noise / h`` plus the
    truncation of the larger step, both overestimating), scaled to the
    states (``D^-1 dM D``, the eigenvalues' frame); never above the rtol
    bound, never below the default route's band. Measured once (n runs)."""
    m.band_pending = False
    d = np.maximum(scale + np.abs(x), 1e-300)
    eps = float(np.abs((M10 - M) * d[None, :] / d[:, None]).max())
    m.band_measured = eps
    return min(m.marginal, max(_BAND_TRBDF2, 100.0 * eps))


def solve(m, x, *, rtol, max_period_runs, n_relax, relax=False):
    """Newton shooting on ``m`` from ``x``: ``(x0, M, mu, history,
    full_state, residual, last run, err_est, reached_rtol)`` or a
    ``ConvergenceError``."""
    from .periodic_steady_state import (_ARMIJO, _N_LAMBDA, _RTOL, _conv,
                                        _rounding_floor)
    rtol_req = float(rtol)
    rtol = rtol_req
    # only a closure the caller did not pass (``relax``) is relaxed
    allow_relax = (m.engine == "trbdf2" and relax and rtol_req == _RTOL)
    relax_closures = (rtol_req, 1e-8, 1e-7) if allow_relax else (rtol_req,)
    rtol_max = relax_closures[-1]
    relax_step = 0
    n = m.n
    scale = np.zeros(n)
    history: list = []

    def scaled(v, x0):
        den = rtol * (scale + np.abs(x0))
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(v == 0.0, 0.0, np.abs(v) / np.where(
                den > 0, den, 1e-300))
        return float(q.max())

    def norm(xe, sc, x0):
        nonlocal scale
        scale = np.maximum(scale, sc)
        return scaled(xe - x0, x0)

    def budget(extra=""):
        if m.n_runs >= max_period_runs:
            raise _conv(
                f"no periodic orbit found within max_period_runs="
                f"{max_period_runs}{extra} on engine={m.engine!r}. Residual "
                f"history max|P(x)-x|: {[f'{h:.3e}' for h in history]}.")

    def jac(x0, xe, step=1.0):
        """Forward differences of P at x0 (n runs)."""
        M = np.empty((n, n))
        for j in range(n):
            h = step * m.fd_rel * max(scale[j] + abs(x0[j]), 1e-12)
            xj = x0.copy()
            xj[j] += h
            budget(" (computing M by finite differences)")
            M[:, j] = (m.run(xj)[0] - xe) / h
        m.n_jacobians += 1
        return M

    x = np.asarray(x, dtype=float).copy()
    xe, sc, last = m.run(x)
    r = norm(xe, sc, x)
    M = jac(x, xe)
    fresh = True
    relax_rounds = 0
    # the estimate a full step from r <= 1 started at (-1: none), and how
    # many such steps in a row did not halve it: with a difference M the
    # convergence is linear at |M - M_fd| / (1 - |mu|), not quadratic
    polished, stalls = -1.0, 0
    err_est = float("nan")
    I_n = np.eye(n)
    while True:
        r = norm(xe, sc, x)
        G = xe - x
        history.append(float(np.abs(G).max()))
        if r <= 1.0 and not fresh:
            # the stopping rule reads M: never a Broyden estimate
            M, fresh = jac(x, xe), True
        IM = I_n - M
        sig = np.linalg.svd(IM, compute_uv=False)
        eig_im = np.linalg.eigvals(IM) if m.n_ctrl > 0 else None

        def is_singular():
            if m.n_ctrl > 0:   # controller scaling makes sigma_min small with every multiplier far from 1
                # cond(I - M) >= 1e10 times the FD noise (>= marginal >= 1e-10
                # relative) is a relative error >= 1 in the Newton step: no digit
                return (sig[-1] <= 1e-10 * max(1.0, sig[0])
                        or float(np.min(np.abs(eig_im))) <= m.marginal)
            # the open-loop rule, unchanged
            return sig[-1] <= m.marginal * max(1.0, sig[0])

        singular = is_singular()
        if singular and getattr(m, "band_pending", False) and fresh:
            # the rtol bound calls it singular: measure the band, once
            m.marginal = _measured_band(m, M, jac(x, xe, 10.0), scale, x)
            singular = is_singular()
        if r <= 1.0:
            # stop on the orbit error estimate (I - M)^-1 G, the next
            # correction (|G| / (1 - |mu|) with a slow mode), not on |G|
            if singular:
                err_est = float("nan")
                break
            corr = np.abs(np.linalg.solve(IM, G)) + _rounding_floor(IM, scale)
            est = scaled(corr, x)
            err_est = float(corr.max())
            if est <= 1.0:
                break
            stalls = stalls + 1 if polished >= 0.0 and not (
                est <= 0.5 * polished) else 0
            if stalls >= 3:
                if relax_step + 1 < len(relax_closures) and est * (rtol / rtol_max) <= 1.0:
                    relax_step += 1
                    rtol = relax_closures[relax_step]
                    est = scaled(corr, x)
                    if est <= 1.0:
                        break
                    polished, stalls = est, 0
                else:
                    raise _conv(
                        f"the orbit error estimate |(I - M)^-1 G| = "
                        f"{err_est:.3e} stopped decreasing above the requested "
                        f"rtol={rtol_req:g} on engine={m.engine!r}: the period "
                        "map's rounding (or the difference Jacobian's error), "
                        "amplified by 1/(1 - |mu|), is above the tolerance. "
                        "Loosen rtol.")
            else:
                polished = est
        else:
            polished, stalls = -1.0, 0
        if singular:
            if not fresh:
                M, fresh = jac(x, xe), True
                continue
            if r > 1.0 and getattr(m, "n_ctrl", 0) > 0 and relax_rounds < 3:
                relax_rounds += 1
                polished, stalls = -1.0, 0
                for _ in range(n_relax):
                    budget()
                    x = xe
                    xe, sc, last = m.run(x)
                M, fresh = jac(x, xe), True
                continue
            _, _, Vt = np.linalg.svd(IM)
            if getattr(m, "band_measured", None) is not None:
                raise _conv(
                    f"I - M cannot be told from singular at rtol="
                    f"{m.kw['rtol']:g} on engine='trbdf2': the difference "
                    f"Jacobian's measured noise gives a band of "
                    f"{m.marginal:.1e} around multiplier 1, wider than this "
                    "orbit's distance to it. Tighten rtol (or omit it: the "
                    "route runs at 1e-10). States of the marginal "
                    f"direction: {m.name_states(Vt[-1], scale)}.")
            raise _conv(
                "I - M is singular: a Floquet multiplier equals 1, so the "
                "orbit is not isolated (a floating capacitor, an inductor "
                "loop with no resistance, an integrator with no path to its "
                f"input). States of the marginal direction: "
                f"{m.name_states(Vt[-1], scale)}.")
        delta = np.linalg.solve(IM, G)
        accepted = False
        lam = 1.0
        for _ in range(_N_LAMBDA):
            budget()
            xt = x + lam * delta
            xte, tsc, tlast = m.run(xt)
            r_new = norm(xte, tsc, xt)
            if r_new <= (1.0 - _ARMIJO * lam) * norm(xe, sc, x) or (
                    r <= 1.0 and r_new <= 1.0):
                if lam < 1.0:   # damped: contracts by ~(1 - lam)
                    polished, stalls = -1.0, 0
                # Broyden on G = P - x: J += (dG - J s) s^T / s^T s
                s_ = xt - x
                J = M - I_n
                dG = (xte - xt) - G
                J = J + np.outer(dG - J @ s_, s_) / float(s_ @ s_)
                M, fresh = J + I_n, False
                m.n_broyden += 1
                x, xe, sc, last = xt, xte, tsc, tlast
                accepted = True
                if r_new > _SLOW * r and r_new > 1.0:
                    M, fresh = jac(x, xe), True
                break
            lam *= 0.5
        if accepted:
            continue
        if not fresh:
            M, fresh = jac(x, xe), True
            continue
        relax_rounds += 1
        polished, stalls = -1.0, 0
        if relax_rounds > 3:
            raise _conv(
                "Newton made no progress after three rounds of "
                f"{n_relax} relaxation periods on engine={m.engine!r}. "
                f"Residual history max|P(x)-x|: "
                f"{[f'{h:.3e}' for h in history]}.")
        for _ in range(n_relax):
            budget()
            x = xe
            xe, sc, last = m.run(x)
        M, fresh = jac(x, xe), True

    mu = np.linalg.eigvals(M)
    lam_, vec = np.linalg.eig(M)
    for i, m_ in enumerate(lam_):
        if abs(abs(m_) - 1.0) < m.marginal:
            if getattr(m, "band_measured", None) is not None:
                raise _conv(
                    f"Floquet multiplier {m_:.9g} cannot be told from the "
                    f"unit circle at rtol={m.kw['rtol']:g} on engine="
                    f"'trbdf2': the difference Jacobian's measured band is "
                    f"{m.marginal:.1e}. Tighten rtol (or omit it: the route "
                    "runs at 1e-10). States of the marginal direction: "
                    f"{m.name_states(vec[:, i], scale)}.")
            raise _conv(
                f"the orbit is not isolated: Floquet multiplier {m_:.9g} "
                "lies on the unit circle within the accuracy of the "
                f"difference Jacobian ({m.marginal:.0e} on engine="
                f"{m.engine!r}), so neighbouring solutions need not decay "
                "to it (a lossless loop or an undamped integrator). "
                f"States of the marginal direction: "
                f"{m.name_states(vec[:, i], scale)}.")
    # No separate verification period: a period run is a fresh, fully
    # deterministic simulate() from X(x), so re-running x reproduces the
    # accepted run bit for bit (DECISIONS 17); that run is the orbit.
    residual = float(np.abs(xe - x).max())
    if isinstance(last, dict):
        full = (np.asarray(last["states_full"][-1], dtype=float)
                if last.get("states_full") is not None else None)
    else:
        from ._result_views import states_as_array
        full = np.array(states_as_array(last)[-1], dtype=float)
    vrun = last
    return x, M, mu, history, full, residual, vrun, err_est, float(rtol)


def periodic_steady_state_on(builder, *, period, switch_fn, engine, dt,
                             options, start_from, max_period_runs, n_relax,
                             rtol, sensitivities, closed_loops=None, relax=False,
                             step_observer=None, controller_period=None,
                             control=None):
    """:func:`pulsim.periodic_steady_state` on ``engine`` (pwl, trbdf2)."""
    from .periodic_steady_state import (PeriodicSteadyStateResult, _classify,
                                        _err)
    if sensitivities is not None:
        raise _unsup("sensitivities", "orbit sensitivities exist on "
                     f"engine='exact' only (engine={engine!r}: refused, never "
                     "a finite difference).")
    m = TransientMap(builder, period, switch_fn, engine, dt, options,
                     closed_loops=closed_loops, step_observer=step_observer,
                     controller_period=controller_period, control=control)
    n = m.n
    if start_from is None:
        x = np.concatenate([
            np.zeros(m.n_circuit, dtype=float),
            m.mapper.initial_state(),
        ])
    elif isinstance(start_from, PeriodicSteadyStateResult):
        x = np.asarray(start_from.x0, dtype=float).copy()
    else:
        x = np.asarray(start_from, dtype=float).reshape(-1).copy()
    if x.shape != (n,):
        raise _err(f"start_from has {x.size} entries; the state has {n} "
                   f"({m.labels}).")
    solved = False   # any failure (KeyboardInterrupt too) restores the caller's controller state
    try:
        x0, M, mu, history, full, residual, vrun, err_est, reached_rtol = solve(
            m, x, rtol=rtol, max_period_runs=max_period_runs, n_relax=n_relax,
            relax=relax)
        solved = True
    finally:
        if not solved:
            m.mapper.restore_original()
    x_ctrl_star = x0[m.n_circuit:].copy()
    if m.n_ctrl > 0:
        m.mapper.seed(x_ctrl_star)
    unstable = [(i, complex(v), _classify(v)) for i, v in enumerate(mu)
                if abs(v) >= 1.0]
    res = PeriodicSteadyStateResult(
        x0=x0, state_labels=list(m.labels), _orbit=vrun, monodromy=M,
        multipliers=mu, stable=not unstable, unstable_multipliers=unstable,
        pattern=[], residual=residual, residual_history=history,
        pattern_history=[], n_period_runs=m.n_runs,
        n_engine_steps=m.n_steps, period=m.T, _ctx=m, full_state=full,
        orbit_error_estimate=err_est,
        controller_state=x_ctrl_star,
        controller_labels=list(m.ctrl_labels),
        reached_rtol=reached_rtol)
    return res
