# Choosing an integrator

`pulsim.simulate()` has four ways to step a transient. This page says what each
one is, when to pick it, and what it costs on two circuits whose answer is known.
For the options of each engine see [Numerical Solvers](solvers.md).

| Selection | What it is | Step |
|---|---|---|
| `engine='pwl', dt=...` | Trapezoidal companion model on a fixed grid. At `t = 0`, at every switch-state change and at every source breakpoint the *restart rule* replaces the next steps by three L-stable SDIRK(2,2) steps, so a discontinuity does not ring. Second order between events. | fixed, `dt` required |
| `engine='trbdf2'` | TR-BDF2: a trapezoidal stage then a BDF2 stage, second order and L-stable, with a local error estimate against `rtol` / `atol`. Switch and diode events are located and landed on. | variable; `dt=` is the step ceiling |
| `engine='trbdf2', integrator='esdirk43'` | ESDIRK4(3)6L[2]SA: six-stage, fourth order (third-order embedded estimate), L-stable. Same event handling as TR-BDF2. Opt-in. | variable |
| `engine='exact'` (alias `'dsed'`) | For a circuit that is linear in each switch mode: the state is propagated by the closed-form solution of each mode, events are located on that solution. Circuits it cannot pose (Newton devices, some ideal-element topologies) are refused by name. | event to event |

`engine='auto'` (the default) is not a fifth method: with `dt` it runs `pwl`,
without `dt` it runs `trbdf2` when the circuit qualifies; `result.engine_used`
says which and `result.engine_route_reason` why.

## When to choose which

- **`pwl`**: a closed-loop converter model with a controller on a fixed sample
  time, a C block, or any run you want on a known grid. Its error is set by `dt`
  alone (second order, so halving `dt` divides it by about four between events).
- **`trbdf2`**: the general default without `dt`, for nonlinear devices (MOSFET,
  Shockley diode, saturable cores) and stiff circuits. Its cost follows the
  tolerance: on circuits that ring, tight `rtol` costs many steps (table 2).
- **`esdirk43`**: when the steps are limited by accuracy, not by events: resonant
  tanks, LLC / series-resonant stages, long smooth transients. It costs about
  five linear solves per step against TR-BDF2's two, and wins when it needs far
  fewer steps. On hard-switched circuits where every step is near an event it
  does not pay (each event is followed by a forced low-order SDIRK step), and it is
  refused on the Bergeron line (see [Known Limitations](known-limitations.md)).
- **`exact`**: a piecewise-linear circuit (ideal or resistive switches and diodes,
  R, L, C, linear sources) where you want the answer to round-off, a reference
  for the other engines, or periodic steady state and sensitivities on the exact
  path. See [Ideal Switch & Diode Complementarity](ideal-switch.md) for the ideal
  elements.

## Measured accuracy and cost

Both circuits were run on 2026-12-10 on the 3.2 development line (extension
built at commit 3c7b86c0; `pulsim.__version__` reads 3.1.0), macOS, one process.
"Solves" is `result.stats.n_solves` (linear solves, rejected steps included;
`pwl` and `exact` do not count them, see "Rows"). Wall time is the best of three
runs on a shared machine: read it as indicative. `atol` is `1e-3 · rtol`.

**1. Hard-switched CCM buck** (24 V, `g_on` = 1e3 S, `g_off` = 1e-9 S, 100 µH,
47 µF, 1 Ω, D = 0.5, 100 kHz, 40 periods from rest). Error: `i(L)` at 40 T
against the 50-digit reference 11.8015131102418 A
(`openspec/changes/add-exact-propagator-strategy/probes/references_50_digits.py`).

| Selection | Error (A) | Rows | Solves | Wall (ms) |
|---|---:|---:|---:|---:|
| `pwl`, `dt` = 1e-7 | 3.1e-8 | 4001 | — | 0.9 |
| `pwl`, `dt` = 1e-8 | 3.1e-10 | 40001 | — | 6.3 |
| `trbdf2`, `rtol` = 1e-6 | 2.2e-7 | 1150 | 2304 | 0.5 |
| `trbdf2`, `rtol` = 1e-8 | 3.2e-7 | 1604 | 3216 | 0.7 |
| `esdirk43`, `rtol` = 1e-6 | 5.5e-9 | 1125 | 5389 | 0.8 |
| `esdirk43`, `rtol` = 1e-8 | 5.7e-9 | 1126 | 5389 | 0.8 |
| `exact` | 7.1e-15 | 1197 | (80 mode steps) | 1.6 |

On this circuit the variable-step errors do not fall with `rtol`: they are set at
the 80 gate edges, not by the step error. TR-BDF2 at either tolerance is less
accurate than `pwl` at `dt` = 1e-7.

**2. Series RLC ringing** (10 V step at t = 0 into 0.2 Ω, 10 µH, 1 µF from rest,
Q ≈ 16, 50 kHz, 200 µs = 10 periods). Error: `v(c)` at 200 µs against the closed
form `V·(1 − e^(−αt)·(cos ω_d t + (α/ω_d)·sin ω_d t))`.

| Selection | Error (V) | Rows | Solves | Wall (ms) |
|---|---:|---:|---:|---:|
| `pwl`, `dt` = 1e-7 | 3.1e-3 | 2001 | — | 0.3 |
| `pwl`, `dt` = 1e-8 | 3.1e-5 | 20001 | — | 2.5 |
| `trbdf2`, `rtol` = 1e-6 | 1.3e-3 | 2622 | 5389 | 1.0 |
| `trbdf2`, `rtol` = 1e-8 | 6.0e-5 | 12266 | 24613 | 4.2 |
| `esdirk43`, `rtol` = 1e-6 | 5.6e-7 | 1005 | 5023 | 0.6 |
| `esdirk43`, `rtol` = 1e-8 | 5.5e-7 | 1020 | 5123 | 0.6 |
| `esdirk43`, `rtol` = 1e-10 | 1.4e-8 | 2626 | 13548 | 1.9 |
| `exact` | 3.6e-15 | 3236 | (20 mode steps) | 3.9 |

Here the steps are limited by accuracy and the fourth order shows: ESDIRK at
`rtol` 1e-6 is 100 times more accurate than TR-BDF2 at 1e-8 with a fifth of the
solves. Its two looser rows are the same because the step is capped at the
default ceiling (the largest step of these runs is 2e-7 s, `t_end`/1000); pass
`dt=` to raise the ceiling or tighten `rtol` to go below it.

## Checking your own circuit

Run the same netlist on two selections at two tolerances (or two `dt`) each, and
check that the answer you care about moves by less than you need between them.
If the circuit is piecewise linear, `engine='exact'` gives the reference.
