# Error reference

Pulsim refuses rather than returning a wrong answer. Every error it raises
on purpose is a `pulsim.PulsimError`, and each class keeps the standard
base its raise sites used before, so code written against `ValueError`,
`RuntimeError` or `KeyError` keeps working. All of them live in
`pulsim.errors` and are also `pulsim.<Class>`.

| Class | Bases | Means | Attributes |
|---|---|---|---|
| `PulsimError` | `Exception` | any of the below | |
| `OptionsError` | `PulsimError`, `ValueError` | a keyword value no engine can take | `option` |
| `UnsupportedError` | `PulsimError`, `ValueError` | an engine refuses a device kind or a feature | `engine`, `feature`, `device`, `kind` |
| `NetlistError` | `PulsimError`, `ValueError` | the circuit itself is wrong (a pin on the wrong domain, a magnetic network with no reference) | `device`, `node` |
| `NameNotFoundError` | `PulsimError`, `KeyError` | `res.v` / `res.i` / a lookup on a name that is not registered | `name`, `kind`, `suggestions` |
| `ConvergenceError` | `PulsimError`, `RuntimeError` | the engine gave up | `kind`, `t_failed`, `device` on the exact engine |
| `SimulationAborted` | `ConvergenceError` | a transient died part-way | `partial` (the run up to the failure), `t_failed` |
| `SingularError` | `SimulationAborted` | the step failed on a singular matrix; the message names the rows (usually a floating node) | as `SimulationAborted` |
| `NewtonRoundoffBudgetExceeded` | `SimulationAborted` | the Newton roundoff-acceptance budget ran out | as `SimulationAborted` |
| `Cancelled` | `PulsimError`, `RuntimeError` | `should_continue` returned False | `where`, `point_index` |
| `InternalError` | `PulsimError`, `RuntimeError` | an engine broke its own invariant: a pulsim bug, please report it | |

`NameNotFoundError` is deliberately not a `ValueError`: a name lookup
caught by an `except ValueError` fallback would be swallowed.

## Catching

```python
import pulsim as p

try:
    res = p.simulate(b, t_end=1e-3, dt=1e-7, switch_fn=sw)
except p.UnsupportedError as e:      # a refusal: change the input
    print(e.engine, e.feature, e.device)
except p.SimulationAborted as e:     # the run died: inspect what it did
    res = e.partial
```

Catch by class, never with `except Exception`: a broad handler turns a
refusal into a silent wrong answer. A GUI that reports refusals can catch
`p.PulsimError` and show `str(e)`; everything else is a bug to surface.

A `SingularError` is raised when a fixed-step transient step meets a
singular matrix, also after its dt-halving retries (the variable-step
engine still reports a plain `SimulationAborted` with the same kind of
message). The same failure outside a transient (a DC operating point on its
own) stays a plain `RuntimeError` with the same message, so a
`ConvergenceError` handler does not start catching topology defects.

## Other exception and warning classes

These are public too, but do not derive from `PulsimError` (except
`XdevError`): catch them by their own name. Grouped by standard base.

**`ValueError`** — the input is wrong; change it.

| Class | Raised when | What to do |
|---|---|---|
| `pulsim.xdev.XdevError` (also a `PulsimError`) | `pulsim.xdev` refuses a law, a name or a model: a name that would reach generated C and is not `[A-Za-z][A-Za-z0-9_]*` or is a C keyword, a unit with other characters, a NaN default or bound | fix the named field |
| `ControlGraphBuildError` | a control graph cannot be built: an algebraic loop; a closed loop whose chain has continuous blocks and also ticks at a period; or two independent chains with continuous blocks in one run (two such `closed_loops=` entries, or one plus a `step_observer=`: "multiple independent Continuous control chains in one run are not supported") | break the loop with a delay; pass the ticking chain as `step_observer=`; merge the continuous chains into one `MixedDomainBlockChain` |
| `pulsim.control.IntegratorLimitsError` | an `Integrator` with `output_min > output_max`, at its first `update()` (not at construction); a control graph refuses it when built | swap or fix the limits |
| `pulsim.control.LookupTableError` | a `LookupTable1D` whose `xs` decrease somewhere, or whose `xs` and `ys` differ in length, at construction | sort the breakpoints |
| `RetiredDeviceError` | a builder method whose device was retired (`add_nonlinear_diode`: its law sources power below the knee) | use the replacement the message names |
| `pulsim.lib.PlecsImportError` | `pulsim.lib.import_plecs_xml` cannot read the file without guessing (an empty, non-numeric or non-finite value, a missing table) | fix the XML or transcribe the datasheet |
| `pulsim.lib.ProvenanceError` | a part file has no usable `provenance` block (not a mapping, or missing `source`, `source_ref`, `retrieved`, `method`) | add the fields the message lists |

**`LookupError`**

| Class | Raised when | What to do |
|---|---|---|
| `pulsim.lib.PartNotFound` | no part file on the search path matches the name (the message lists near names), or the only match is a synthetic illustration and `allow_synthetic` is not set | import the vendor's PLECS file, add a directory to `PULSIM_PARTS_PATH`, or pass `allow_synthetic=True` knowingly |

**`RuntimeError`**

| Class | Raised when | What to do |
|---|---|---|
| `DiodeModeInconsistentError` (in `pulsim._pulsim`; catch it as `RuntimeError`) | `engine='dsed'`: a stored sample breaks the PWL diode law (an ON diode carries reverse current, or an OFF one is forward-biased past its threshold) | report it with the circuit; rerun on `engine='trbdf2'` meanwhile |

**`UserWarning`** — the run finished; read the message before trusting the number.

| Class | Emitted when | What to do |
|---|---|---|
| `ResolutionWarning` | a `pwl` run with `resolution_diagnostics` on finds that `dt` does not resolve the circuit (a large truncation estimate or a Nyquist alternation, `res.resolution`) | shorten `dt`, or drop `dt` for the variable-step engine |
| `SourceTermWarning` | a `b_extra_fn` declares `interpolate_between_steps = True` and the run does not apply it (not `pwl`, or not every summed part declares it) | expect the function to be read at the engine's own instants |
| `GridWarning` | an unweighted sample statistic (`.mean()` and the like) of a `Signal` whose samples are not uniform in time | use `.avg()` / `.rms()` (time-weighted), or `np.asarray(sig)` to mean the samples on purpose |

## Run diagnostics

The warnings a `simulate()` call emits are also kept on its result, in
order, as `result.diagnostics["messages"]`: a tuple of records with
`code` (a stable name such as `"preflight_ties"`, `"dt_retries"`,
`"implausible_voltage"`), `message` (the warning's text) and `category`
(its warning class). The warnings themselves are unchanged: same
category, same text, same line attributed to your script. A tool that
shows them (a GUI's message panel) reads the tuple instead of capturing
warnings.

```python
for d in res.diagnostics["messages"]:
    print(d.code, d.category.__name__, d.message.splitlines()[0])
```
