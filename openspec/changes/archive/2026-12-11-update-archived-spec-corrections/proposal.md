## Why
Three living specs state things the code does not do. The schematic renderer's deltas
(`archive/2026-12-11-add-schematic-renderer-v2`) were archived as first written, without the
reconciliations its tasks.md recorded (4.6 and 4.7 STRUCK / SUPERSEDED 2026-11-29: no golden SVGs;
branch records are dicts; `BranchKind` lives in `pulsim._pulsim`), and `circuit-ir` promises units
on probes that only `Circuit.unit_of()` has. Found by the review of 2026-12-10 of
`feat/3.2-finish`; each claim was re-checked on the 3c7b86c0 extension before writing this.

## What Changes
- `schematic-rendering` "Topology Templates": the buck / boost / flyback templates are tested by
  their layout positions (`python/tests/test_template_layouts.py`), not against a golden SVG
  (`python/tests/fixtures/schematic/buck.svg` never existed).
- `python-bindings` "Component Introspection Binding": `components()` returns dicts on both
  `CircuitBuilder` and `Circuit`; `node_position_hint` is a `CircuitBuilder` method (a frozen
  `Circuit` has none).
- `python-bindings` "Component Descriptor Enumeration": entries are dicts with the keys `name`,
  `kind`, `nodes`, `params`, `branch_id`.
- `python-bindings` "Graph Branch Enumeration": branch records are dicts; the enum is
  `pulsim._pulsim.BranchKind` (not re-exported as `pulsim.BranchKind`).
- `python-bindings` "Position Hint Accessors": the ground node is `b.graph.ground()` (a method).
- `circuit-ir` "Domain-Tagged Nodes": the unit of a node's domain is reported by
  `Circuit.unit_of(node)`; result traces carry no unit (`docs/known-limitations.md`).
- No code change; documentation of what holds.

## Impact
- Affected specs: `schematic-rendering`, `python-bindings`, `circuit-ir`.
- Affected code: none.
