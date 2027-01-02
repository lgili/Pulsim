## MODIFIED Requirements

### Requirement: Topology Templates
The schematic module SHALL ship with one template per recognized
topology under `python/pulsim/schematic/templates/<name>.yaml`. The
templates for `buck`, `boost`, and `flyback` SHALL be visually polished
and tested by their layout positions (`python/tests/test_template_layouts.py`);
they are not compared against golden SVG files, which would fix the
drawing library's rendering details into a fixture.

#### Scenario: Template instantiation places components by role
- **WHEN** `compute_layout()` is called on a buck circuit
- **AND** the recognizer returns `topology="buck"` with a complete
  `role_map`
- **THEN** the resulting `SchematicLayout` places the source on the
  WEST edge, the switch on the NORTH edge, the freewheel diode on
  the SOUTH edge below the switch, the inductor on the EAST of the
  switch, the output capacitor on the EAST edge, and the load resistor
  to the EAST of the output capacitor

#### Scenario: Buck template positions asserted
- **WHEN** the template layout of a buck circuit is computed twice
- **THEN** each component sits at its template slot's canvas-fraction
  position
- **AND** the wires match the circuit's connectivity
- **AND** the two layouts are identical

#### Scenario: Unrecognized components inside a recognized topology
- **WHEN** a buck circuit also contains an unidentified snubber RC
  pair
- **AND** the recognizer returns `topology="buck"` with a `role_map`
  covering only the main components
- **THEN** the main components are placed via the template
- **AND** the snubber components are placed via force-directed layout
  inside the canvas region not occupied by template slots

#### Scenario: No template, no recognition — force-directed fallback
- **WHEN** the circuit fails both recognizer tiers (none of the 17
  topologies match)
- **THEN** the renderer uses the V1 force-directed layout with
  electrical priors (ground south, sources west)
- **AND** the resulting layout still respects ground-anchoring,
  source-edge, and determinism guarantees from the V1 spec
