# Add a centre-aligned (triangle) carrier to the SPWM helpers

## Why
`make_spwm_pair_fn` and `make_three_phase_spwm_fn` modulate a sawtooth (trailing edge;
the outgoing switch turns off `dead_time` early). The carrier, not the dead-time
placement, decides a VSI's low/high freewheel-diode split: 1.083 with the sawtooth, 1.000
with a centre-aligned triangle (review 2026-12-11r M3, confirmed here on both engines). Most
hardware SPWM modulators are centre-aligned, and the helpers offered no way to model one.

## What Changes
- Both helpers take `carrier="sawtooth"` (default, unchanged bit for bit) or
  `carrier="triangle"`: HS nominally on for |u - 1/2| < duty/2, the dead time carved half
  each side of both edges. An unknown name is refused with a ValueError.
- `next_edge_after` reports the triangle's four crossings per period, bisected to the
  last representable times: the state never reads the old side at a reported edge (0 of
  9519 edges over five carrier/modulation sets) and flips at most 29 ulp before it (the
  safe side: an engine that samples the reported edge sees the new state).
- C++: `pulsim::sources::Carrier { Sawtooth, Triangle }` as the last parameter.
- Docs, stubs and the `add_three_phase_vsi` docstring describe the choice. There is no
  YAML/netlist surface for these helpers in the core.

## Impact
- Affected specs: pulsim-v2-source-helpers
- Affected code: `core/include/pulsim/sources/{pwm_leg,spwm_pair_fn,three_phase_spwm_fn}.hpp`,
  `python/bindings.cpp`, `python/pulsim/_pulsim.pyi`
