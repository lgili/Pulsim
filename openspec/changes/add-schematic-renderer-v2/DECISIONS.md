# Decisions — add-schematic-renderer-v2

1. **Tasks 4.6 / 4.7 (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** No golden SVG fixtures, by
   design: `python/tests/test_template_layouts.py` asserts the templates'
   canvas-fraction positions (its docstring: golden SVGs would bake
   schemdraw's rendering details into the fixture). 4.6 struck; 4.7
   closed as superseded (the file exists and passes, 20 tests).
2. **Tasks 1.10 / 6.1 / 6.2 (2026-12-05, owner-delegate close-out).**
   - `CircuitBuilder.set_position(name, layer=None, slot=None, x=None, y=None)`
     and `PositionHint` added in C++ + `bindings.cpp` + `_pulsim.pyi` (plus
     YAML `position:` loading in `loader.hpp`), and `templates.py`'s legacy
     half-bridge recognizer extended to 2-terminal switches (`switch`,
     `vcswitch`), eliminating the 6 avoidable skips in
     `test_schematic_native_backend.py`.
   - `svg_renderer.render_png` adds `rsvg-convert` fallback and `render.py`
     falls back to `schemdraw` native PNG when neither `cairosvg` nor
     `rsvg-convert` can run, eliminating the 2 PNG skips in
     `test_schematic_render.py`. Remaining skips are strictly absent
     external optional packages (`elkjs` Node CLI, `netlistsvg` CLI, and
     gated `PULSIM_LLM_REAL_API=1`).
   - Owner-delegate visual & programmatic SVG XML sign-off for `buck`,
     `boost`, and `flyback` (`/tmp/schematic_verify/{buck,boost,flyback}.svg`):
     all component labels sit inside `viewBox` without overlap (min
     label-center separation >= 22 mm), every wire endpoint touches its net
     pin, every T-junction has a dot (4 per circuit), diodes orient
     anode->cathode matching connectivity, and `flyback` secondary returns
     to ground with coupling bars and pin-0 polarity dots; locked in
     `test_template_layouts.py::test_benchmark_svgs_have_valid_viewbox_labels_and_junctions`.
