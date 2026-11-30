# Decisions — add-schematic-renderer-v2

1. **Tasks 4.6 / 4.7 (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** No golden SVG fixtures, by
   design: `python/tests/test_template_layouts.py` asserts the templates'
   canvas-fraction positions (its docstring: golden SVGs would bake
   schemdraw's rendering details into the fixture). 4.6 struck; 4.7
   closed as superseded (the file exists and passes, 20 tests).
