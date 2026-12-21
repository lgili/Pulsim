## 1. One loop-charge rule on the three engines
- [x] 1.1 Shared `loop_impulsive` + `loop_charges` (alone-at-terminal pass, then KCL peel) used
  by `pwl`, `trbdf2` and `dsed`; a switch between two other ON switches gets its charge
- [x] 1.2 A NaN charge in a record raises a `RuntimeWarning` naming the device and the instant
- [x] 1.3 A source keeps the 3.1.0 reading on every engine (no charge, no warning, no refusal)
- [x] 1.4 Tests: `python/tests/test_loop_charges_all_engines.py`

## 2. `trbdf2` starts
- [x] 2.1 A source across a capacitor at another voltage: row 0 becomes the start, with a
  `capacitor_loop` record at `t_start`; `on_impulse='error'` refuses as on `pwl` and `dsed`
- [x] 2.2 The projected start skips the start probe (it stored a row 208 V off on a midpoint
  held by 1 MΩ); it also applies when row 0 changes a diode's state
- [x] 2.3 An ideal diode closing a capacitor loop at `t_start` is recorded with its charge
- [x] 2.4 A source across a mismatched capacitor together with a diode loop at `t_start`
- [x] 2.5 Tests: `test_trbdf2_source_across_capacitor_start.py`,
  `test_trbdf2_diode_loop_at_start.py`
- [ ] 2.6 A start with a gated ideal switch that also carries start charge next to a source
  across a mismatched capacitor: the share is still refused, the charge lands on the first step
- [ ] 2.7 A projected start gets the initial-derivative refresh a zero declared start gets
  (RL branch: first step 5.8e-11 s against 2e-8 s; integrals already agree)

## 3. Still open, documented in `docs/known-limitations.md`
- [x] 3.1 Count the charge a source delivers in zero time, on the three engines, and let
  `v(node)*i(V)` through where the node voltage cannot jump (wave 15: 10 V onto 1 µF reads
  −1.005e-5 C on all three, was −5.0e-8; held = a chain of DC sources; pulse/PWM edges and any
  node that can jump refuse; open: pwl's start leaves a share charged straight from the source
  off V when a diode loop shares another capacitor, strict xfail
  `test_pwl_books_the_source_share_at_start`)
- [x] 3.2 `trbdf2`: a pulse or PWM source edge across a capacitor after the start (0 → 10 V at
  1 µs into 1 µF ‖ 1 kΩ reads −1.018e-5 C against −4.0e-8 C on `pwl`; `dsed` refuses): now
  −4.0000005e-8 C, recorded at the edge; `test_trbdf2_source_edge_across_capacitor.py`. Left:
  an edge an ideal ON switch or diode would carry, and sensitivity runs
- [ ] 3.3 `trbdf2` sensitivity runs from such a start (−1.1005e-4 C against −5.0e-8 C)
- [ ] 3.4 `pwl` / `dsed`: two diodes into one shared capacitor (`pwl` books 6.67e-6 C on one
  and none on the other; `dsed` refuses; `trbdf2` books 6.0e-6 and 2.0e-6 C)
- [x] 3.5 `dsed` fast-mode collapse records carry no charges (2026-12-16: `record_event_projection`
  fills them with `loop_charges_` over the whole event; ∫i(S) -5.99e-9 -> 5.987013e-6 C against
  KCL 5.987013e-6 C; `test_dsed_fast_mode_charges.py`)
- [ ] 3.6 `trbdf2`: a diode bridge with its capacitor declared at the source voltage re-enters
  a diode at 1.6 ns as a 153 A row (−1.632e-6 C against −5.0e-8 C; same on 3.1.0)

## 4. Verification
- [x] 4.1 Two fresh-context reviews (probes in `review_2026-12-10e`, `review_2026-12-10f`
  outside the repository); their findings are tasks 2.2, 2.4, 2.7, 3.2, 3.4, 3.6
- [ ] 4.2 A CI run on Linux and Windows (the branch has run on macOS only)
- [ ] 4.3 Per landed item: ctest, full pytest, fuzz seeds 0..60, benchmark hashes, ruff,
  `DO_NOT_TRACK=1 openspec validate --all --strict`
