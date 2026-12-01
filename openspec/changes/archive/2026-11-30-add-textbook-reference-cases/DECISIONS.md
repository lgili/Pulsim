# Decisions — add-textbook-reference-cases

1. **Task 5.1 struck (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** No dashboard exists on 2.0
   and none is built.

## 2026-11-30 (after archiving; base spec `openspec/specs/benchmark-suite` edited directly)

- **"Published-Values Validation Type" says what the runner enforces.**
  Its scenario showed bare numbers (`v_out: 12.0`), which
  `validate_published` refuses (a TypeError, reported as "published
  validation error"); each value needs `metric`, `observable` and
  `value`, and the case a `source`. The requirement now lists that, the
  scenario quotes the shipped `textbook_erickson_buck_ccm_r5` keys, and a
  new scenario covers the refusal (bare value: `test_published_validation_checks_each_declared_value`).
- **"Textbook Citation Inline Documentation" no longer asks for section
  and equation numbers.** The shipped published case cites authors,
  title, edition, year and chapter and writes the formulas out with the
  numbers substituted; its own comments say the book prints the
  formulas, not this point, and give no section. No reference could be
  added with certainty from the file, so the requirement was amended
  (as `docs/TEXTBOOK_BENCHES.md` rule 1 already says): a section,
  equation or figure number only when checked in the book. None was
  invented.
