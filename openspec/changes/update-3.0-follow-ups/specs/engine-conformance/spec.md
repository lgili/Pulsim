## ADDED Requirements

### Requirement: No Release Finding Stays Parked Without A Decision
A release finding pinned by an expected-failure mark in `python/tests` SHALL either pass with
its mark removed, or be accepted by the owner, with the acceptance recorded as a
`docs/known-limitations.md` row carrying its numbers and named in the mark's reason. Every
finding id named in a mark's reason SHALL appear in exactly one current list of open findings.

#### Scenario: A parked finding is closed or accepted
- **GIVEN** a strict expected failure whose reason names a release finding (for example F-5-4)
- **WHEN** the 3.0.x patch release is prepared
- **THEN** the test passes without the mark, or the mark's reason names a known-limitations row
  that states the finding's numbers and the owner's acceptance

#### Scenario: The finding index is current
- **WHEN** the expected-failure reasons in `python/tests` are scanned for finding ids
- **THEN** each id appears in exactly one current list, and no listed id has lost its mark
