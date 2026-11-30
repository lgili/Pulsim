# Decisions — add-adaptive-runge-kutta-solvers

## 1. Archived without applying the spec delta (2026-11-30)

Decided by the project owner's delegate on 2026-11-30. The change is archived with
`openspec archive add-adaptive-runge-kutta-solvers --skip-specs --yes`: its delta
(`specs/transient-timestep/spec.md`: "Integrator Selection Enum", "Dormand-Prince 5(4) Integrator",
"Radau IIA(3) Implicit Integrator") describes in-kernel integrators that this change's own
`tasks.md` Resolution (2026-11-23) says were never built — groups 1, 4, 5.2, 2.3 / 3.3 and 6 are
closed as superseded. The kernel's high-order stiff method is ESDIRK4(3) on the unified stepper
(`add-high-order-stiff-integrator`), and `refactor-unified-transient-stepper` 0.3 / 11.2 deprecates
and then deletes the Python DOPRI5 / Radau path. Writing the delta into `openspec/specs/` would
record as shipped requirements a surface that does not exist and is being retired.
