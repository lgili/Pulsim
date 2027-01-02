"""Declared nominal values for the readers (add-variable-nominal-and-units 7.1).

A reader's absolute band (1 mV, 1 pA) is "per unit of nominal" on a circuit that declares
nominals. The lookup lowers the builder's tables, so a reader calls it only where a verdict
depends on it (never on the path of a run without a finding)."""
from __future__ import annotations


def node_nominal(builder, *nodes: int) -> float:
    """The largest nominal, declared or derived, among the node ids ``nodes`` (ground and
    unknown ids are skipped); 1.0 when the circuit declares none."""
    try:
        nu = builder.build().nominal_tables()[0]
    except (AttributeError, ValueError, RuntimeError):   # no builder, or one that does not lower
        return 1.0
    return max((nu[i] for i in nodes if 0 <= i < len(nu)), default=1.0) if nu else 1.0
