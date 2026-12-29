"""The pulsim exception hierarchy (add-kernel-simulation-object, design D5).

Every error pulsim raises on purpose is a :class:`PulsimError`, and each
keeps the standard base its raise sites used before, so an existing
``except ValueError`` / ``except RuntimeError`` / ``except KeyError`` still
catches it:

=========================  ==================================================
class                      bases
=========================  ==================================================
``PulsimError``            ``Exception``
``NetlistError``           ``PulsimError``, ``ValueError`` (``.device``, ``.node``)
``OptionsError``           ``PulsimError``, ``ValueError`` (``.option``)
``UnsupportedError``       ``PulsimError``, ``ValueError`` (``.engine``, ``.feature``,
                           ``.device``, ``.kind``)
``ConvergenceError``       ``PulsimError``, ``RuntimeError``
``SimulationAborted``      ``ConvergenceError`` (``.partial``, ``.t_failed``)
``SingularError``          ``SimulationAborted`` (a singular matrix)
``Cancelled``              ``PulsimError``, ``RuntimeError``
``NameNotFoundError``      ``PulsimError``, ``KeyError``
``InternalError``          ``PulsimError``, ``RuntimeError`` (a pulsim bug)
``NonFiniteControlError``  ``PulsimError``, ``ValueError`` (``.channel``, ``.block``,
                           ``.t``, ``.value``, ``.detail``: a NaN / inf control value)
=========================  ==================================================

The kernel's classes are created by the extension (its exception
translators name them at throw time); this module is their one Python
home, and ``pulsim.<Class>`` is the same object. ``NameNotFoundError`` keeps
``KeyError`` and does not take ``NetlistError``'s ``ValueError``: a name
lookup caught by an ``except ValueError`` fallback would be swallowed
(DECISIONS 28).
"""

from __future__ import annotations

from ._builder_ergonomics import Cancelled
from ._pulsim import (  # type: ignore[import-not-found]
    ConvergenceError,
    InternalError,
    NetlistError,
    NewtonRoundoffBudgetExceeded,
    NonFiniteControlError,
    OptionsError,
    PulsimError,
    SimulationAborted,
    SingularError,
    UnsupportedError,
)

__all__ = [
    "PulsimError", "NetlistError", "OptionsError", "UnsupportedError",
    "ConvergenceError", "SimulationAborted", "SingularError",
    "NewtonRoundoffBudgetExceeded", "Cancelled", "NameNotFoundError",
    "InternalError", "NonFiniteControlError", "options_error", "netlist_error",
]


class NameNotFoundError(KeyError, PulsimError):
    """Raised by :meth:`SimulationResult.v` / `.i` / `.power` and the
    :class:`CircuitBuilder` lookup helpers when a requested name
    isn't registered. Carries ``name``, ``kind`` (one of
    ``"node"``, ``"branch"``, ``"switch"``), and up to three
    fuzzy-matched ``suggestions`` so the caller can hint at a
    likely typo.

    Subclasses :class:`KeyError` so existing
    ``try: result.v(name) except KeyError`` patterns keep
    working.
    """

    __slots__ = ("name", "kind", "suggestions")

    def __init__(
        self,
        name: str,
        kind: str,
        suggestions: "list[str] | None" = None,
    ) -> None:
        self.name = name
        self.kind = kind
        self.suggestions = list(suggestions or [])
        hint = (
            f" Did you mean {self.suggestions}?"
            if self.suggestions else ""
        )
        super().__init__(
            f"{kind} {name!r} is not registered.{hint}"
        )


NameNotFoundError.__module__ = "pulsim"   # its public name, as before


class _SwitchNotFound(NameNotFoundError, IndexError):
    """switch_index_of raised a bare IndexError: callers catching it keep working."""

    __slots__ = ()

    def __reduce__(self):   # (the class carries NameNotFoundError's public name)
        return _switch_not_found_from, (self.name, self.kind, self.suggestions, self.args)


def _switch_not_found_from(name, kind, suggestions, args):
    err = _SwitchNotFound(name, kind, suggestions)
    err.args = args
    return err


_SwitchNotFound.__name__ = _SwitchNotFound.__qualname__ = "NameNotFoundError"
_SwitchNotFound.__module__ = "pulsim"


def switch_not_found(builder, name: str, detail: str) -> NameNotFoundError:
    """Build (not raise) the error of ``builder.switch_index_of(name)``: the name is
    not registered, or is no switching device (``detail`` is the kernel's sentence)."""
    import difflib
    devs = list(builder.devices())
    names = [d.name for d in devs]
    switches = [d.name for d in devs if str(d.kind).lower() == "switch"]
    err = _SwitchNotFound(name, "switch", difflib.get_close_matches(name, switches, n=3, cutoff=0.6))
    if name in names:
        err.args = (f"{detail}; switch_index_of takes a switch, diode or transistor name. "
                    f"Switching devices: {switches}",)
    return err


def options_error(option: str, message: str) -> OptionsError:
    """Build (not raise) an :class:`OptionsError` naming ``option``."""
    err = OptionsError(message)
    err.option = option
    return err


def netlist_error(message: str, *, device: str = "",
                  node: str = "") -> NetlistError:
    """Build (not raise) a :class:`NetlistError` naming the device / node."""
    err = NetlistError(message)
    err.device, err.node = device, node
    return err
