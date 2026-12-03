"""Regression coverage for ``add-python-builder-ergonomics`` (v1.5).

Covers:

* Initial conditions on capacitors / inductors via
  ``set_initial`` + auto-population in ``simulate``.
* GUI-style human aliases via ``set_alias`` + transparent
  resolution through ``result.v`` / ``.i``.
* The ``Cancelled`` exception type.

The full proposal also asks for kernel-deep ``should_continue``
cancellation on ``compute_dc_op`` / ``run_ac_sweep`` /
``compute_temperature`` — that requires C++ changes (tasks 3.1-3.4)
and is out of scope for the Python-side v1 of this PR. The
:class:`Cancelled` exception is shipped here so callers can
already wrap their own polling loops over those analyses.
"""
from __future__ import annotations

import numpy as np
import pytest

import pulsim as ps


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------
class TestInitialConditions:
    def test_inductor_i0_via_set_initial(self):
        # An ideal LR circuit with V=0 and i_L(0)=0.5 A should
        # decay i_L(t) = i_L(0)·exp(-R·t/L). Pick R=1 Ω, L=1 mH so
        # τ = 1 ms. At t=0 we expect 0.5 A.
        b = ps.CircuitBuilder()
        b.add_voltage_source("V1", "a", "gnd", 0.0)
        b.add_inductor("L1", "a", "b", 1e-3)
        b.add_resistor("R1", "b", "gnd", 1.0)
        b.set_initial("L1", 0.5)
        # IC reflects in the synthesised state vector. Layout
        # is [v_nodes..., i_sources..., i_inductors...].
        x0 = b.initial_state()
        assert any(abs(v - 0.5) < 1e-12 for v in x0), (
            f"expected 0.5 somewhere in initial_state, got {list(x0)}")

        res = ps.simulate(b, t_end=5e-3, dt=1e-5)
        # First sample of L1 current ≈ 0.5 A (within 1 mA).
        i0_actual = res.i("L1")[0]
        assert abs(i0_actual - 0.5) < 1e-3, (
            f"i_L(0) = {i0_actual:.6f} A, expected ≈ 0.5 A")

    def test_set_initial_unknown_device(self):
        b = ps.CircuitBuilder()
        b.add_resistor("R1", "a", "gnd", 1.0)
        # C++ binding raises IndexError (out_of_range translation).
        with pytest.raises((IndexError, KeyError), match="X1"):
            b.set_initial("X1", 0.5)

    def test_set_initial_refuses_a_device_it_cannot_place(self):
        # initial_state() has no slot for these: the value used to be
        # recorded and then dropped without a word.
        b = ps.CircuitBuilder()
        b.add_saturable_permeance("Pc", "m1", "gnd", area=1e-4,
                                  length=0.05, mu_r=2000.0, B_sat=0.3)
        b.add_resistor("R1", "a", "gnd", 1.0)
        for name in ("Pc", "R1"):
            with pytest.raises(ValueError, match=name):
                b.set_initial(name, 1.0)
        b.add_permeance("Pg", "m1", "gnd", 1e-6)   # a linear one is a capacitor
        b.set_initial("Pg", 2.0)

    def test_explicit_initial_state_wins(self):
        # Spec scenario: "Explicit initial_state wins over builder ICs"
        # — passing initial_state=zeros should override the recorded IC.
        b = ps.CircuitBuilder()
        b.add_voltage_source("V1", "a", "gnd", 0.0)
        b.add_inductor("L1", "a", "b", 1e-3)
        b.add_resistor("R1", "b", "gnd", 1.0)
        b.set_initial("L1", 0.5)
        x0 = np.zeros(b.initial_state().shape)
        res = ps.simulate(b, t_end=1e-3, dt=1e-5, initial_state=x0)
        assert abs(res.i("L1")[0]) < 1e-9, (
            "explicit initial_state=zeros should override the IC")

    def test_initial_state_zero_when_no_ic(self):
        b = ps.CircuitBuilder()
        b.add_resistor("R1", "a", "gnd", 1.0)
        b.add_capacitor("C1", "a", "gnd", 1e-6)
        x0 = b.initial_state()
        # All zeros (no ICs set).
        assert np.allclose(x0, 0.0)

    @staticmethod
    def _divider(ct=None, cb=400.0):
        # 400 V across C_top in series with C_bot, a 1 MOhm leak on the midpoint a
        b = ps.CircuitBuilder()
        b.add_voltage_source("V1", "vin", "gnd", 400.0)
        b.add_capacitor("Ct", "vin", "a", 200e-12, c0=ct)
        b.add_capacitor("Cb", "a", "gnd", 200e-12, c0=cb)
        b.add_resistor("R", "a", "gnd", 1e6)
        return b

    def test_a_dc_source_places_its_node_next_to_the_declared_caps(self):
        # The bus node used to start at 0 V (only nodes a declared capacitor
        # reaches were placed), so the undeclared C_top started at -400 V.
        assert list(self._divider().initial_state()) == [400.0, 400.0, 0.0]
        # a start the declarations already make consistent is placed as before
        assert list(self._divider(ct=200.0, cb=200.0).initial_state()) == [400.0, 200.0, 0.0]
        # ... a floating one too: its root stays the capacitor's (review probe:
        # the source's own flags moved it to [x, y] = [0, 10])
        b = ps.CircuitBuilder()
        b.add_capacitor("C", "x", "y", 1e-6, c0=-10.0)
        b.add_voltage_source("V", "y", "x", 10.0)
        b.add_resistor("R", "y", "gnd", 1e3)
        assert list(b.initial_state())[:2] == [-10.0, 0.0]

    def test_declarations_the_source_contradicts_keep_their_placement(self):
        # C_top 100 V + C_bot 100 V cannot sum to the 400 V source: the source
        # is left out and the first step shares its jump by charge (as before).
        assert list(self._divider(ct=100.0, cb=100.0).initial_state()) == [200.0, 100.0, 0.0]
        # all declared values zero: the zero start, as before
        assert list(self._divider(ct=0.0, cb=None).initial_state()) == [0.0, 0.0, 0.0]

    @pytest.mark.parametrize("engine", ["pwl", "trbdf2", "dsed"])
    def test_an_undeclared_cap_across_a_source_starts_free(self, engine):
        # Before: the first step forced vin to 400 V and charge on a put the
        # midpoint at 400 + 400/2 = 600 V on pwl and trbdf2 (dsed 400 V). Now
        # 400 V less the 1 MOhm leak, 0.4 mA for 1 ns into 400 pF = 1e-3 V;
        # bound 1 V, a miss is 200 V.
        res = ps.simulate(self._divider(), t_end=1e-9, dt=1e-13, engine=engine)
        va = np.asarray(res.v("a"))
        assert len(va) > 2 and np.max(np.abs(va - 400.0)) < 1.0, float(np.max(va))
        assert abs(float(res.v("vin")[0]) - 400.0) < 1e-9


# ---------------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------------
class TestAliases:
    def test_alias_resolves_through_result_v(self):
        # Spec scenario: "Alias resolves through node_id_of" — we
        # check via the result-level accessor.
        b = ps.CircuitBuilder()
        b.add_voltage_source("V1", "node_42", "gnd", 12.0)
        b.add_resistor("R1", "node_42", "gnd", 1.0)
        b.set_alias("vin", node="node_42")

        res = ps.simulate(b, t_end=1e-3, dt=1e-5)
        # Both names yield the same trace.
        np.testing.assert_array_equal(res.v("vin"), res.v("node_42"))

    def test_alias_dict_round_trip(self):
        b = ps.CircuitBuilder()
        b.add_voltage_source("V1", "node_42", "gnd", 12.0)
        b.add_resistor("R1", "node_42", "gnd", 1.0)
        b.set_alias("vin", node="node_42")
        b.set_alias("ground_clone", node="gnd")
        aliases = b.aliases()
        assert aliases == {
            "vin": ("node", "node_42"),
            "ground_clone": ("node", "gnd"),
        }

    def test_alias_yaml_round_trip(self):
        """docs/helpers.md §5.3: the GUI saves the circuit as YAML and gets
        its labels back on load (add-python-builder-ergonomics 5.2)."""
        b = ps.CircuitBuilder()
        b.add_voltage_source("V1", "net_42", "gnd", 12.0)
        b.add_resistor("R1", "net_42", "gnd", 1.0)
        b.set_alias("vin", node="net_42")
        c = ps.Circuit.from_yaml(b.build().to_yaml())
        assert c.aliases() == {"vin": ("node", "net_42")}
        res = ps.simulate(c, t_end=1e-4, dt=1e-5)
        np.testing.assert_array_equal(res.v("vin"), res.v("net_42"))
        assert res.v("vin")[-1] == 12.0

    def test_alias_both_node_and_branch_rejected(self):
        b = ps.CircuitBuilder()
        b.add_resistor("R1", "a", "gnd", 1.0)
        with pytest.raises(ValueError, match="exactly one"):
            b.set_alias("x", node="a", branch="R1")

    def test_alias_neither_rejected(self):
        b = ps.CircuitBuilder()
        b.add_resistor("R1", "a", "gnd", 1.0)
        with pytest.raises(ValueError, match="exactly one"):
            b.set_alias("x")

    def test_alias_collision_with_canonical_node_rejected(self):
        b = ps.CircuitBuilder()
        b.add_voltage_source("V1", "vout", "gnd", 12.0)
        b.add_resistor("R1", "vout", "gnd", 1.0)
        with pytest.raises(ValueError, match="canonical"):
            b.set_alias("vout", node="gnd")

    def test_alias_empty_string_rejected(self):
        b = ps.CircuitBuilder()
        b.add_resistor("R1", "a", "gnd", 1.0)
        with pytest.raises(ValueError):
            b.set_alias("", node="a")
        with pytest.raises(ValueError):
            b.set_alias("x", node="")


# ---------------------------------------------------------------------------
# Cancelled exception
# ---------------------------------------------------------------------------
class TestCancelled:
    def test_cancelled_attributes(self):
        exc = ps.Cancelled("compute_dc_op", point_index=3)
        assert exc.where == "compute_dc_op"
        assert exc.point_index == 3
        assert "compute_dc_op" in str(exc)
        assert "3" in str(exc)

    def test_cancelled_is_runtime_error(self):
        # Existing `except RuntimeError:` catches keep working.
        try:
            raise ps.Cancelled("test")
        except RuntimeError:
            pass  # expected
        else:
            pytest.fail("Cancelled must be a RuntimeError subclass")
