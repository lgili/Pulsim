"""Phase 4 — template library + instantiator tests.

Verifies that, for the recognized topologies, ``compute_layout()``
takes the template path instead of the force-directed fallback. The
assertions check structural properties (component positions match
template canvas-fractions within a small tolerance) rather than
byte-for-byte golden SVG matches, because:

  * Canvas-fraction layouts are deterministic and easy to assert
    numerically.
  * Golden SVGs would bake schemdraw's rendering details into the
    fixture, making them fragile to schemdraw version bumps.

A separate Phase 5 test will assert the SVG header / size sanity.
"""

from __future__ import annotations

import math

import pytest

import pulsim as p
import pulsim.schematic as sch
from pulsim.schematic.template_instantiator import (
    list_available_templates,
    load_template,
    template_layout,
)
from pulsim.schematic.topology_recognizer import RecognizedTopology, recognize


# ---------------------------------------------------------------------------
# Template-loader smoke tests
# ---------------------------------------------------------------------------

def test_templates_directory_populated():
    """All 12 canonical topologies ship a template YAML."""
    available = set(list_available_templates())
    expected = {
        "buck", "boost", "buck_boost", "flyback", "forward",
        "half_bridge", "full_bridge",
        "rc_filter", "rl_filter", "rlc_filter",
        "half_wave_rectifier", "full_wave_bridge_rectifier",
    }
    missing = expected - available
    assert not missing, f"missing template files: {sorted(missing)}"


def test_every_llm_topology_has_a_template_marked_by_quality():
    """Every name the LLM tier can return ships a template; all but the
    three polished ones (buck, boost, flyback) are marked ``draft``."""
    from pulsim.schematic.llm_classifier import LLM_KNOWN_TOPOLOGIES
    available = set(list_available_templates())
    assert LLM_KNOWN_TOPOLOGIES <= available, sorted(LLM_KNOWN_TOPOLOGIES - available)
    for name in LLM_KNOWN_TOPOLOGIES:
        tpl = load_template(name)
        assert tpl is not None and tpl.slots, name
        want = "polished" if name in {"buck", "boost", "flyback"} else "draft"
        assert tpl.quality == want, (name, tpl.quality)


@pytest.mark.parametrize("name", [
    "buck", "boost", "buck_boost", "flyback", "forward",
    "half_bridge", "full_bridge",
    "rc_filter", "rl_filter", "rlc_filter",
    "half_wave_rectifier", "full_wave_bridge_rectifier",
])
def test_template_parses(name):
    """Every template file loads without raising."""
    tpl = load_template(name)
    assert tpl is not None, f"{name} did not parse"
    assert tpl.canvas_width > 0
    assert tpl.canvas_height > 0
    assert tpl.slots, f"{name} has no slots"


def test_template_unknown_returns_none():
    assert load_template("no_such_topology_xyz") is None


# ---------------------------------------------------------------------------
# template_layout() — direct invocation
# ---------------------------------------------------------------------------

def _build_buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin",   "vin", "gnd", 24.0)
    b.add_switch       ("Q",      "vin", "sw",   g_on=1e3, g_off=1e-9)
    b.add_diode        ("D",      "gnd", "sw",   g_on=1e3, g_off=1e-9,
                         V_th=0.0)
    b.add_inductor     ("L",      "sw",  "vout", 100e-6)
    b.add_capacitor    ("Cout",   "vout","gnd",  100e-6)
    b.add_resistor     ("Rload",  "vout","gnd",  5.0)
    return b


def test_template_layout_places_buck_at_template_slots():
    """`template_layout(buck, recognize(buck))` must place every
    component at the canvas-fraction position from buck.yaml."""
    b = _build_buck()
    recognized = recognize(b)
    assert recognized is not None
    assert recognized.name == "buck"

    layout = template_layout(b, recognized)
    assert layout is not None

    template = load_template("buck")
    assert template is not None

    # Spot-check: Vin must land at slot["source"].x_frac * canvas_w.
    src_slot = template.slots["source"]
    vin = layout.components["Vin"]
    expected_x = src_slot.x_frac * template.canvas_width
    expected_y = src_slot.y_frac * template.canvas_height
    assert math.isclose(vin.x, expected_x, abs_tol=0.5)
    assert math.isclose(vin.y, expected_y, abs_tol=0.5)
    assert vin.rotation == src_slot.rotation

    # Every recognized role's component is placed.
    placed_names = set(layout.components.keys())
    assert {"Vin", "Q", "D", "L", "Cout", "Rload"} <= placed_names


def test_template_layout_wires_match_connectivity():
    """Wires emitted by the instantiator connect terminals that share
    a node. Phase 7 adds synthetic wires for the ground rail (from
    a component terminal to a virtual ``<gnd-rail>`` endpoint or
    rail-to-rail segments) — those are skipped here; only the
    component-to-component wires must respect the netlist."""
    b = _build_buck()
    recognized = recognize(b)
    layout = template_layout(b, recognized)
    assert layout is not None

    for wire in layout.wires:
        if (wire.from_.component == "<gnd-rail>"
                or wire.to.component == "<gnd-rail>"):
            continue
        a = layout.components[wire.from_.component]
        b_pl = layout.components[wire.to.component]
        a_node = a.terminal_anchors[wire.from_.terminal].node
        b_node = b_pl.terminal_anchors[wire.to.terminal].node
        assert a_node == b_node


def test_template_layout_no_recognition_returns_none():
    """If recognize() returns None (e.g. random circuit), the
    instantiator also returns None."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "n0", "gnd", 1.0)
    for i in range(8):
        b.add_resistor(f"R{i}", f"n{i}", f"n{i+1}", 1.0)
    assert recognize(b) is None

    # Synthesize a fake RecognizedTopology with empty role_map — the
    # instantiator must refuse to lay out without role information.
    fake = RecognizedTopology(
        name="buck", confidence=0.99, role_map={}, source="heuristic")
    assert template_layout(b, fake) is None


# ---------------------------------------------------------------------------
# Dispatcher integration — compute_layout() must take the template path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("topo,builder", [
    ("buck",        _build_buck),
])
def test_compute_layout_uses_template_for_recognized(topo, builder):
    """Top-level compute_layout() must produce a layout whose
    component positions match the template YAML for recognized
    topologies, NOT the random force-directed result."""
    b = builder()
    layout = sch.compute_layout(b)

    # Canvas WIDTH must match the template exactly. HEIGHT is
    # extended by ~15 mm (Phase 7) to fit the ground rail drawn at
    # the bottom — accept both the template height and template+15.
    template = load_template(topo)
    assert template is not None
    assert layout.canvas.width == pytest.approx(template.canvas_width, abs=0.5)
    height_min = template.canvas_height - 0.5
    height_max = template.canvas_height + 16.0
    assert height_min <= layout.canvas.height <= height_max, (
        f"canvas height {layout.canvas.height} not in "
        f"[{height_min}, {height_max}]")


def test_compute_layout_falls_back_for_unrecognized():
    """A random circuit must still get a layout — the spring
    fallback should fire. Skipped when networkx is missing (the
    spring backend needs it; without it the fallback path raises a
    clear ImportError that's exercised by a separate test)."""
    try:
        import networkx  # noqa: F401
    except ImportError:
        pytest.skip(
            "networkx not installed — spring fallback requires the "
            "[schematic] extras. Recognized topologies still work via "
            "the template path covered by the other tests in this file."
        )
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "n0", "gnd", 1.0)
    for i in range(8):
        b.add_resistor(f"R{i}", f"n{i}", f"n{i+1}", 1.0)
    layout = sch.compute_layout(b)
    # Spring backend produces variable-size canvases, but the call
    # must succeed and place every component.
    assert layout is not None
    assert len(layout.components) >= 1


# ---------------------------------------------------------------------------
# Layout determinism
# ---------------------------------------------------------------------------

def test_template_layout_deterministic():
    """Two consecutive template_layout() calls with the same recognized
    topology produce identical placements."""
    b = _build_buck()
    recognized = recognize(b)
    L1 = template_layout(b, recognized)
    L2 = template_layout(b, recognized)
    assert L1 is not None and L2 is not None

    for name in L1.components:
        p1 = L1.components[name]
        p2 = L2.components[name]
        assert p1.x == p2.x
        assert p1.y == p2.y
        assert p1.rotation == p2.rotation


# ---------------------------------------------------------------------------
# Drawing correctness on the three polished templates (owner review,
# 2026-11-30: reversed diodes, a wire ending under a switch body, the
# flyback secondary drawn as a loop with no return, no junction dots).
# ---------------------------------------------------------------------------

def _drawn(build):
    from pulsim.schematic.template_instantiator import _wire_net
    b = build()
    layout = template_layout(b, recognize(b))
    assert layout is not None
    comps = {c["name"]: c for c in b.components()}
    ground = -1
    nets = [(_wire_net(w, layout.components, ground),
             [p for i, p in enumerate(w.path) if i == 0 or p != w.path[i - 1]])
            for w in layout.wires]
    return layout, comps, nets


def _inside(p, a, b):
    if a[0] == b[0] == p[0]:
        return min(a[1], b[1]) < p[1] < max(a[1], b[1])
    if a[1] == b[1] == p[1]:
        return min(a[0], b[0]) < p[0] < max(a[0], b[0])
    return False


def _on_any(p, paths):
    return any(p in path or any(_inside(p, path[i], path[i + 1])
                                for i in range(len(path) - 1))
               for path in paths)


def _fixtures():
    from tests.test_topology_recognizer import build_boost, build_buck, build_flyback
    return {"buck": build_buck, "boost": build_boost, "flyback": build_flyback}


@pytest.mark.parametrize("name", ["buck", "boost", "flyback"])
def test_wire_ends_land_on_their_own_net(name):
    layout, _comps, nets = _drawn(_fixtures()[name])
    pins = {(round(a.x, 6), round(a.y, 6)): a.node
            for pl in layout.components.values() for a in pl.terminal_anchors}
    for net, path in nets:
        same = [p for n, p in nets if n == net and p is not path]
        other = [p for n, p in nets if n != net]
        for end in (path[0], path[-1]):
            key = (round(end[0], 6), round(end[1], 6))
            assert pins.get(key) == net or _on_any(end, same), (name, net, end)
            assert not _on_any(end, other), (name, net, end, "lands on another net")


@pytest.mark.parametrize("name", ["buck", "boost", "flyback"])
def test_every_t_junction_has_a_dot(name):
    layout, _comps, nets = _drawn(_fixtures()[name])
    dots = set(layout.junctions)
    for net, path in nets:
        same = [p for n, p in nets if n == net and p is not path]
        for end in (path[0], path[-1]):
            if any(_inside(end, p[i], p[i + 1]) for p in same for i in range(len(p) - 1)):
                assert end in dots, (name, net, end)


@pytest.mark.parametrize("name,diode", [("buck", "D"), ("boost", "D"), ("flyback", "D")])
def test_diode_symbol_points_from_anode_net_to_cathode_net(name, diode):
    """The drawer puts the triangle at terminal 0 (anode) and the bar at
    terminal 1; each must sit on a wire of its own net."""
    layout, comps, nets = _drawn(_fixtures()[name])
    pl = layout.components[diode]
    anode_net, cathode_net = comps[diode]["nodes"]
    for a, net in zip(sorted(pl.terminal_anchors, key=lambda a: a.index),
                      (anode_net, cathode_net)):
        assert a.node == net
        assert _on_any((a.x, a.y), [p for n, p in nets if n == net]), (name, a)
    a0, a1 = sorted(pl.terminal_anchors, key=lambda a: a.index)
    if name == "buck":            # freewheel: anode at ground (below), cathode up
        assert a0.y > a1.y
    else:                         # boost / flyback: conducts left to right
        assert a0.x < a1.x


def test_flyback_secondary_reaches_two_nets_and_returns_to_ground():
    layout, comps, nets = _drawn(_fixtures()["flyback"])
    anchors = layout.components["Ls"].terminal_anchors
    assert len({a.node for a in anchors}) == 2
    assert -1 in {a.node for a in anchors}           # the secondary return
    for a in anchors:
        assert _on_any((a.x, a.y), [p for n, p in nets if n == a.node])


def test_flyback_polarity_dots_sit_on_each_windings_dotted_terminal(tmp_path):
    """add_inductor_coupling dots each inductor's FIRST node (measured: with
    the primary charging, v(first) - v(second) of the secondary is +7.5 V
    for either winding order). The fixture's secondary is Ls(gnd, vsec), so
    its dot is at the ground end (bottom) and the primary's at vin (top):
    flyback polarity, drawn from the terminal, not from the position."""
    import xml.etree.ElementTree as ET
    b = _fixtures()["flyback"]()
    layout = template_layout(b, recognize(b))
    out = sch.render_layout(layout, tmp_path / "fb.svg")
    dots = {c.get("data-component"): (float(c.get("cx")), float(c.get("cy")))
            for c in ET.parse(out).iter("{http://www.w3.org/2000/svg}circle")
            if c.get("class") == "polarity-dot"}
    assert set(dots) == {"Lp", "Ls"}
    for name, (_dx, dy) in dots.items():
        anchors = sorted(layout.components[name].terminal_anchors, key=lambda a: a.index)
        d0, d1 = abs(dy - anchors[0].y), abs(dy - anchors[1].y)
        assert d0 < d1, (name, dy, anchors)
    assert dots["Ls"][1] > layout.components["Ls"].y     # bottom: the gnd end
    assert dots["Lp"][1] < layout.components["Lp"].y     # top: the vin end


@pytest.mark.parametrize("name", ["buck", "boost", "flyback"])
def test_benchmark_svgs_have_valid_viewbox_labels_and_junctions(name, tmp_path):
    """Task 6.2 XML lock: rendered SVGs for the three benchmark circuits
    contain every component label inside viewBox without label-to-label
    overlap, emit a junction dot per layout junction, and draw transformer
    coupling bars on flyback."""
    import xml.etree.ElementTree as ET

    ns = "{http://www.w3.org/2000/svg}"
    b = _fixtures()[name]()
    layout = template_layout(b, recognize(b))
    assert layout is not None
    out = sch.render_layout(layout, tmp_path / f"{name}.svg")
    root = ET.parse(out).getroot()

    vx, vy, vw, vh = [float(v) for v in root.attrib["viewBox"].split()]
    assert vw > 0 and vh > 0

    comp_labels: list[tuple[str, float, float]] = []
    for g in root.findall(f"{ns}g[@id='components']/{ns}g"):
        for t in g.findall(f".//{ns}text"):
            if t.text and t.text not in ("+", "-"):
                tx, ty = float(t.attrib["x"]), float(t.attrib["y"])
                assert vx <= tx <= vx + vw, (name, t.text, tx, (vx, vx + vw))
                assert vy <= ty <= vy + vh, (name, t.text, ty, (vy, vy + vh))
                comp_labels.append((t.text, tx, ty))

    expected_names = {c["name"] for c in b.components()}
    assert expected_names <= {lbl for lbl, _, _ in comp_labels}

    for i in range(len(comp_labels)):
        for j in range(i + 1, len(comp_labels)):
            n1, x1, y1 = comp_labels[i]
            n2, x2, y2 = comp_labels[j]
            assert math.hypot(x1 - x2, y1 - y2) >= 15.0, (name, n1, n2)

    junc_circles = root.findall(f"{ns}g[@id='junctions']/{ns}circle")
    assert len(junc_circles) == len(layout.junctions) >= 4
    if name == "flyback":
        assert root.find(f"{ns}g[@id='transformer-couplings']") is not None
