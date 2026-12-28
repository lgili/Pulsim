# Node domains

Pulsim solves electrical, thermal and mechanical networks in one MNA
system. A thermal node is a "voltage" in °C, a heat flow a "current" in
W; a shaft speed is a "voltage" in rad/s, a torque a "current" in N·m.
The numbers never change with the domain. The tag on a node says what
the number means, so that the circuit can refuse a wrong connection
and report the right unit.

## Declaring a domain

```python
b = pulsim.CircuitBuilder()
b.node("tj", "thermal")        # "electrical" (default), "thermal", "mechanical"
b.add_current_source("P", "tj", "gnd", 10.0)    # 10 W into the junction (a source drives OUT of its first node)
b.add_resistor("Rjc", "tj", "ta", 0.5)          # 0.5 K/W
c = b.build()
c.node_domain("tj"), c.unit_of("tj")            # ("thermal", "degC")
```

YAML takes the same tag in `nodes:`:

```yaml
circuit:
  nodes: [a, {name: tj, domain: thermal}]
```

- A node never declared takes its domain from a typed pin (a PMSM's
  `omega_node` is mechanical in `rad/s`, its `theta_node` mechanical in
  `rad`) or from the nodes a domain-generic device joins it to: a
  resistor from a thermal junction to a new case node makes the case
  thermal. A node nothing reaches is electrical.
- Ground is the reference of every domain and takes no tag.
- `magnetic` is reserved (`add-permeance-magnetic-domain`) and refused.
- A node declared twice with two domains is refused.
- `add_foster_network`, `add_cauer_thermal_network` and
  `add_shared_heatsink` tag the nodes they create as thermal.

## What the tag checks

At `build()`, every device is checked against its nodes:

- Semiconductors (switch, diode, MOSFET, IGBT, Shockley and Lauritzen
  diodes), the saturable inductor, the nonlinear capacitor and a PMSM's
  phases are electrical only. A thermal node on a diode pin is refused:
  `device "D1": pin from (electrical) is connected to node "tj", which
  is thermal (declared)`.
- Every other device is domain-generic: a resistor, capacitor, source
  or controlled source works in any domain. Its pins come in pairs
  (`from`/`to`, then each control pair), and the two pins of one pair
  must share a domain. A VCVS sensing a temperature and driving an
  electrical node is legal; a resistor from a thermal node to a node a
  diode or switch makes electrical is refused.

The preflight labels each finding with the domain of its subnet. A
floating thermal network (no path to ambient) reads
`thermal-domain: ...` and carries `finding.domain == "thermal"`.

## What the tag does not change

- Simulation results: a tagged circuit and its untagged twin give the
  same samples, bit for bit.
- Hashes of an untagged circuit. A non-electrical tag is structure, so
  it changes `structure_hash` (and `value_hash`, which folds the
  structure in).
- Result traces keep their names and their numbers; the unit is read
  from the circuit when asked (below).

## Units on results

`res.unit(probe)` gives the unit of any reading, the same on every engine:

| Probe | Unit |
|---|---|
| `v(node)`, `v(a,b)`, a bare node name, a state name (`"V(out)"`) | the node's across unit: `V`, `degC`, `rad/s`, `rad`, `A` (magnetic MMF) |
| `i(dev)`, `i(dev.to)`, a bare device name | its domain's through unit: `A`, `W` (heat flow), `N·m`, `V` (magnetic flux rate) |
| `p(dev)`, `dev.power` | `W` |
| `sw.on` | `1` |

`v(a,b)` across two domains (or two units, a PMSM's speed and angle) and an
expression of several readings (`"v(a)*i(L1)"`) raise `ValueError` naming
them: products of units are not computed. An integral's unit is the unit
times `s`. `res.state_units` lists one unit per column of `res.states`;
`pulsim.scope` labels its axes from it. `device_loss_summary` entries carry
a `units` map (`W`, `J`, `A`, `C`, `V`, `s`, `Hz`, `T`, `Ohm`, `1` for counts
and fractions; a resistor in a thermal network reads `W` for its "current" and
`degC*W` for its "power"), and `commutation_events` / `reinit_records` members a
`units` map (a reinit record's `lambda_` is `V*s` on a cut set, `C` on a
capacitor loop). Reading a unit changes no number.
