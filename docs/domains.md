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
| `v(node)`, `v(a,b)`, a bare node name, a state name (`"V(out)"`) | the node's across unit: `V`, `degC`, `rad/s`, `rad`, `A` (magnetic MMF), `V*s` (an induction machine's rotor flux nodes) |
| `i(dev)`, `i(dev.to)`, a bare device name | the through unit that goes with the node's: `A`, `W` (heat flow), `N·m`, `V` (magnetic flux rate, or dψ/dt into a 1 F flux capacitor), `rad/s` (into an angle capacitor) |
| `p(dev)` | `W` for a power pair (`V`·`A`, MMF·flux rate, speed·torque); the product otherwise (a thermal element's ΔT·Q reads `degC*W`: it is not a power) |
| `dev.power` | `W`, only for an external device added with `record=True` (others are refused, as `res[...]` refuses them) |
| `sw.on` | `1` |

`?` marks a unit the circuit does not establish (an external device's
internal unknowns, a device between two nodes of different units, a node a
generic network joins to two stated units); `pulsim.scope` then prints no
unit. A stated unit (a machine's speed / angle pin) spreads along generic
devices to the nodes nothing else decides, as the domain does: a spring and a
second inertia on a DC machine's shaft read `rad/s` and `N·m`. A bare name that is
both a node and a device raises `ValueError` (`res[...]` reads no bare names
at all). A DC machine's speed and angle nodes read `rad/s` and `rad` from the
helper's record; a node of plain primitives reads electrical units unless it
is declared (see known limitations). The spread stops at a two-port: a
second shaft behind an ideal transformer or gyrator (a gearbox) reads `V` /
`A` / `W` unless its node is declared mechanical. A switch pin on a
mechanical node is refused, so the far side of a clutch built from an ideal
switch cannot be declared: it reads electrical units.

`v(a,b)` across two domains (or two units, a PMSM's speed and angle) and an
expression (`"v(a)*i(L1)"`, `"v(a)/2"`) raise `ValueError` naming them:
products of units are not computed. An integral's unit is the unit
times `s`. `res.state_units` lists one unit per column of `res.states`;
`pulsim.scope` labels its axes from it. `device_loss_summary` entries carry
a `units` map (`W`, `J`, `A`, `C`, `V`, `s`, `Hz`, `T`, `Ohm`, `1` for counts
and fractions; a resistor in a thermal network reads `W` for its "current" and
`degC*W` for its "power"; a magnetic resistance `A/V`, `W`, `J`; a DC
machine's friction resistor `N·m`, `W`), and `commutation_events` / `reinit_records` members a
`units` map. A reinit record does not see its circuit: its `units` give
`J` for `dW` and `energies` (`record_units` reads `degC*J` in a thermal
network) and `?` for
`charges`, `areas` and `lambda_`, and
`res.record_units(rec)` names them from the domains of its devices and
nodes (`C` and `V*s` on an electrical loop or cut, `N·m·s` and `rad` on a
machine shaft, `?` where its devices read two units, as a clutch's two
sides do). Units are computed on the first query and cached with the run;
`simulate()` computes none. Reading a unit changes no number.

## Declaring nominal values

`builder.set_nominal(name, value)` declares the magnitude of one unknown, in
its unit: a node (`"out"` or `"v(out)"`: V, degC, rad/s, A on a magnetic
node) or a device's state current (`"L1"` or `"i(L1)"`; a device without a
state, such as a resistor, is refused: set its nodes). `through=` sets a
node's current scale. `pulsim.suggest_nominals(builder)` proposes values
with their reasons and applies nothing. They are static starting points:
check each against the peak of a run before declaring it. A current that
no static estimate bounds (a capacitor charged through a diode or switch)
gets no suggestion:

```python
for name, (value, _reason) in pulsim.suggest_nominals(b).items():
    b.set_nominal(name, value)
```

In this release one engine reads them: `engine='pwl'` widens its Newton step
test per unknown to `tol_newton_dx * max(1, nominal)` (capped at 10x the
largest value of its kind in the iterate: voltages by voltages, currents by
currents; a nominal above 10x the largest value its kind reached in the run's
solutions warns, naming it), so a 400 V node accepts a 4e-7 V step where the
absolute test asks for 1e-9 V. A nominal at or below 1 changes nothing; the DC
operating point keeps its absolute test. The other engines read nothing yet
(`nominal_of`, YAML `nominals:` and the `value_hash` carry them); a later
release scales their tolerances too.
