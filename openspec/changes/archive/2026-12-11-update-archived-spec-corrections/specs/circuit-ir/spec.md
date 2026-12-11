## MODIFIED Requirements

### Requirement: Domain-Tagged Nodes

Every node SHALL have a domain (`electrical` by default, `thermal`,
`mechanical`; `magnetic` reserved), and every device pin SHALL declare
the domain it connects to. Connecting a pin to a node of another domain
SHALL be refused with an error naming the device, the pin and the
node. Each domain SHALL have its own reference check, and
`Circuit.unit_of(node)` SHALL report the unit of the node's domain
(result traces carry no unit). All domains SHALL be solved in the same
system of equations.

#### Scenario: Cross-domain connection refused
- **WHEN** a thermal pin is connected to an electrical node
- **THEN** an error names the device, the pin and the node

#### Scenario: Untagged circuits are unchanged
- **WHEN** a circuit that declares no domain is simulated
- **THEN** the result is bit-identical to the previous build

#### Scenario: Mechanical nodes of a machine
- **GIVEN** an MNA PMSM with its speed and angle nodes tagged
  mechanical
- **WHEN** the circuit is built and the speed node is asked for its
  domain and unit
- **THEN** `circuit.node_domain(speed)` is `"mechanical"` and
  `circuit.unit_of(speed)` is `"rad/s"` (`"rad"` for the angle node)

#### Scenario: Floating thermal network
- **WHEN** a thermal network has no path to the ambient reference
- **THEN** the preflight reports it as a thermal-domain finding, naming
  the nodes
