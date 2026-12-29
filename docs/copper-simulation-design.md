# PlantMind copper line simulator

## Goal

Create a local, controllable process simulation that behaves like one simplified
copper production line. The simulator produces time-stamped equipment and
process measurements, native alarms, and copper-product KPIs. An operator can
inject repeatable faults and observe how they propagate through the line.

This is a representative software simulation, not a plant digital twin and not
an operating model. Process values and fault responses must be reviewed with a
copper-process engineer before they are treated as site-specific.

## Process layout

```mermaid
flowchart LR
  M[Ore feed] --> C[Primary crusher]
  C --> B[Transfer belt and surge bin]
  B --> L1[Concentrator line 1<br/>feeder, secondary crusher, flotation]
  B --> L2[Concentrator line 2<br/>feeder, secondary crusher, flotation]
  B --> L3[Concentrator line 3<br/>feeder, secondary crusher, flotation]
  L1 --> S[Combined copper concentrate]
  L2 --> S
  L3 --> S
  S --> F[Furnace and off-gas train]
  F --> A[Anode copper]
  A --> R[Electrorefining tankhouse]
  R --> P[Copper cathode]
```

The first version treats the three smaller concentrator trains as parallel
lines. Each has a feeder, secondary crushing / grinding proxy, and flotation
proxy. Their concentrate outputs combine before the furnace. The furnace area
includes a process-air blower, off-gas fan and filter, and cooling-water pump
train. The refinery uses electrorefining cells with anode feed and an acidic
copper electrolyte. Smelting, converting, and anode preparation are aggregated
into the furnace area to keep the first simulation tractable.

## Simulated measurements

- **Crusher:** feed and transfer rates, motor current, bearing temperature,
  vibration, lube pressure, and discharge size.
- **Each concentrator line:** feeder rate, secondary-crusher current and
  vibration, slurry flow, flotation air, reagent feed, cell level, concentrate
  grade, recovery, and tailings copper proxy.
- **Furnace:** concentrate feed, furnace temperature, blower flow/current,
  filter differential pressure, off-gas draft, cooling-water flow and return
  temperature, and anode-copper production.
- **Refinery:** rectifier current, electrolyte circulation and acid
  concentration proxy, cell temperature, acid-mist fan state, cathode
  production, and cathode-purity proxy.
- **Line KPIs:** ore feed, concentrate production, anode-copper feed, cathode
  production, and product quality.

Values are generated at one-minute simulation intervals with normal process
variation and a repeatable random seed. The values are illustrative; actual
setpoints and instrument ranges will be configurable after process review.

## Initial fault library

Faults are injected by a simulation operator, one at a time in the first
version. Concentrator faults can target any of the three lines.

1. Primary crusher bearing wear.
2. Primary feeder blockage.
3. Concentrator secondary-crusher bearing wear.
4. Concentrator flotation-air loss.
5. Concentrator reagent underfeed.
6. Furnace process-air blower degradation.
7. Furnace filter / baghouse fouling.
8. Furnace cooling-water pump degradation.
9. Refinery electrolyte-circulation pump degradation.
10. Refinery rectifier current imbalance.
11. Refinery acid-concentration sensor drift.

Each fault has an injection time, target equipment, and severity. It changes
simulated signals and downstream material / product KPIs. A separate evaluation
record stores the fault identity and timing; it is not part of telemetry.

## Heterogeneous alarm formats

Each area emits a native-style record while preserving its original fields:

- Crusher motor-protection / interlock records.
- Concentrator PLC analog-limit records.
- Furnace DCS priority and state-change records.
- Refinery lab / quality-result records.

Every alarm also has a small common envelope for timestamp, area, severity,
state, and affected tags. The future diagnostic controller can normalize the
common envelope without losing the native payload.

## Data moat

The simulator and future diagnostic controller will be separate components.
The simulator has no diagnosis endpoint and no controller-command interface.
It emits measurements and alarms to a local, append-only telemetry boundary.
The controller will later receive read-only access to that boundary. It will
not receive simulator internals or the fault-injection ground truth, and it
will have no route to change equipment state. Fault injection remains an
operator-only simulator action.

For the first version, telemetry and native alarms can be exported separately
from scenario ground truth. Ground truth is for evaluation only. Real plant
connectors, control writes, and external data transmission are out of scope.

## Initial evaluation

The read-only analyzer fits an Isolation Forest and a p99 score threshold on a
separate normal-only simulation. It also calibrates a per-sample maximum
absolute tag z shift at p99; either channel can contribute an exceedance to the
same 5-of-8 persistence rule used in the first TEP experiment. The live screen
logs every simulated tag and saves a local per-session CSV under ignored
`reports/copper_sessions/`. Qwen receives a rolling window of up to 24 samples
for every monitored tag, with operator equipment IDs and descriptions such as
`CB-1` for the crusher transfer belt. A local operator interview can add
reviewed plant notes to the prompt. The live prompt contains no candidate fault
catalog, native alarm records, detector scores, or injected-fault truth.
The batch runner keeps injected-fault truth outside the analyzer and compares
it only after inference. Reports include detection, latency, diagnosis,
prompts, and evidence.

The simulator itself should still be reviewed for plausible process coupling,
units, baseline variation, and fault propagation. These results describe only
this synthetic model and do not validate diagnosis on an operating plant.

## Process-route note

This layout represents a common sulfide-ore pyrometallurgical route at a
high level: crush / grind and concentrate, smelt, then electrorefine. Sites
have different flowsheets. Oxide-ore hydrometallurgy commonly follows a
leach / solvent-extraction / electrowinning route instead, so this simulator
does not claim to represent every copper operation.
