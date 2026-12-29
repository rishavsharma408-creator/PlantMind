# Copper analyzer first evaluation

## What was tested

- All 11 configured simulator faults, severity 0.8, with line 2 selected for
  concentrator faults.
- Local `qwen3:8b`, with no fine-tuning or simulator fault examples.
- A normal-only detector baseline of 600 separate simulation rows, split into
  400 fit rows and 200 p99 calibration rows.
- A 5-of-8 persistence rule using either the Isolation Forest p99 score or a
  normal-calibrated maximum absolute per-tag z-shift threshold.
- A separate 600-row normal-only stream with a different random seed.

## Results

- The combined detector alarmed on all 11 injected scenarios after 4–5
  simulated minutes.
- It produced no persistent alarms on the 600-row held-out normal stream.
- In closed-set mode, Qwen selected the exact fault ID in all 11 scenarios.
  This does not estimate independent fault generalization: the prompt includes
  candidate names and semantic alarm records. For example,
  `FUR_FILTER_DP_HIGH` directly points toward the baghouse candidate.
- In blinded mode, Qwen receives no candidate catalog or alarm records, only
  normal-baseline shifts with semantic tag names. It often identified the
  changed subsystem, but several responses described downstream symptoms
  instead of the injected root cause. Baghouse fouling and acid sensor drift
  were notably missed in the initial sweep.
- On 11 normal-only windows with the same forced two-hypothesis prompt, the
  detector alarmed zero times, but Qwen still generated fault-like hypotheses
  on all 11. Six were marked low confidence and five medium. The live app now
  skips Qwen unless a persistent detector alarm exists.

## Interpretation

Qwen did not learn from the injected runs. It used its general pretrained
language knowledge and the evidence supplied in each prompt. The closed-set
11/11 result is label-assisted matching, not proof of root-cause skill. The
blinded run is more informative, but tag names still describe the process and
the simulator is intentionally simple. These are early synthetic software
checks, not validation for an operating copper plant.

## Live analyzer input

The live simulator screen now sends Qwen only a chronological window of up to
24 samples for every monitored process tag, together with an equipment/tag map.
Equipment IDs include `CB-1` for the crusher transfer belt. Operator-reviewed
notes can be added through the local interview. The live prompt excludes
candidate fault labels, native alarm records, detector scores, and
injected-fault truth. It still asks Qwen for two relative hypotheses, so those
percentages are not calibrated probabilities. The closed-set and blinded
results above describe the earlier batch evaluation prompt; they are not a
score for this newer all-tag time-series prompt.
