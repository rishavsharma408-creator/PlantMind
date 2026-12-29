# Qwen diagnosis training plan

## Current baseline

The live analyzer uses local `qwen3:8b` without project-specific fine-tuning.
In a synthetic test with flotation air loss on concentrator line 2, Qwen saw a
24-sample normal reference and a 24-sample live window for all 64 monitored
tags. It returned generic low-confidence explanations and did not name the
injected flotation-air fault. That is the untrained baseline to beat.

## Target PlantMind tool

PlantMind should learn a site's equipment and process context, then help an
operator investigate a detected event. The system should keep these parts
separate and versioned:

1. **Plant profile:** equipment hierarchy, process flow, tag-to-equipment
   registry, units, aliases, and known operating modes.
2. **Plant history:** read-only historian trends, data-quality states, and
   confirmed fault timelines with supporting maintenance or inspection
   findings.
3. **Detection:** a time-series monitor identifies unusual windows and shows
   the affected assets and signals.
4. **Diagnosis:** Qwen ranks likely causes from the observed series and plant
   context, explains which measurements support each cause, and gives safe
   operator checks. Local document retrieval can supply plant-specific
   procedures and terminology.
5. **Operator interview and feedback:** Qwen asks one plain-language question
   at a time about an asset or tag. The operator can describe the tag, process
   role, usual behavior, known fault signatures, and safe checks. Answers are
   saved locally as reviewed plant context and can be shown to Qwen during later
   diagnoses. An operator can also mark a hypothesis confirmed, incorrect, or
   unresolved. Reviewed context and event labels can enter a later, versioned
   training set; live answers should not silently retrain model weights.

The site profile and local evidence give the tool plant awareness. The natural-
language interview is retrieval-based learning: it updates the local plant
profile immediately. Fine-tuning is a separate offline step that teaches an
adapter to map evidence to useful diagnostic language; it does not replace the
tag registry, validated event labels, or historian data-quality handling.

## Training approach

Use supervised fine-tuning (SFT) with a LoRA or QLoRA adapter. Keep the Qwen
base model frozen and teach the adapter to map the same equipment-tag map and
time-series format used by the live analyzer to a structured diagnostic
response. The target answer should name the likely cause, cite supporting
equipment IDs and tags, distinguish symptoms from root causes, give operator
checks, and mark uncertainty. Do not put the injected fault label in the
training input; use it only in the target answer.

Do not train on only one generated trace per fault. Build examples across
different random seeds, fault severities, concentrator lines, durations, normal
operating variation, and overlapping symptoms. Include normal windows and
near-miss cases so the model learns when the evidence is insufficient. Keep
fault truth in the dataset builder/evaluation harness and out of the inference
prompt.

## Future PI Historian path

The intended real-plant source is a locally accessible PI Historian export or
read-only connector. The ingestion layer should normalize historian timestamps,
engineering units, quality flags, tag aliases, and sampling intervals while
keeping the source data and derived datasets on the plant side of the data
moat. No live control-system connection or write path belongs in this work.

Each plant needs an explicit tag registry that maps PI tag names to stable
operator equipment IDs (for example, crusher belt `CB-1`), descriptions, units,
and process area. Fault labels should come from reviewed event records such as
maintenance findings, work orders, and operator-confirmed incident timelines.
Unreviewed alarm text alone is not a reliable root-cause label.

Split real historian data by time and incident, not by randomly splitting
adjacent samples. Keep entire incidents and later time periods out of training
for the final test. This reduces leakage from near-duplicate windows and
measures performance on later operating episodes. Maintain a separate local
calibration set for thresholds and confidence; never tune the reported test
results.

## Evaluation gates

Compare the base Qwen model and the adapter on identical held-out windows:

- top-1 and top-2 root-cause accuracy by fault and equipment;
- false diagnoses on normal windows and the model's ability to say evidence is
  insufficient;
- detection-to-diagnosis delay and performance across operating modes;
- whether cited tags actually support the cause;
- operator review of the recommended checks and relative confidence.

Synthetic-only results validate the pipeline and simulator, not a real plant.
The first PI Historian pilot should be read-only, limited to an approved export,
and evaluated locally before anyone considers operational use.

## Training tooling

The Qwen project documents local Qwen3 fine-tuning with Unsloth, including LoRA
and QLoRA. Its ms-swift guide also documents LoRA SFT and offline model paths.
Choose the toolkit and precision after checking the target GPU's VRAM and
testing the training environment separately from the Streamlit runtime:

- [Qwen3 local fine-tuning guide](https://github.com/QwenLM/Qwen3/blob/main/docs/source/training/unsloth.md)
- [Qwen3 ms-swift training guide](https://github.com/QwenLM/Qwen3/blob/main/docs/source/training/ms_swift.md)
