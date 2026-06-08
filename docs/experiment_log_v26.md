# Experiment Log: RAG-Autopsy v2.6

## Purpose

V2.6 is designed to combine V2.5's classification gains with V2's stronger severity and evidence calibration.

The handoff identified the main V3 tradeoff:

```text
V2 LoRA on V3:
stage_accuracy = 0.75
failure_type_macro_f1 = 0.54
severity_accuracy = 0.90
evidence_chunk_f1 = 0.911

V2.5 LoRA on V3:
stage_accuracy = 0.85
failure_type_macro_f1 = 0.642
severity_accuracy = 0.65
evidence_chunk_f1 = 0.873
```

V2.6 should keep the classification gains while restoring severity and evidence precision.

## Data Recipe

The reproducible builder is:

```powershell
$env:PYTHONPATH="src"
python -m rag_autopsy.generate_v26_balanced
```

Target mix:

| Category | Rows |
|---|---:|
| V2 base train | 2000 |
| V2.5 boundary examples | 500 |
| Severity contrast examples | 500 |
| Minimal-evidence examples | 300 |
| No-failure examples | 300 |
| Total | 3600 |

Output:

```text
data/examples/rag_autopsy_v26_balanced_train.jsonl
```

## Validation

```powershell
python -m rag_autopsy.validate_dataset data/schema/rag_autopsy.schema.json data/examples/rag_autopsy_v26_balanced_train.jsonl
python -m rag_autopsy.format_sft data/examples/rag_autopsy_v26_balanced_train.jsonl data/processed/train_v26.sft.jsonl
```

## Training

```powershell
python -X utf8 -m rag_autopsy.train_qlora `
  --train_file data/processed/train_v26.sft.jsonl `
  --valid_file data/processed/valid_v2.sft.jsonl `
  --output_dir outputs/rag-autopsy-qwen3-8b-lora-v26 `
  --max_seq_length 512 `
  --max_steps 400
```

## Evaluation

Use V3 as the holdout:

```powershell
python -X utf8 -m rag_autopsy.predict `
  --adapter_dir outputs/rag-autopsy-qwen3-8b-lora-v26 `
  --input_file data/examples/rag_autopsy_v3_challenge.jsonl `
  --output_file eval/predictions_lora_v26_on_v3_challenge.jsonl

python -m rag_autopsy.evaluate_predictions_enhanced `
  data/examples/rag_autopsy_v3_challenge.jsonl `
  eval/predictions_lora_v26_on_v3_challenge.jsonl
```

## Target Result

```text
stage_accuracy >= 0.85
failure_type_macro_f1 >= 0.70
severity_accuracy >= 0.85
evidence_chunk_f1 >= 0.90
taxonomy_valid_rate = 1.0
```

If V2.6 improves classification but still hurts severity, use a rule-based severity calibration layer or train a severity-specific adapter.

## Actual Result

V2.6 training was resumed from checkpoint 200 and completed at step 400. The final adapter was saved to:

```text
outputs/rag-autopsy-qwen3-8b-lora-v26
```

Raw V2.6 on V3:

| Metric | Value |
|---|---:|
| valid_json_rate | 1.00 |
| schema_valid_rate | 1.00 |
| taxonomy_valid_rate | 0.95 |
| stage_accuracy | 0.75 |
| failure_type_macro_f1 | 0.536 |
| severity_accuracy | 0.85 |
| evidence_chunk_f1 | 0.868 |

V2.6 + taxonomy normalizer on V3:

| Metric | Value |
|---|---:|
| valid_json_rate | 1.00 |
| schema_valid_rate | 1.00 |
| taxonomy_valid_rate | 1.00 |
| stage_accuracy | 0.80 |
| failure_type_macro_f1 | 0.622 |
| severity_accuracy | 0.85 |
| evidence_chunk_f1 | 0.868 |

## Release Decision

V2.6 restored severity calibration to the target threshold, but it did not preserve V2.5's stage and failure-type classification gains. It should not be the main model release.

Use this release framing instead:

| Candidate | Best Use | V3 Summary |
|---|---|---|
| V2 + normalizer | Stable calibrated baseline | taxonomy 1.00, stage 0.80, macro-F1 0.637, severity 0.90, evidence F1 0.911 |
| V2.5 + normalizer | Best classifier | taxonomy 1.00, stage 0.90, macro-F1 0.733, severity 0.65, evidence F1 0.873 |
| V2.6 + normalizer | Severity-restored experiment | taxonomy 1.00, stage 0.80, macro-F1 0.622, severity 0.85, evidence F1 0.868 |

Recommended public release: publish V2 as the stable adapter and V2.5 as the experimental classifier adapter. Keep V2.6 as an experiment log, not as the default model.
