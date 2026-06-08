# RAG-Autopsy-8B

RAG-Autopsy-8B is a root-cause debugger for failed Retrieval-Augmented Generation pipelines. Given a user query, retrieved contexts, a generated answer, and an optional gold answer, it predicts where the RAG pipeline failed and how to repair it.

The project is structured as a dataset, benchmark, and Qwen3-8B LoRA fine-tuning workflow.

## Prediction Task

The model returns structured JSON with:

- `pipeline_stage`
- `failure_type`
- `root_cause`
- `evidence_chunk_ids`
- `severity`
- `repair_action`
- `new_retrieval_plan`

## Current Artifacts

- Schema: `data/schema/rag_autopsy.schema.json`
- Raw datasets: `data/examples`
- SFT datasets: `data/processed`
- Evaluation outputs: `eval`
- Training and inference code: `src/rag_autopsy`
- LoRA adapters: `outputs`

## Dataset Versions

- `rag_autopsy_v1_1000_realistic`: pilot synthetic benchmark.
- `rag_autopsy_v2_hard_train/valid/test`: harder synthetic benchmark with train/test entity separation.
- `rag_autopsy_v3_challenge`: semi-manual challenge holdout.
- `rag_autopsy_v25_error_focused_train`: targeted examples for V3 label-boundary errors.
- `rag_autopsy_v26_balanced_train`: balanced training mix for classification, severity calibration, minimal evidence, and no-failure behavior.

Keep V3 as a holdout. Do not train directly on V3 unless a new V4 holdout is created.

## Evaluation Metrics

The enhanced evaluator reports:

- valid JSON rate
- structural schema-valid rate
- taxonomy-valid rate
- invalid label counts
- stage accuracy
- failure-type macro-F1 and per-label F1
- severity accuracy
- evidence precision, recall, F1, minimality, and exact-match rate
- stage and failure-type confusion matrices
- root-cause and repair-action text similarity

Prediction normalization is available as a separate guardrail:

```powershell
python -m rag_autopsy.normalize_predictions `
  eval/predictions_lora_v25_on_v3_challenge.jsonl `
  eval/predictions_lora_v25_on_v3_challenge_normalized.jsonl
```

Raw metrics should be reported for model behavior. Normalized metrics can be reported separately for model-plus-guardrail behavior.

## Working Commands

Run commands from the repo root. On Windows training/inference, use the project training environment and UTF-8 mode.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv_train\Scripts\Activate.ps1
$env:PYTHONUTF8="1"
$env:PYTHONIOENCODING="utf-8"
```

Generate and validate the V2.6 training mix:

```powershell
$env:PYTHONPATH="src"
python -m rag_autopsy.generate_v26_balanced
python -m rag_autopsy.validate_dataset data/schema/rag_autopsy.schema.json data/examples/rag_autopsy_v26_balanced_train.jsonl
python -m rag_autopsy.format_sft data/examples/rag_autopsy_v26_balanced_train.jsonl data/processed/train_v26.sft.jsonl
```

Train a V2.6 adapter:

```powershell
python -X utf8 -m rag_autopsy.train_qlora `
  --train_file data/processed/train_v26.sft.jsonl `
  --valid_file data/processed/valid_v2.sft.jsonl `
  --output_dir outputs/rag-autopsy-qwen3-8b-lora-v26 `
  --max_seq_length 512 `
  --max_steps 400
```

Evaluate on the V3 holdout:

```powershell
python -X utf8 -m rag_autopsy.predict `
  --adapter_dir outputs/rag-autopsy-qwen3-8b-lora-v26 `
  --input_file data/examples/rag_autopsy_v3_challenge.jsonl `
  --output_file eval/predictions_lora_v26_on_v3_challenge.jsonl

python -m rag_autopsy.evaluate_predictions_enhanced `
  data/examples/rag_autopsy_v3_challenge.jsonl `
  eval/predictions_lora_v26_on_v3_challenge.jsonl
```

## Release Targets

Recommended Hugging Face repositories:

- `omtilekar/rag-autopsy-qwen3-8b-lora`
- `omtilekar/rag-autopsy-dataset`
- `omtilekar/rag-autopsy-benchmark`

Use V3 metrics in public model cards because they are more honest than V1/V2 synthetic test scores.

Current V3 recommendation:

- Stable/calibrated adapter: V2 + taxonomy normalizer.
- Best classifier adapter: V2.5 + taxonomy normalizer.
- V2.6 is useful evidence that severity can be restored, but it is not the main release candidate because classification dropped.

## Example Output

```json
{
  "pipeline_stage": "synthesis",
  "failure_type": "overgeneralization",
  "root_cause": "The answer generalized a domestic refund policy to all students and ignored the international-student exception.",
  "evidence_chunk_ids": ["chunk_1", "chunk_2"],
  "severity": "high",
  "repair_action": "Regenerate the answer while preserving the difference between domestic tuition refunds and international insurance fees.",
  "new_retrieval_plan": [
    {
      "step": 1,
      "retriever": "keyword",
      "query": "international student refund insurance fee non-refundable"
    }
  ]
}
```

## Known Limits

This project is still synthetic-heavy. V1 and V2 are generated, V3 is semi-manual, and V2.6 is a targeted training mix. Public claims should describe this as a research preview or benchmark artifact unless future V4 data includes more manually written or real anonymized RAG logs.
