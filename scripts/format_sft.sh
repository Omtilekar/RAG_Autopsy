mkdir -p data/processed
python -m rag_autopsy.format_sft data/examples/rag_autopsy_v0_10.jsonl data/processed/rag_autopsy_v0_10.sft.jsonl
