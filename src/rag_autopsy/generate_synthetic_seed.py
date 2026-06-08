import json
from pathlib import Path

# This file is intentionally simple.
# Replace these templates with richer synthetic generators later.

DOMAINS = ["university", "finance", "policy", "research", "ecommerce", "company_docs"]

def main():
    out = Path("data/examples/generated_seed.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(100):
        rows.append({
            "id": f"rag_auto_synth_{i:06d}",
            "domain": DOMAINS[i % len(DOMAINS)],
            "query": "Placeholder query. Replace with domain-specific generated case.",
            "retrieved_contexts": [
                {
                    "chunk_id": "chunk_1",
                    "rank": 1,
                    "source": "placeholder.md",
                    "text": "Placeholder evidence chunk."
                }
            ],
            "generated_answer": "Placeholder wrong answer.",
            "gold_answer": "Placeholder corrected answer.",
            "autopsy": {
                "pipeline_stage": "synthesis",
                "failure_type": "unsupported_claim",
                "root_cause": "Placeholder root cause.",
                "evidence_chunk_ids": ["chunk_1"],
                "severity": "medium",
                "repair_action": "Placeholder repair action.",
                "new_retrieval_plan": []
            }
        })

    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} examples to {out}")

if __name__ == "__main__":
    main()
