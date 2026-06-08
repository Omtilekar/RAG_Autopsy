import json
import random
from pathlib import Path

random.seed(42)

OUT = Path("data/examples/rag_autopsy_v0_1000.jsonl")

DOMAINS = [
    "university",
    "finance",
    "policy",
    "legal",
    "medical",
    "ecommerce",
    "research",
    "company_docs",
    "multi_hop",
]

STAGE_COUNTS = {
    "retrieval": 250,
    "reranking": 150,
    "synthesis": 350,
    "citation": 100,
    "freshness": 75,
    "conflict_resolution": 75,
}

FAILURE_TYPES = {
    "retrieval": [
        "missing_evidence",
        "wrong_chunk",
        "low_recall",
        "distractor_context",
        "entity_mismatch",
    ],
    "reranking": [
        "important_chunk_ranked_low",
        "distractor_ranked_high",
        "duplicate_context_overweighted",
    ],
    "synthesis": [
        "hallucination",
        "contradiction",
        "overgeneralization",
        "partial_answer",
        "unsupported_claim",
        "wrong_comparison",
        "numeric_error",
    ],
    "citation": [
        "wrong_citation",
        "citation_missing",
        "citation_overclaim",
    ],
    "freshness": [
        "stale_context",
        "freshness_check_missing",
    ],
    "conflict_resolution": [
        "conflicting_sources_unresolved",
        "minority_source_overweighted",
    ],
}


def make_example(i: int, stage: str, failure_type: str) -> dict:
    domain = random.choice(DOMAINS)

    query = f"What is the correct answer for case {i} in the {domain} domain?"

    retrieved_contexts = [
        {
            "chunk_id": "chunk_1",
            "rank": 1,
            "source": f"{domain}_policy_old.md",
            "text": f"Older or partial evidence for {domain} case {i}.",
        },
        {
            "chunk_id": "chunk_2",
            "rank": 2,
            "source": f"{domain}_policy_current.md",
            "text": f"Current and more specific evidence for {domain} case {i}.",
        },
    ]

    generated_answer = (
        f"The generated answer for case {i} incorrectly relies on incomplete, "
        f"outdated, or unsupported evidence."
    )

    gold_answer = (
        f"The correct answer for case {i} should use the specific evidence in chunk_2 "
        f"and avoid the {failure_type} error."
    )

    return {
        "id": f"rag_auto_{i:06d}",
        "domain": domain,
        "query": query,
        "retrieved_contexts": retrieved_contexts,
        "generated_answer": generated_answer,
        "gold_answer": gold_answer,
        "autopsy": {
            "pipeline_stage": stage,
            "failure_type": failure_type,
            "root_cause": (
                f"The RAG pipeline failed at the {stage} stage due to {failure_type}. "
                f"The generated answer does not correctly use the available evidence."
            ),
            "evidence_chunk_ids": ["chunk_1", "chunk_2"],
            "severity": random.choice(["medium", "high"]),
            "repair_action": (
                f"Repair the pipeline by addressing {failure_type} and regenerating "
                f"the answer using the correct evidence."
            ),
            "new_retrieval_plan": [] if stage in ["synthesis", "citation"] else [
                {
                    "step": 1,
                    "retriever": "keyword",
                    "query": f"{domain} case {i} current specific policy",
                }
            ],
        },
    }


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    idx = 1

    for stage, count in STAGE_COUNTS.items():
        for _ in range(count):
            failure_type = random.choice(FAILURE_TYPES[stage])
            rows.append(make_example(idx, stage, failure_type))
            idx += 1

    random.shuffle(rows)

    with OUT.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} examples to {OUT}")


if __name__ == "__main__":
    main()