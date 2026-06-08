import argparse
import json
from pathlib import Path

from rag_autopsy.taxonomy import FAILURE_TYPES, PIPELINE_STAGES


FAILURE_TO_STAGE = {
    "ambiguous_query_not_resolved": "query_understanding",
    "entity_mismatch": "retrieval",
    "constraint_ignored": "query_understanding",
    "scope_misread": "query_understanding",
    "missing_evidence": "retrieval",
    "wrong_chunk": "retrieval",
    "low_recall": "retrieval",
    "distractor_context": "retrieval",
    "important_chunk_ranked_low": "reranking",
    "distractor_ranked_high": "reranking",
    "duplicate_context_overweighted": "reranking",
    "hallucination": "synthesis",
    "contradiction": "synthesis",
    "overgeneralization": "synthesis",
    "partial_answer": "synthesis",
    "unsupported_claim": "synthesis",
    "wrong_comparison": "synthesis",
    "numeric_error": "synthesis",
    "wrong_citation": "citation",
    "citation_missing": "citation",
    "citation_overclaim": "citation",
    "stale_context": "freshness",
    "freshness_check_missing": "freshness",
    "conflicting_sources_unresolved": "conflict_resolution",
    "minority_source_overweighted": "conflict_resolution",
    "no_failure": "no_failure",
}


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def normalize_failure_type(failure_type, stage, text):
    text = text.lower()

    if failure_type in FAILURE_TYPES:
        return failure_type

    if failure_type in {"freshness_not_checked", "freshness_missing", "currentness_not_checked"}:
        return "freshness_check_missing"

    if failure_type in {"temporal_mismatch", "stale_evidence"}:
        if stage == "reranking" and "rank" in text:
            return "important_chunk_ranked_low"
        return "stale_context"

    if failure_type in {"numeric_entity_error", "date_entity_error"}:
        if any(term in text for term in ["current", "deadline", "archiv", "year"]):
            return "freshness_check_missing"
        return "numeric_error"

    if failure_type in {"overconfident_claim", "overconfident_answer"}:
        if any(term in text for term in ["conflict", "tradeoff", "one side"]):
            return "conflicting_sources_unresolved"
        return "unsupported_claim"

    if failure_type in {"entity_misread", "wrong_entity"}:
        return "entity_mismatch"

    return failure_type


def normalize_stage(stage, failure_type):
    if stage in PIPELINE_STAGES:
        return stage
    return FAILURE_TO_STAGE.get(failure_type, stage)


def normalize_autopsy(autopsy, raw_output=""):
    if not isinstance(autopsy, dict):
        return autopsy, []

    normalized = json.loads(json.dumps(autopsy))
    changes = []

    text = " ".join(
        str(normalized.get(field, ""))
        for field in ["root_cause", "repair_action"]
    )
    text = f"{text} {raw_output}"

    original_failure = normalized.get("failure_type")
    original_stage = normalized.get("pipeline_stage")

    new_failure = normalize_failure_type(original_failure, original_stage, text)
    if new_failure != original_failure:
        normalized["failure_type"] = new_failure
        changes.append({
            "field": "failure_type",
            "from": original_failure,
            "to": new_failure,
        })

    new_stage = normalize_stage(original_stage, new_failure)
    if original_stage in {"synthesis", "retrieval", "query_understanding"}:
        if new_failure in {"freshness_check_missing", "stale_context"}:
            new_stage = "freshness"
        elif new_failure in {"conflicting_sources_unresolved", "minority_source_overweighted"}:
            new_stage = "conflict_resolution"

    if new_stage != original_stage:
        normalized["pipeline_stage"] = new_stage
        changes.append({
            "field": "pipeline_stage",
            "from": original_stage,
            "to": new_stage,
        })

    if not isinstance(normalized.get("evidence_chunk_ids"), list):
        changes.append({
            "field": "evidence_chunk_ids",
            "from": normalized.get("evidence_chunk_ids"),
            "to": [],
        })
        normalized["evidence_chunk_ids"] = []

    return normalized, changes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file")
    parser.add_argument("output_file")
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    changed_rows = 0
    with output_path.open("w", encoding="utf-8") as f:
        for row in load_jsonl(input_path):
            raw_output = row.get("raw_output", "")
            autopsy = row.get("autopsy", row)
            normalized_autopsy, changes = normalize_autopsy(autopsy, raw_output)

            if "autopsy" in row:
                row["autopsy"] = normalized_autopsy
            else:
                row = normalized_autopsy

            if changes:
                changed_rows += 1
                if isinstance(row, dict):
                    row["normalization"] = changes

            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote normalized predictions: {output_path}")
    print(f"Rows changed: {changed_rows}")


if __name__ == "__main__":
    main()
