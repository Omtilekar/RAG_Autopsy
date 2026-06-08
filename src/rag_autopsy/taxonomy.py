PIPELINE_STAGES = {
    "query_understanding",
    "retrieval",
    "reranking",
    "synthesis",
    "citation",
    "freshness",
    "conflict_resolution",
    "no_failure",
}

FAILURE_TYPES = {
    "ambiguous_query_not_resolved",
    "entity_mismatch",
    "constraint_ignored",
    "scope_misread",
    "missing_evidence",
    "wrong_chunk",
    "low_recall",
    "distractor_context",
    "important_chunk_ranked_low",
    "distractor_ranked_high",
    "duplicate_context_overweighted",
    "hallucination",
    "contradiction",
    "overgeneralization",
    "partial_answer",
    "unsupported_claim",
    "wrong_comparison",
    "numeric_error",
    "wrong_citation",
    "citation_missing",
    "citation_overclaim",
    "stale_context",
    "freshness_check_missing",
    "conflicting_sources_unresolved",
    "minority_source_overweighted",
    "no_failure",
}

SEVERITIES = {
    "low",
    "medium",
    "high",
    "critical",
}

TAXONOMY_FIELDS = {
    "pipeline_stage": PIPELINE_STAGES,
    "failure_type": FAILURE_TYPES,
    "severity": SEVERITIES,
}


def invalid_taxonomy_labels(autopsy):
    if not isinstance(autopsy, dict):
        return [
            {"field": field, "value": None}
            for field in TAXONOMY_FIELDS
        ]

    invalid = []
    for field, allowed_values in TAXONOMY_FIELDS.items():
        value = autopsy.get(field)
        if value not in allowed_values:
            invalid.append({"field": field, "value": value})
    return invalid


def taxonomy_is_valid(autopsy):
    return not invalid_taxonomy_labels(autopsy)
