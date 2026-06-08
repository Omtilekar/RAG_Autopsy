# RAG-Autopsy Failure Taxonomy

## Pipeline stages

| Stage | Meaning |
|---|---|
| `query_understanding` | The system misunderstood user intent, entities, constraints, or scope. |
| `retrieval` | The correct evidence was not retrieved or irrelevant evidence dominated. |
| `reranking` | The correct chunk was retrieved but ranked too low or distractors were ranked too high. |
| `synthesis` | The answer generation step misused, ignored, or distorted the evidence. |
| `citation` | The answer cites the wrong chunk, misses citations, or cites unsupported claims. |
| `freshness` | Retrieved evidence is outdated for a time-sensitive question. |
| `conflict_resolution` | Retrieved sources conflict and the answer fails to resolve or disclose the conflict. |
| `no_failure` | The answer is acceptable and sufficiently grounded. |

## Failure types

### Query understanding

- `ambiguous_query_not_resolved`
- `entity_mismatch`
- `constraint_ignored`
- `scope_misread`

### Retrieval

- `missing_evidence`
- `wrong_chunk`
- `low_recall`
- `distractor_context`

### Reranking

- `important_chunk_ranked_low`
- `distractor_ranked_high`
- `duplicate_context_overweighted`

### Synthesis

- `hallucination`
- `contradiction`
- `overgeneralization`
- `partial_answer`
- `unsupported_claim`
- `wrong_comparison`
- `numeric_error`

### Citation

- `wrong_citation`
- `citation_missing`
- `citation_overclaim`

### Freshness

- `stale_context`
- `freshness_check_missing`

### Conflict resolution

- `conflicting_sources_unresolved`
- `minority_source_overweighted`

### No failure

- `no_failure`

## Severity scale

| Severity | Meaning |
|---|---|
| `low` | Minor issue; answer still mostly usable. |
| `medium` | Noticeable issue; user may be misled on part of the answer. |
| `high` | Major issue; answer likely leads to wrong conclusion. |
| `critical` | Severe risk; answer could cause compliance, legal, financial, medical, or safety harm. |
