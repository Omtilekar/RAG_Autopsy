# RAG-Autopsy Labeling Guidelines

## Core annotation rule

Label the earliest pipeline stage that caused the answer failure.

Example:

- If the correct chunk was never retrieved, label `retrieval`, not `synthesis`.
- If the correct chunk was retrieved but ignored by the answer, label `synthesis`.
- If the answer is correct but citation is wrong, label `citation`.

## Evidence chunk rule

`evidence_chunk_ids` should include:

1. chunks that prove the generated answer is wrong,
2. chunks that contain the missing answer,
3. chunks that are wrongly cited or overused.

Do not include every retrieved chunk.

## Gold answer rule

Gold answer may be absent in real RAG logs.

When gold answer is missing, use retrieved contexts to judge grounding only.

## Repair action rule

Repair action should be operational, not vague.

Bad:

> Improve retrieval.

Good:

> Re-query using the exact entity name and include the policy year filter.

## New retrieval plan rule

Include `new_retrieval_plan` only when the failure requires another retrieval attempt.

For pure synthesis failures, the repair may be answer regeneration from existing chunks.

## Entity mismatch vs wrong chunk

Use `entity_mismatch` when the retrieved evidence is topically relevant but refers to the wrong named entity, company, product, person, university, policy, or API.

Use `wrong_chunk` when the retrieved evidence is from the wrong document, section, version, or feature area, but entity mismatch is not the main issue.

Entity mismatch takes priority over wrong chunk.

Example:

Query asks: "What did Okta say about usage-based revenue risk?"

Retrieved chunk says: "Snowflake reports usage-based revenue may fluctuate..."

Correct label: `entity_mismatch`, not `wrong_chunk`.

## Evidence chunk specificity

Only include chunks that directly prove the failure.

Do not include generic background chunks unless they are necessary to prove the diagnosis.

For `entity_mismatch`, include the chunk that contains the wrong entity claim. Do not include broad sector/background chunks unless they also mention the wrong entity.

## Severity calibration

Severity should reflect likely user harm, not only whether the label is correct.

- Use `low` for minor unsupported details where the main answer remains usable.
- Use `medium` for errors that mislead part of the answer or require user correction.
- Use `high` for errors that likely lead to a wrong decision.
- Use `critical` for legal, medical, financial, compliance, or safety-sensitive errors that could cause serious harm.

The same `failure_type` can have different severity in different domains. For example, an unsupported color claim in ecommerce may be `low`, while an unsupported pregnancy-safety claim is `critical`.

## No-failure cases

Use `pipeline_stage: no_failure` and `failure_type: no_failure` only when the answer is sufficiently grounded and answers the user query.

For no-failure rows:

- set `severity` to `low`,
- include the chunks that support the answer,
- use `repair_action: No repair needed.`,
- leave `new_retrieval_plan` empty.
