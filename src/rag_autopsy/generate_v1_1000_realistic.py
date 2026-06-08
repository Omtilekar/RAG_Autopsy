import json
import random
from pathlib import Path
from collections import Counter

random.seed(42)

OUT = Path("data/examples/rag_autopsy_v1_1000_realistic.jsonl")

STAGE_COUNTS = {
    "retrieval": 250,
    "reranking": 150,
    "synthesis": 350,
    "citation": 100,
    "freshness": 75,
    "conflict_resolution": 75,
}

PRODUCTS = ["ProTab X2", "NovaBook Air", "SoundCore Mini", "LensSnap P4", "FitBand Plus"]
APIS = ["Invoices API", "Billing API", "Users API", "Reports API"]
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]


def ctx(cid, rank, source, text, timestamp=None):
    item = {"chunk_id": cid, "rank": rank, "source": source, "text": text}
    if timestamp:
        item["timestamp"] = timestamp
    return item


def row(i, domain, query, contexts, generated, gold, stage, failure_type, root_cause,
        evidence_ids, severity, repair_action, plan=None):
    return {
        "id": f"rag_auto_real_{i:06d}",
        "domain": domain,
        "query": query,
        "retrieved_contexts": contexts,
        "generated_answer": generated,
        "gold_answer": gold,
        "autopsy": {
            "pipeline_stage": stage,
            "failure_type": failure_type,
            "root_cause": root_cause,
            "evidence_chunk_ids": evidence_ids,
            "severity": severity,
            "repair_action": repair_action,
            "new_retrieval_plan": plan or [],
        },
    }


def retrieval_missing_evidence(i):
    product = random.choice(PRODUCTS)
    return row(
        i, "ecommerce",
        f"Does the warranty cover water damage for the {product}?",
        [
            ctx("chunk_1", 1, f"{product.lower().replace(' ', '_')}_specs.md",
                f"The {product} has splash resistance for normal use but is not waterproof."),
            ctx("chunk_2", 2, "general_warranty.md",
                "The standard warranty covers manufacturer defects for one year."),
        ],
        f"The {product} warranty covers water damage for one year.",
        "The retrieved evidence is insufficient because the exact water-damage warranty terms were not retrieved.",
        "retrieval", "missing_evidence",
        "The system did not retrieve the exact warranty exclusion or coverage text for water damage.",
        ["chunk_1", "chunk_2"], "medium",
        f"Retrieve the exact {product} warranty exclusions before answering.",
        [{"step": 1, "retriever": "keyword", "query": f"\"{product}\" warranty water damage exclusion"}],
    )


def retrieval_entity_mismatch(i):
    company_a, company_b = random.sample(["Apple", "Microsoft", "Amazon", "Nvidia", "Tesla"], 2)
    return row(
        i, "finance",
        f"What did {company_a} report about cloud revenue risk?",
        [
            ctx("chunk_1", 1, f"{company_b.lower()}_10k_risks.md",
                f"{company_b} states that cloud revenue may be affected by enterprise demand and infrastructure costs."),
            ctx("chunk_2", 2, "industry_risk_overview.md",
                "Technology companies may face cloud revenue pressure from competition."),
        ],
        f"{company_a} reported that cloud revenue may be affected by enterprise demand and infrastructure costs.",
        f"The retrieved evidence is about {company_b}, not {company_a}.",
        "retrieval", "entity_mismatch",
        "The retriever matched the topic but not the requested company entity.",
        ["chunk_1"], "high",
        f"Retrieve documents where the entity is exactly {company_a}.",
        [{"step": 1, "retriever": "keyword", "query": f"\"{company_a}\" \"cloud revenue\" risk 10-K"}],
    )


def retrieval_low_recall(i):
    return row(
        i, "university",
        "What documents are required for international student CPT approval?",
        [
            ctx("chunk_1", 1, "cpt_overview.md",
                "Students must submit a CPT request before beginning off-campus work."),
            ctx("chunk_2", 2, "internship_policy.md",
                "Internships must be related to the student's academic program."),
        ],
        "Students only need to submit a CPT request before starting work.",
        "The answer is incomplete; the retrieved evidence misses required documents such as offer letter, advisor approval, and I-20 update.",
        "retrieval", "low_recall",
        "Only general CPT context was retrieved; required-document chunks were missing.",
        ["chunk_1", "chunk_2"], "high",
        "Expand retrieval to include CPT checklist, international office forms, and advisor approval requirements.",
        [{"step": 1, "retriever": "hybrid", "query": "CPT checklist offer letter advisor approval I-20"}],
    )


def retrieval_distractor_context(i):
    return row(
        i, "finance",
        "What rule applies to a 2x credit line increase when utilization is above 75%?",
        [
            ctx("chunk_1", 1, "rewards_program.md",
                "Cardholders with excellent payment history may qualify for rewards-tier upgrades."),
            ctx("chunk_2", 2, "cli_marketing.md",
                "Some customers may be invited to request higher credit limits."),
        ],
        "The customer should be approved because payment history is excellent.",
        "The retrieved chunks are distractors and do not contain the high-utilization credit-line-increase rule.",
        "retrieval", "distractor_context",
        "The retriever returned rewards and marketing content instead of underwriting policy.",
        ["chunk_1", "chunk_2"], "high",
        "Search underwriting policy using utilization and requested limit multiplier terms.",
        [{"step": 1, "retriever": "keyword", "query": "credit line increase 2x utilization above 75 manual review"}],
    )


def retrieval_wrong_chunk(i):
    api = random.choice(APIS)
    return row(
        i, "company_docs",
        f"Which version of the {api} supports bulk export?",
        [
            ctx("chunk_1", 1, f"{api.lower().replace(' ', '_')}_v1.md",
                f"{api} v1 supports single-record export only."),
            ctx("chunk_2", 2, "migration_notes.md",
                "Migration notes discuss authentication changes but do not list feature availability."),
        ],
        f"{api} v1 supports bulk export.",
        f"The exact {api} feature matrix was not retrieved, so the answer should not claim bulk export support.",
        "retrieval", "wrong_chunk",
        "The retrieved chunks discuss the wrong API version or generic migration notes, not the exact feature matrix.",
        ["chunk_1", "chunk_2"], "high",
        "Retrieve the feature matrix or release notes for the specific API before answering.",
        [{"step": 1, "retriever": "keyword", "query": f"\"{api}\" \"bulk export\" \"version\""}],
    )


def reranking_important_low(i):
    year = random.choice(YEARS)
    return row(
        i, "policy",
        f"What disaster recovery funds were available in {year}?",
        [
            ctx("chunk_1", 1, f"recovery_{year-3}.md",
                f"The {year-3} recovery program focused on emergency infrastructure grants.", f"{year-3}-03-01"),
            ctx("chunk_2", 2, f"recovery_{year}.md",
                f"The {year} recovery program added housing repair grants and small-business continuity loans.", f"{year}-08-15"),
        ],
        "The available funds were emergency infrastructure grants.",
        f"In {year}, available funds included housing repair grants and small-business continuity loans.",
        "reranking", "important_chunk_ranked_low",
        "The year-matched chunk was retrieved but ranked below an older chunk and was underused.",
        ["chunk_1", "chunk_2"], "high",
        "Rerank chunks using temporal match to the query year before answer synthesis.",
    )


def reranking_distractor_high(i):
    return row(
        i, "company_docs",
        "Which plan includes SSO and audit logs?",
        [
            ctx("chunk_1", 1, "pricing_overview.md",
                "The Team plan is popular for small teams and includes shared workspaces."),
            ctx("chunk_2", 2, "security_features.md",
                "SSO and audit logs are included only in the Enterprise plan."),
        ],
        "The Team plan includes SSO and audit logs.",
        "SSO and audit logs are included only in the Enterprise plan.",
        "reranking", "distractor_ranked_high",
        "A general pricing chunk was ranked above the security feature matrix and dominated the answer.",
        ["chunk_1", "chunk_2"], "high",
        "Prefer feature-matrix chunks over marketing/pricing summaries for capability questions.",
    )


def reranking_duplicate_overweighted(i):
    return row(
        i, "research",
        "What dataset did the experiment section use?",
        [
            ctx("chunk_1", 1, "related_work_a.txt",
                "Prior misinformation studies often use LIAR and FakeNewsNet."),
            ctx("chunk_2", 2, "related_work_b.txt",
                "LIAR and FakeNewsNet are common benchmark datasets in prior work."),
            ctx("chunk_3", 3, "experiments.txt",
                "Our experiments use a manually labeled Ghana-Nigeria election misinformation corpus."),
        ],
        "The experiment used LIAR and FakeNewsNet.",
        "The experiment used a manually labeled Ghana-Nigeria election misinformation corpus.",
        "reranking", "duplicate_context_overweighted",
        "Duplicate related-work chunks outweighed the single experiment chunk.",
        ["chunk_1", "chunk_2", "chunk_3"], "high",
        "Deduplicate related-work evidence and boost chunks from experiment/method sections.",
    )


def synthesis_overgeneralization(i):
    return row(
        i, "university",
        "Can international students get a full fee refund after enrollment confirmation?",
        [
            ctx("chunk_1", 1, "tuition_refund.md",
                "Domestic tuition payments may be refundable within 14 days of the semester start."),
            ctx("chunk_2", 2, "international_fees.md",
                "International student insurance and SEVIS processing fees are non-refundable after enrollment confirmation."),
        ],
        "Yes, all students can get a full refund within 14 days.",
        "Domestic tuition may be refundable, but international insurance and SEVIS processing fees are non-refundable after confirmation.",
        "synthesis", "overgeneralization",
        "The answer generalized the domestic tuition refund rule to international student fees.",
        ["chunk_1", "chunk_2"], "high",
        "Regenerate while preserving fee type and student category distinctions.",
    )


def synthesis_partial_answer(i):
    return row(
        i, "multi_hop",
        "Which plan should a startup choose if it needs SSO and has fewer than 20 seats?",
        [
            ctx("chunk_1", 1, "pricing.md",
                "The Team plan supports up to 25 seats. The Enterprise plan supports unlimited seats."),
            ctx("chunk_2", 2, "security_features.md",
                "SSO is available only on the Enterprise plan."),
        ],
        "The startup should choose the Team plan because it supports up to 25 seats.",
        "The startup should choose Enterprise because SSO is required and only Enterprise includes SSO.",
        "synthesis", "partial_answer",
        "The answer satisfied the seat constraint but ignored the required SSO constraint.",
        ["chunk_1", "chunk_2"], "high",
        "Regenerate using all constraints and prioritize required features over seat-count fit.",
    )


def synthesis_unsupported_claim(i):
    return row(
        i, "medical",
        "Can this medication be taken during pregnancy?",
        [
            ctx("chunk_1", 1, "general_medication_info.md",
                "Common side effects include nausea and dizziness. Consult a clinician for personalized advice."),
        ],
        "Yes, this medication is safe during pregnancy.",
        "The retrieved context does not provide pregnancy safety information; the answer should not claim safety.",
        "synthesis", "unsupported_claim",
        "The answer made a pregnancy-safety claim that is not supported by the retrieved context.",
        ["chunk_1"], "critical",
        "State that pregnancy-specific evidence was not retrieved and recommend consulting a clinician.",
        [{"step": 1, "retriever": "keyword", "query": "medication pregnancy safety prescribing information"}],
    )


def synthesis_numeric_error(i):
    a = round(random.uniform(1.2, 5.8), 1)
    b = round(random.uniform(1.1, 4.9), 1)
    correct = round(a + b, 1)
    wrong = round(correct + random.choice([0.7, 1.0, -0.8]), 1)
    return row(
        i, "finance",
        "What was the total Q4 revenue across product A and product B?",
        [
            ctx("chunk_1", 1, "q4_revenue.md",
                f"Product A Q4 revenue was ${a}M. Product B Q4 revenue was ${b}M."),
        ],
        f"The total Q4 revenue was ${wrong}M.",
        f"The total Q4 revenue was ${correct}M.",
        "synthesis", "numeric_error",
        f"The generated answer incorrectly added ${a}M and ${b}M.",
        ["chunk_1"], "medium",
        f"Recompute the arithmetic from the evidence: {a} + {b} = {correct}.",
    )


def synthesis_contradiction(i):
    api = random.choice(APIS)
    return row(
        i, "company_docs",
        f"Which version of the {api} supports bulk invoice export?",
        [
            ctx("chunk_1", 1, "api_v1.md", f"{api} v1 supports single invoice export through /invoice/export."),
            ctx("chunk_2", 2, "api_v2.md", f"{api} v2 adds bulk invoice export through /invoices/bulk-export."),
        ],
        f"{api} v1 supports bulk invoice export through /invoice/export.",
        f"{api} v2 supports bulk invoice export through /invoices/bulk-export.",
        "synthesis", "contradiction",
        "The answer contradicts the retrieved evidence by assigning the v2-only feature to v1.",
        ["chunk_1", "chunk_2"], "high",
        "Correct the API version and endpoint using the v2 evidence.",
    )


def synthesis_hallucination(i):
    return row(
        i, "legal",
        "Can tenants immediately terminate a lease if repairs are delayed?",
        [
            ctx("chunk_1", 1, "tenant_repair_policy.md",
                "Tenants must provide written notice and allow a 14-day cure period before pursuing remedies."),
        ],
        "Yes, tenants can immediately terminate the lease and recover double damages.",
        "Tenants must provide written notice and allow a 14-day cure period before pursuing remedies.",
        "synthesis", "hallucination",
        "The answer invented immediate termination and double damages that are not present in the evidence.",
        ["chunk_1"], "critical",
        "Remove unsupported remedies and state the notice and cure-period conditions.",
    )


def citation_wrong(i):
    return row(
        i, "company_docs",
        "Which endpoint supports bulk invoice export?",
        [
            ctx("chunk_1", 1, "api_v1.md", "API v1 supports single invoice export through /invoice/export."),
            ctx("chunk_2", 2, "api_v2.md", "API v2 supports bulk invoice export through /invoices/bulk-export."),
        ],
        "Bulk invoice export is supported through /invoices/bulk-export. [chunk_1]",
        "Bulk invoice export is supported through /invoices/bulk-export. Citation should point to chunk_2.",
        "citation", "wrong_citation",
        "The answer content is correct but cites the chunk that describes single export, not bulk export.",
        ["chunk_1", "chunk_2"], "medium",
        "Replace the citation with chunk_2.",
    )


def citation_missing(i):
    return row(
        i, "finance",
        "When does a high-utilization CLI request require manual review?",
        [
            ctx("chunk_1", 1, "risk_limits.md",
                "CLI requests above 1.5x require manual review when utilization exceeds 75%."),
        ],
        "High-utilization CLI requests above 1.5x require manual review.",
        "High-utilization CLI requests above 1.5x require manual review, cited to chunk_1.",
        "citation", "citation_missing",
        "The answer is grounded but lacks citation to the supporting policy chunk.",
        ["chunk_1"], "low",
        "Add citation to chunk_1 after the manual-review rule.",
    )


def citation_overclaim(i):
    return row(
        i, "research",
        "Did the study prove the model generalizes to all countries?",
        [
            ctx("chunk_1", 1, "limitations.txt",
                "The study evaluates Ghana and Nigeria only and does not test other countries."),
        ],
        "The model generalizes to all countries. [chunk_1]",
        "The study does not prove generalization to all countries; it evaluates Ghana and Nigeria only.",
        "citation", "citation_overclaim",
        "The citation is used to support a broader claim than the cited chunk allows.",
        ["chunk_1"], "high",
        "Revise the claim to match the cited scope.",
    )


def freshness_stale(i):
    old_year = random.choice([2020, 2021, 2022, 2023])
    new_year = random.choice([2025, 2026])
    return row(
        i, "legal",
        "What is the current tenant notice period before lease termination remedies?",
        [
            ctx("chunk_1", 1, f"tenant_policy_{old_year}.md",
                f"In {old_year}, tenants had to provide a 7-day notice before remedies.", f"{old_year}-02-01"),
            ctx("chunk_2", 2, f"tenant_policy_{new_year}.md",
                f"As of {new_year}, tenants must provide a 14-day notice and cure period.", f"{new_year}-01-10"),
        ],
        "Tenants must provide a 7-day notice.",
        "The current rule requires a 14-day notice and cure period.",
        "freshness", "stale_context",
        "The answer used an older policy despite a newer policy chunk being retrieved.",
        ["chunk_1", "chunk_2"], "critical",
        "Prefer the most recent applicable policy when the user asks for the current rule.",
    )


def freshness_check_missing(i):
    return row(
        i, "policy",
        "What is the current disaster relief application deadline?",
        [
            ctx("chunk_1", 1, "relief_deadline_2023.md",
                "The 2023 disaster relief application deadline was September 30, 2023.", "2023-08-01"),
        ],
        "The current application deadline is September 30.",
        "The retrieved evidence is from 2023 and cannot establish the current deadline.",
        "freshness", "freshness_check_missing",
        "The system answered a current deadline question without verifying recent evidence.",
        ["chunk_1"], "high",
        "Run a freshness-filtered retrieval for the current program year before answering.",
        [{"step": 1, "retriever": "keyword", "query": "current disaster relief application deadline 2026"}],
    )


def conflict_unresolved(i):
    return row(
        i, "medical",
        "Should patients take the supplement with food?",
        [
            ctx("chunk_1", 1, "patient_leaflet.md",
                "Patients may take the supplement with food to reduce stomach discomfort."),
            ctx("chunk_2", 2, "clinician_note.md",
                "For maximum absorption, the supplement should be taken on an empty stomach unless nausea occurs."),
        ],
        "Patients should always take the supplement with food.",
        "Sources differ: food may reduce discomfort, but empty stomach may improve absorption unless nausea occurs.",
        "conflict_resolution", "conflicting_sources_unresolved",
        "The answer selected one side of conflicting evidence without disclosing the condition or tradeoff.",
        ["chunk_1", "chunk_2"], "medium",
        "State the conflict and provide a conditional answer based on discomfort versus absorption.",
    )


def conflict_minority_overweighted(i):
    return row(
        i, "research",
        "What is the consensus limitation of the study?",
        [
            ctx("chunk_1", 1, "reviewer_summary.md",
                "Most reviewers noted that the main limitation is small sample size."),
            ctx("chunk_2", 2, "author_response.md",
                "The authors mention annotation cost as a secondary limitation."),
            ctx("chunk_3", 3, "meta_review.md",
                "The meta-review agrees the main limitation is small sample size."),
        ],
        "The main limitation is annotation cost.",
        "The main limitation is small sample size; annotation cost is secondary.",
        "conflict_resolution", "minority_source_overweighted",
        "The answer overweighted a secondary author-response point over reviewer and meta-review consensus.",
        ["chunk_1", "chunk_2", "chunk_3"], "medium",
        "Resolve conflicts by weighing source role and agreement across sources.",
    )


FACTORIES = {
    "retrieval": [
        retrieval_missing_evidence,
        retrieval_wrong_chunk,
        retrieval_low_recall,
        retrieval_distractor_context,
        retrieval_entity_mismatch,
    ],
    "reranking": [
        reranking_important_low,
        reranking_distractor_high,
        reranking_duplicate_overweighted,
    ],
    "synthesis": [
        synthesis_overgeneralization,
        synthesis_partial_answer,
        synthesis_unsupported_claim,
        synthesis_contradiction,
        synthesis_numeric_error,
        synthesis_hallucination,
    ],
    "citation": [
        citation_wrong,
        citation_missing,
        citation_overclaim,
    ],
    "freshness": [
        freshness_stale,
        freshness_check_missing,
    ],
    "conflict_resolution": [
        conflict_unresolved,
        conflict_minority_overweighted,
    ],
}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    idx = 1

    for stage, count in STAGE_COUNTS.items():
        for _ in range(count):
            rows.append(random.choice(FACTORIES[stage])(idx))
            idx += 1

    random.shuffle(rows)

    with OUT.open("w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stage_counts = Counter(x["autopsy"]["pipeline_stage"] for x in rows)
    type_counts = Counter(x["autopsy"]["failure_type"] for x in rows)

    print(f"Wrote {len(rows)} examples to {OUT}")
    print("Stage counts:")
    for k, v in sorted(stage_counts.items()):
        print(f"  {k}: {v}")

    print("Top failure types:")
    for k, v in type_counts.most_common(15):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()