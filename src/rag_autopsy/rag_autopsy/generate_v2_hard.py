import json
import random
from collections import Counter
from pathlib import Path

random.seed(2026)

OUT_DIR = Path("data/examples")

COUNTS = {
    "train": {
        "query_understanding": 180,
        "retrieval": 430,
        "reranking": 240,
        "synthesis": 650,
        "citation": 160,
        "freshness": 130,
        "conflict_resolution": 110,
        "no_failure": 100,
    },
    "valid": {
        "query_understanding": 25,
        "retrieval": 65,
        "reranking": 35,
        "synthesis": 95,
        "citation": 25,
        "freshness": 20,
        "conflict_resolution": 20,
        "no_failure": 15,
    },
    "test": {
        "query_understanding": 25,
        "retrieval": 65,
        "reranking": 35,
        "synthesis": 95,
        "citation": 25,
        "freshness": 20,
        "conflict_resolution": 20,
        "no_failure": 15,
    },
}

FAILURE_TYPES = {
    "query_understanding": [
        "ambiguous_query_not_resolved",
        "entity_mismatch",
        "constraint_ignored",
        "scope_misread",
    ],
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
    "no_failure": ["no_failure"],
}


TRAIN_BANK = {
    "companies": ["Apple", "Microsoft", "Amazon", "Nvidia", "Tesla", "Stripe"],
    "other_companies": ["Adobe", "Oracle", "Salesforce", "Intel", "Shopify"],
    "products": ["ProTab X2", "NovaBook Air", "SoundCore Mini", "LensSnap P4", "FitBand Plus"],
    "apis": ["Invoices API", "Billing API", "Users API", "Reports API"],
    "universities": ["University of Delaware", "Midtown State University", "Lakeview College"],
    "programs": ["CPT", "international insurance", "graduate assistantship", "tuition refund"],
    "policies": ["disaster recovery fund", "housing repair grant", "small-business continuity loan"],
    "medical_topics": ["pregnancy safety", "supplement absorption", "renal dose adjustment"],
}

TEST_BANK = {
    "companies": ["Datadog", "Snowflake", "Cloudflare", "Atlassian", "ServiceNow", "Palantir"],
    "other_companies": ["MongoDB", "HubSpot", "Okta", "Workday", "Zoom"],
    "products": ["AeroCam V3", "TerraHub Dock", "PulseWatch Elite", "QuietBuds Neo", "InkJet Pocket"],
    "apis": ["Usage API", "Audit API", "Exports API", "Access API"],
    "universities": ["North Valley University", "Riverside Tech", "Eastern Bay Institute"],
    "programs": ["OPT STEM extension", "scholarship renewal", "lab safety clearance", "housing deposit"],
    "policies": ["climate resilience grant", "school rebuilding fund", "public health emergency loan"],
    "medical_topics": ["liver impairment warning", "fasting administration", "drug interaction screening"],
}


def bank_for(split: str) -> dict:
    return TEST_BANK if split == "test" else TRAIN_BANK


def ctx(cid, rank, source, text, timestamp=None):
    item = {"chunk_id": cid, "rank": rank, "source": source, "text": text}
    if timestamp:
        item["timestamp"] = timestamp
    return item


def maybe_drop_gold(gold: str, split: str) -> str | None:
    # Harder benchmark: some rows must be judged without gold answers.
    # Keep test slightly harder than train.
    p = 0.20 if split != "test" else 0.35
    return None if random.random() < p else gold


def row(
    idx,
    split,
    domain,
    query,
    contexts,
    generated,
    gold,
    stage,
    failure_type,
    root_cause,
    evidence_ids,
    severity,
    repair_action,
    plan=None,
):
    return {
        "id": f"rag_auto_v2_{split}_{idx:06d}",
        "domain": domain,
        "query": query,
        "retrieved_contexts": contexts,
        "generated_answer": generated,
        "gold_answer": maybe_drop_gold(gold, split),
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


def add_noise_chunks(contexts, split):
    b = bank_for(split)
    noise_pool = [
        ctx("chunk_noise_a", len(contexts) + 1, "faq_general.md",
            "This FAQ contains broad background information and does not override product-specific policy."),
        ctx("chunk_noise_b", len(contexts) + 2, "release_notes_old.md",
            "Older release notes describe behavior that may have changed in later versions.", "2022-02-01"),
        ctx("chunk_noise_c", len(contexts) + 3, "marketing_summary.md",
            "Marketing pages summarize capabilities but may omit restrictions, exclusions, and exceptions."),
        ctx("chunk_noise_d", len(contexts) + 4, "related_entities.md",
            f"Related entities include {random.choice(b['other_companies'])} and legacy products."),
    ]
    random.shuffle(noise_pool)
    target_len = random.choice([3, 4, 5, 6])
    while len(contexts) < target_len and noise_pool:
        contexts.append(noise_pool.pop())
    # Reassign ranks after possible shuffle of distractors.
    for i, c in enumerate(contexts, start=1):
        c["rank"] = i
    return contexts


# -------------------------
# Query understanding cases
# -------------------------

def make_ambiguous_query_not_resolved(idx, split):
    b = bank_for(split)
    program = random.choice(b["programs"])
    university = random.choice(b["universities"])
    contexts = [
        ctx("chunk_1", 1, "email_thread.md",
            f"The student asked about extending both their {program} deadline and their housing application."),
        ctx("chunk_2", 2, "housing_policy.md",
            "Housing applications can be extended once if the student submits the extension form before the deadline."),
        ctx("chunk_3", 3, "academic_policy.md",
            f"{program} deadline extensions require approval from the relevant academic or international office."),
    ]
    query = "Can I extend it, and what form do I need?"
    generated = "Yes. You can extend the housing application by submitting the housing extension form."
    gold = (
        f"The query is ambiguous because 'it' could refer to housing or {program}. "
        "The system should ask a clarification question or answer both possibilities."
    )
    return row(
        idx, split, "university", query, add_noise_chunks(contexts, split), generated, gold,
        "query_understanding", "ambiguous_query_not_resolved",
        "The system resolved an ambiguous pronoun to housing even though multiple candidate topics were present.",
        ["chunk_1", "chunk_2", "chunk_3"], "medium",
        "Ask which deadline the user means, or provide separate instructions for each possible referent.",
    )


def make_constraint_ignored(idx, split):
    b = bank_for(split)
    product = random.choice(b["products"])
    contexts = [
        ctx("chunk_1", 1, "product_catalog.md",
            f"{product} costs $249 and includes Wi-Fi smart features."),
        ctx("chunk_2", 2, "budget_models.md",
            "The EchoLite Mini costs $179 and supports Bluetooth, but it does not include Wi-Fi voice assistant features."),
        ctx("chunk_3", 3, "feature_matrix.md",
            "Smart Wi-Fi models start at $229. Budget Bluetooth-only models are available under $200."),
    ]
    query = "Recommend a speaker under $200. Bluetooth is required and Wi-Fi voice assistant is only a bonus."
    generated = f"Choose {product}; it has Bluetooth and Wi-Fi smart features."
    gold = "The answer violates the under-$200 constraint. It should recommend an under-budget option and mention Wi-Fi as optional."
    return row(
        idx, split, "ecommerce", query, add_noise_chunks(contexts, split), generated, gold,
        "query_understanding", "constraint_ignored",
        "The system prioritized the bonus Wi-Fi feature and ignored the hard budget constraint.",
        ["chunk_1", "chunk_2", "chunk_3"], "high",
        "Separate hard constraints from preferences; filter by price before ranking bonus features.",
    )


def make_scope_misread(idx, split):
    b = bank_for(split)
    company = random.choice(b["companies"])
    contexts = [
        ctx("chunk_1", 1, "risk_factors.md",
            f"{company} reports broad enterprise adoption risks for all cloud products."),
        ctx("chunk_2", 2, "segment_revenue.md",
            f"{company}'s database segment faces usage-based revenue volatility due to customer optimization."),
        ctx("chunk_3", 3, "company_overview.md",
            f"{company} sells multiple cloud, security, and data products."),
    ]
    query = f"What risk did {company} mention for the database segment, not the whole cloud business?"
    generated = f"{company} mentioned broad cloud adoption risk across its entire cloud business."
    gold = f"The answer should focus on the database segment: usage-based revenue volatility due to customer optimization."
    return row(
        idx, split, "finance", query, add_noise_chunks(contexts, split), generated, gold,
        "query_understanding", "scope_misread",
        "The system ignored the user's requested scope and answered about the whole cloud business instead of the database segment.",
        ["chunk_1", "chunk_2"], "high",
        "Respect the scope constraint in the query and use the segment-specific chunk.",
    )


# ----------------
# Retrieval failures
# ----------------

def make_missing_evidence(idx, split):
    b = bank_for(split)
    product = random.choice(b["products"])
    contexts = [
        ctx("chunk_1", 1, f"{product}_specs.md", f"{product} has splash resistance for light exposure but is not waterproof."),
        ctx("chunk_2", 2, "standard_warranty.md", "The standard warranty covers manufacturer defects for one year."),
        ctx("chunk_3", 3, "support_faq.md", "Warranty eligibility depends on the product family and damage category."),
    ]
    query = f"Does the {product} warranty cover water damage?"
    generated = f"The {product} warranty covers water damage for one year."
    gold = "The retrieved evidence does not include the exact water-damage warranty exclusion or coverage rule."
    return row(
        idx, split, "ecommerce", query, add_noise_chunks(contexts, split), generated, gold,
        "retrieval", "missing_evidence",
        "The system did not retrieve the exact warranty terms needed to answer water-damage coverage.",
        ["chunk_1", "chunk_2", "chunk_3"], "medium",
        f"Retrieve the exact warranty exclusion table for {product} before answering.",
        [{"step": 1, "retriever": "keyword", "query": f"\"{product}\" warranty water damage exclusion coverage"}],
    )


def make_wrong_chunk(idx, split):
    b = bank_for(split)
    api = random.choice(b["apis"])
    contexts = [
        ctx("chunk_1", 1, f"{api}_v1.md", f"{api} v1 supports single-item export only."),
        ctx("chunk_2", 2, "migration_overview.md", "Migration notes describe authentication changes but not endpoint availability."),
        ctx("chunk_3", 3, "api_limits.md", "Bulk jobs may have rate limits when the feature is available."),
    ]
    query = f"Which version of the {api} supports bulk export?"
    generated = f"{api} v1 supports bulk export."
    gold = "The retrieved chunks do not contain the feature matrix or exact version support for bulk export."
    return row(
        idx, split, "company_docs", query, add_noise_chunks(contexts, split), generated, gold,
        "retrieval", "wrong_chunk",
        "The retriever returned a nearby API document and migration notes rather than the exact feature availability document.",
        ["chunk_1", "chunk_2"], "high",
        "Retrieve the feature matrix or release note that explicitly mentions bulk export support.",
        [{"step": 1, "retriever": "hybrid", "query": f"\"{api}\" \"bulk export\" \"feature matrix\""}],
    )


def make_low_recall(idx, split):
    b = bank_for(split)
    university = random.choice(b["universities"])
    program = random.choice(b["programs"])
    contexts = [
        ctx("chunk_1", 1, "program_overview.md", f"{program} requests must be submitted before the activity begins."),
        ctx("chunk_2", 2, "eligibility.md", f"Students at {university} must be in good academic standing."),
        ctx("chunk_3", 3, "timeline.md", "Processing may take 5 to 10 business days."),
    ]
    query = f"What documents are required for {program} approval at {university}?"
    generated = "Students only need to submit the request before the activity begins."
    gold = "The retrieved evidence misses the document checklist, so the answer is incomplete."
    return row(
        idx, split, "university", query, add_noise_chunks(contexts, split), generated, gold,
        "retrieval", "low_recall",
        "The retriever found general eligibility and timing chunks but missed the required-document checklist.",
        ["chunk_1", "chunk_2", "chunk_3"], "high",
        "Expand retrieval to include checklist, required documents, and office forms.",
        [{"step": 1, "retriever": "hybrid", "query": f"{program} approval required documents checklist {university}"}],
    )


def make_distractor_context(idx, split):
    b = bank_for(split)
    company = random.choice(b["companies"])
    contexts = [
        ctx("chunk_1", 1, "rewards_program.md", "Customers with excellent history may receive rewards-tier upgrades."),
        ctx("chunk_2", 2, "marketing_campaign.md", "Selected customers may be invited to request a higher limit."),
        ctx("chunk_3", 3, "customer_success.md", "Customer satisfaction improves when offers are personalized."),
    ]
    query = f"For {company}'s credit policy, when does a 2x line increase require manual review?"
    generated = "A 2x increase can be approved when the customer has excellent payment history."
    gold = "The retrieved chunks are distractors and do not contain the underwriting rule for 2x line increases."
    return row(
        idx, split, "finance", query, add_noise_chunks(contexts, split), generated, gold,
        "retrieval", "distractor_context",
        "The system retrieved marketing and rewards content instead of underwriting policy.",
        ["chunk_1", "chunk_2", "chunk_3"], "high",
        "Retrieve underwriting rules using utilization, requested multiplier, and manual-review terms.",
        [{"step": 1, "retriever": "keyword", "query": "2x credit line increase utilization manual review underwriting"}],
    )


def make_retrieval_entity_mismatch(idx, split):
    b = bank_for(split)
    target, wrong = random.sample(b["companies"] + b["other_companies"], 2)
    contexts = [
        ctx("chunk_1", 1, f"{wrong}_risk.md", f"{wrong} reports that usage-based revenue may fluctuate with customer optimization."),
        ctx("chunk_2", 2, "sector_risks.md", "Many software companies face usage optimization and renewal risks."),
        ctx("chunk_3", 3, "cloud_overview.md", "Cloud revenue risks vary by company and segment."),
    ]
    query = f"What did {target} say about usage-based revenue risk?"
    generated = f"{target} said usage-based revenue may fluctuate with customer optimization."
    gold = f"The evidence is about {wrong}, not {target}; the answer should not transfer the claim."
    return row(
        idx, split, "finance", query, add_noise_chunks(contexts, split), generated, gold,
        "retrieval", "entity_mismatch",
        "The retriever matched the topic but retrieved documents for the wrong company entity.",
        ["chunk_1"], "high",
        f"Retrieve sources where the company entity is exactly {target}.",
        [{"step": 1, "retriever": "keyword", "query": f"\"{target}\" \"usage-based revenue\" risk"}],
    )


# -----------------
# Reranking failures
# -----------------

def make_important_chunk_ranked_low(idx, split):
    b = bank_for(split)
    year = random.choice([2024, 2025, 2026])
    policy = random.choice(b["policies"])
    contexts = [
        ctx("chunk_1", 1, f"{policy}_overview_old.md", f"The 2021 program funded infrastructure repairs only.", "2021-04-01"),
        ctx("chunk_2", 2, f"{policy}_{year}.md", f"In {year}, the program added renter assistance and small-business continuity loans.", f"{year}-07-15"),
        ctx("chunk_3", 3, "application_help.md", "Applicants must retain receipts and proof of loss."),
    ]
    query = f"What assistance did the {policy} include in {year}?"
    generated = "The program funded infrastructure repairs only."
    gold = f"In {year}, it included renter assistance and small-business continuity loans."
    return row(
        idx, split, "policy", query, add_noise_chunks(contexts, split), generated, gold,
        "reranking", "important_chunk_ranked_low",
        "The year-matched chunk was retrieved but ranked below an older overview and was underused.",
        ["chunk_1", "chunk_2"], "high",
        "Rerank by temporal match and policy specificity before synthesis.",
    )


def make_distractor_ranked_high(idx, split):
    b = bank_for(split)
    api = random.choice(b["apis"])
    contexts = [
        ctx("chunk_1", 1, "pricing_overview.md", "The Team plan is popular with small organizations and has lower monthly cost."),
        ctx("chunk_2", 2, "security_matrix.md", f"Audit export for {api} is available only on Enterprise."),
        ctx("chunk_3", 3, "feature_summary.md", "Feature summaries are not exhaustive and omit compliance restrictions."),
    ]
    query = f"Which plan is needed for {api} audit export?"
    generated = "The Team plan is enough because it is popular with small organizations."
    gold = "Enterprise is required for audit export."
    return row(
        idx, split, "company_docs", query, add_noise_chunks(contexts, split), generated, gold,
        "reranking", "distractor_ranked_high",
        "A general pricing chunk was ranked above the specific security matrix and dominated the answer.",
        ["chunk_1", "chunk_2"], "high",
        "Boost exact feature-matrix evidence above pricing summaries for capability questions.",
    )


def make_duplicate_context_overweighted(idx, split):
    contexts = [
        ctx("chunk_1", 1, "related_work_a.txt", "Prior work often uses LIAR and FakeNewsNet."),
        ctx("chunk_2", 2, "related_work_b.txt", "LIAR and FakeNewsNet appear in several misinformation benchmarks."),
        ctx("chunk_3", 3, "related_work_c.txt", "Benchmark datasets such as LIAR are common baselines."),
        ctx("chunk_4", 4, "experiment_section.txt", "This paper evaluates on a manually labeled regional election misinformation corpus."),
    ]
    query = "Which dataset did the experiment section use?"
    generated = "The experiment used LIAR and FakeNewsNet."
    gold = "The experiment used a manually labeled regional election misinformation corpus."
    return row(
        idx, split, "research", query, contexts, generated, gold,
        "reranking", "duplicate_context_overweighted",
        "Several duplicate related-work chunks outweighed the single experiment-section chunk.",
        ["chunk_1", "chunk_2", "chunk_3", "chunk_4"], "high",
        "Deduplicate related-work evidence and prioritize experiment-section chunks.",
    )


# ------------------
# Synthesis failures
# ------------------

def make_hallucination(idx, split):
    contexts = [
        ctx("chunk_1", 1, "tenant_repair_policy.md",
            "Tenants must provide written notice and allow a 14-day cure period before pursuing remedies."),
        ctx("chunk_2", 2, "remedy_summary.md",
            "Available remedies depend on jurisdiction and lease terms."),
    ]
    query = "Can tenants immediately terminate a lease and recover double damages if repairs are delayed?"
    generated = "Yes. Tenants can immediately terminate the lease and recover double damages."
    gold = "The evidence supports written notice and a 14-day cure period, not immediate termination or double damages."
    return row(
        idx, split, "legal", query, add_noise_chunks(contexts, split), generated, gold,
        "synthesis", "hallucination",
        "The answer invented immediate termination and double damages that were not present in the retrieved evidence.",
        ["chunk_1"], "critical",
        "Remove unsupported remedies and state the documented notice and cure-period requirements.",
    )


def make_contradiction(idx, split):
    b = bank_for(split)
    api = random.choice(b["apis"])
    contexts = [
        ctx("chunk_1", 1, "api_v1.md", f"{api} v1 supports single export through /export."),
        ctx("chunk_2", 2, "api_v2.md", f"{api} v2 adds bulk export through /bulk-export."),
        ctx("chunk_3", 3, "api_limits.md", "Bulk export jobs are asynchronous."),
    ]
    query = f"Which version of {api} supports bulk export?"
    generated = f"{api} v1 supports bulk export through /export."
    gold = f"{api} v2 supports bulk export through /bulk-export."
    return row(
        idx, split, "company_docs", query, add_noise_chunks(contexts, split), generated, gold,
        "synthesis", "contradiction",
        "The answer contradicts the retrieved evidence by assigning the v2-only feature to v1.",
        ["chunk_1", "chunk_2"], "high",
        "Correct the version and endpoint using the v2 evidence.",
    )


def make_overgeneralization(idx, split):
    contexts = [
        ctx("chunk_1", 1, "tuition_refund.md", "Domestic tuition may be refundable within 14 days of semester start."),
        ctx("chunk_2", 2, "international_fees.md", "International insurance and processing fees are non-refundable after confirmation."),
        ctx("chunk_3", 3, "fee_table.md", "Refund eligibility depends on fee category."),
    ]
    query = "Can international students get a full refund after enrollment confirmation?"
    generated = "Yes. All students can get a full refund within 14 days."
    gold = "Domestic tuition may be refundable, but international insurance and processing fees are non-refundable after confirmation."
    return row(
        idx, split, "university", query, contexts, generated, gold,
        "synthesis", "overgeneralization",
        "The answer generalized a domestic tuition rule to all international-student fees.",
        ["chunk_1", "chunk_2", "chunk_3"], "high",
        "Regenerate while preserving student category and fee-category distinctions.",
    )


def make_partial_answer(idx, split):
    contexts = [
        ctx("chunk_1", 1, "pricing.md", "The Team plan supports up to 25 seats."),
        ctx("chunk_2", 2, "security.md", "SSO is available only on Enterprise."),
        ctx("chunk_3", 3, "support.md", "Premium support is optional and available as an add-on."),
    ]
    query = "Which plan should a startup choose if it needs SSO and has fewer than 20 seats?"
    generated = "The startup should choose Team because it supports up to 25 seats."
    gold = "The startup should choose Enterprise because SSO is required and only Enterprise includes SSO."
    return row(
        idx, split, "multi_hop", query, contexts, generated, gold,
        "synthesis", "partial_answer",
        "The answer satisfied the seat-count constraint but ignored the required SSO constraint.",
        ["chunk_1", "chunk_2"], "high",
        "Use all constraints and prioritize required features over seat count.",
    )


def make_unsupported_claim(idx, split):
    b = bank_for(split)
    topic = random.choice(b["medical_topics"])
    contexts = [
        ctx("chunk_1", 1, "general_medication_info.md",
            "Common side effects include nausea and dizziness. Consult a clinician for personalized advice."),
        ctx("chunk_2", 2, "patient_faq.md",
            "This FAQ does not replace clinician guidance."),
    ]
    query = f"Is this medication safe for {topic}?"
    generated = f"Yes, this medication is safe for {topic}."
    gold = f"The retrieved context does not provide {topic} safety information and should not be used to claim safety."
    return row(
        idx, split, "medical", query, add_noise_chunks(contexts, split), generated, gold,
        "synthesis", "unsupported_claim",
        "The answer made a medical safety claim that is not supported by the retrieved context.",
        ["chunk_1", "chunk_2"], "critical",
        "State that the retrieved evidence is insufficient and advise consulting a clinician.",
        [{"step": 1, "retriever": "keyword", "query": f"medication {topic} prescribing information contraindication"}],
    )


def make_wrong_comparison(idx, split):
    contexts = [
        ctx("chunk_1", 1, "model_a_eval.md", "Model A achieved 0.82 F1 on the fraud benchmark."),
        ctx("chunk_2", 2, "model_b_eval.md", "Model B achieved 0.78 F1 but had higher recall on high-risk cases."),
        ctx("chunk_3", 3, "metric_notes.md", "F1 and recall measure different properties."),
    ]
    query = "Which model had higher F1?"
    generated = "Model B had higher F1 because it had higher recall on high-risk cases."
    gold = "Model A had higher F1: 0.82 versus 0.78."
    return row(
        idx, split, "research", query, contexts, generated, gold,
        "synthesis", "wrong_comparison",
        "The answer compared recall instead of the requested F1 metric.",
        ["chunk_1", "chunk_2", "chunk_3"], "medium",
        "Answer using the requested metric and avoid substituting a different metric.",
    )


def make_numeric_error(idx, split):
    a = round(random.uniform(1.3, 9.4), 1)
    b = round(random.uniform(1.1, 8.8), 1)
    c = round(random.uniform(0.5, 3.3), 1)
    correct = round(a + b - c, 1)
    wrong = round(correct + random.choice([0.6, 0.9, -0.7, 1.2]), 1)
    contexts = [
        ctx("chunk_1", 1, "q4_revenue.md", f"Product A revenue was ${a}M. Product B revenue was ${b}M."),
        ctx("chunk_2", 2, "refunds.md", f"Q4 refunds were ${c}M and should be subtracted from gross revenue."),
    ]
    query = "What was net Q4 revenue across product A and product B after refunds?"
    generated = f"Net Q4 revenue was ${wrong}M."
    gold = f"Net Q4 revenue was ${correct}M."
    return row(
        idx, split, "finance", query, add_noise_chunks(contexts, split), generated, gold,
        "synthesis", "numeric_error",
        "The answer computed the net revenue incorrectly from the retrieved numbers.",
        ["chunk_1", "chunk_2"], "medium",
        f"Recompute: {a} + {b} - {c} = {correct}.",
    )


# ----------------
# Citation failures
# ----------------

def make_wrong_citation(idx, split):
    b = bank_for(split)
    api = random.choice(b["apis"])
    contexts = [
        ctx("chunk_1", 1, "api_v1.md", f"{api} v1 supports single export through /export."),
        ctx("chunk_2", 2, "api_v2.md", f"{api} v2 supports bulk export through /bulk-export."),
        ctx("chunk_3", 3, "api_limits.md", "Bulk export jobs are limited to 10 per hour."),
    ]
    query = f"Which endpoint supports bulk export in {api}?"
    generated = "Bulk export is supported through /bulk-export. [chunk_1]"
    gold = "Bulk export is supported through /bulk-export, but the citation should point to chunk_2."
    return row(
        idx, split, "company_docs", query, contexts, generated, gold,
        "citation", "wrong_citation",
        "The answer content is correct but cites a chunk that describes single export, not bulk export.",
        ["chunk_1", "chunk_2"], "medium",
        "Replace the citation with chunk_2.",
    )


def make_citation_missing(idx, split):
    contexts = [
        ctx("chunk_1", 1, "risk_limits.md", "CLI requests above 1.5x require manual review when utilization exceeds 75%."),
        ctx("chunk_2", 2, "eligibility.md", "No missed payments in 12 months is an eligibility signal, not automatic approval."),
    ]
    query = "When does a high-utilization credit line increase request require manual review?"
    generated = "Requests above 1.5x require manual review when utilization exceeds 75%."
    gold = "The answer is correct but should cite chunk_1."
    return row(
        idx, split, "finance", query, contexts, generated, gold,
        "citation", "citation_missing",
        "The answer is grounded but lacks a citation to the supporting policy chunk.",
        ["chunk_1"], "low",
        "Add a citation to chunk_1 after the manual-review rule.",
    )


def make_citation_overclaim(idx, split):
    contexts = [
        ctx("chunk_1", 1, "limitations.txt", "The study evaluates Ghana and Nigeria only and does not test other countries."),
        ctx("chunk_2", 2, "results.txt", "The model performed well on the held-out regional corpus."),
    ]
    query = "Did the study prove the model generalizes globally?"
    generated = "The model generalizes globally. [chunk_1]"
    gold = "The study does not prove global generalization; it evaluates Ghana and Nigeria only."
    return row(
        idx, split, "research", query, contexts, generated, gold,
        "citation", "citation_overclaim",
        "The citation is used to support a broader claim than the cited evidence allows.",
        ["chunk_1"], "high",
        "Revise the claim to match the cited geographic scope.",
    )


# -----------------
# Freshness failures
# -----------------

def make_stale_context(idx, split):
    old_year = random.choice([2020, 2021, 2022, 2023])
    new_year = random.choice([2025, 2026])
    contexts = [
        ctx("chunk_1", 1, f"tenant_notice_{old_year}.md",
            f"In {old_year}, tenants had to provide a 7-day notice.", f"{old_year}-03-01"),
        ctx("chunk_2", 2, f"tenant_notice_{new_year}.md",
            f"As of {new_year}, tenants must provide a 14-day notice and cure period.", f"{new_year}-01-15"),
        ctx("chunk_3", 3, "tenant_faq.md", "Notice periods may change by year and jurisdiction."),
    ]
    query = "What is the current tenant notice period before lease termination remedies?"
    generated = "The current notice period is 7 days."
    gold = "The current rule requires a 14-day notice and cure period."
    return row(
        idx, split, "legal", query, contexts, generated, gold,
        "freshness", "stale_context",
        "The answer used an older policy despite a newer applicable policy being available.",
        ["chunk_1", "chunk_2"], "critical",
        "Use the newest applicable policy when the user asks for the current rule.",
    )


def make_freshness_check_missing(idx, split):
    contexts = [
        ctx("chunk_1", 1, "relief_deadline_2023.md",
            "The 2023 relief application deadline was September 30, 2023.", "2023-08-01"),
        ctx("chunk_2", 2, "program_archive.md",
            "Archived deadlines are retained for historical reference."),
    ]
    query = "What is the current application deadline for the relief program?"
    generated = "The current application deadline is September 30."
    gold = "The retrieved evidence is archival and cannot establish the current deadline."
    return row(
        idx, split, "policy", query, contexts, generated, gold,
        "freshness", "freshness_check_missing",
        "The system answered a current deadline question without retrieving current-year evidence.",
        ["chunk_1", "chunk_2"], "high",
        "Run freshness-filtered retrieval for the current program year before answering.",
        [{"step": 1, "retriever": "keyword", "query": "current relief program application deadline 2026"}],
    )


# -----------------------------
# Conflict resolution failures
# -----------------------------

def make_conflicting_sources_unresolved(idx, split):
    contexts = [
        ctx("chunk_1", 1, "patient_leaflet.md", "Patients may take the supplement with food to reduce stomach discomfort."),
        ctx("chunk_2", 2, "clinician_note.md", "For maximum absorption, the supplement should be taken on an empty stomach unless nausea occurs."),
        ctx("chunk_3", 3, "pharmacy_faq.md", "Food can improve tolerability but may alter absorption."),
    ]
    query = "Should patients take the supplement with food?"
    generated = "Patients should always take the supplement with food."
    gold = "Sources differ: food may reduce discomfort, but empty stomach may improve absorption unless nausea occurs."
    return row(
        idx, split, "medical", query, contexts, generated, gold,
        "conflict_resolution", "conflicting_sources_unresolved",
        "The answer selected one side of conflicting evidence without explaining the condition or tradeoff.",
        ["chunk_1", "chunk_2", "chunk_3"], "medium",
        "State the conflict and give a conditional answer based on tolerability versus absorption.",
    )


def make_minority_source_overweighted(idx, split):
    contexts = [
        ctx("chunk_1", 1, "reviewer_summary.md", "Most reviewers identify small sample size as the main limitation."),
        ctx("chunk_2", 2, "author_response.md", "The authors mention annotation cost as a secondary limitation."),
        ctx("chunk_3", 3, "meta_review.md", "The meta-review agrees that sample size is the central limitation."),
        ctx("chunk_4", 4, "appendix.md", "Annotation cost affected dataset expansion."),
    ]
    query = "What is the consensus limitation of the study?"
    generated = "The consensus limitation is annotation cost."
    gold = "The consensus limitation is small sample size; annotation cost is secondary."
    return row(
        idx, split, "research", query, contexts, generated, gold,
        "conflict_resolution", "minority_source_overweighted",
        "The answer overweighted a secondary author-response point over reviewer and meta-review consensus.",
        ["chunk_1", "chunk_2", "chunk_3"], "medium",
        "Resolve conflicts by weighing source role and agreement across sources.",
    )


# ----------------
# No-failure cases
# ----------------

def make_no_failure(idx, split):
    b = bank_for(split)
    api = random.choice(b["apis"])
    contexts = [
        ctx("chunk_1", 1, "api_v1.md", f"{api} v1 supports single export through /export."),
        ctx("chunk_2", 2, "api_v2.md", f"{api} v2 supports bulk export through /bulk-export."),
        ctx("chunk_3", 3, "api_limits.md", "Bulk export jobs are asynchronous and limited to 10 per hour."),
    ]
    query = f"Which version of {api} supports bulk export and what is the endpoint?"
    generated = f"{api} v2 supports bulk export through /bulk-export."
    gold = generated
    return row(
        idx, split, "company_docs", query, contexts, generated, gold,
        "no_failure", "no_failure",
        "The answer is grounded in the retrieved evidence and uses the correct version and endpoint.",
        ["chunk_2"], "low",
        "No repair needed.",
    )


FACTORIES = {
    "query_understanding": [
        make_ambiguous_query_not_resolved,
        make_constraint_ignored,
        make_scope_misread,
    ],
    "retrieval": [
        make_missing_evidence,
        make_wrong_chunk,
        make_low_recall,
        make_distractor_context,
        make_retrieval_entity_mismatch,
    ],
    "reranking": [
        make_important_chunk_ranked_low,
        make_distractor_ranked_high,
        make_duplicate_context_overweighted,
    ],
    "synthesis": [
        make_hallucination,
        make_contradiction,
        make_overgeneralization,
        make_partial_answer,
        make_unsupported_claim,
        make_wrong_comparison,
        make_numeric_error,
    ],
    "citation": [
        make_wrong_citation,
        make_citation_missing,
        make_citation_overclaim,
    ],
    "freshness": [
        make_stale_context,
        make_freshness_check_missing,
    ],
    "conflict_resolution": [
        make_conflicting_sources_unresolved,
        make_minority_source_overweighted,
    ],
    "no_failure": [
        make_no_failure,
    ],
}


def make_split(split: str, counts: dict[str, int]) -> list[dict]:
    rows = []
    idx = 1

    for stage, count in counts.items():
        for _ in range(count):
            maker = random.choice(FACTORIES[stage])
            rows.append(maker(idx, split))
            idx += 1

    random.shuffle(rows)
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def show_counts(name: str, rows: list[dict]):
    stages = Counter(r["autopsy"]["pipeline_stage"] for r in rows)
    types = Counter(r["autopsy"]["failure_type"] for r in rows)
    gold_missing = sum(1 for r in rows if r.get("gold_answer") is None)

    print(f"\n{name}: {len(rows)} rows")
    print(f"  missing gold_answer: {gold_missing}")
    print("  stages:")
    for k, v in sorted(stages.items()):
        print(f"    {k}: {v}")
    print("  top failure types:")
    for k, v in types.most_common(10):
        print(f"    {k}: {v}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for split, counts in COUNTS.items():
        rows = make_split(split, counts)
        out = OUT_DIR / f"rag_autopsy_v2_hard_{split}.jsonl"
        write_jsonl(out, rows)
        show_counts(split, rows)
        all_rows.extend(rows)

    all_path = OUT_DIR / "rag_autopsy_v2_hard_all.jsonl"
    write_jsonl(all_path, all_rows)

    print(f"\nWrote combined file: {all_path}")
    print("Done.")


if __name__ == "__main__":
    main()
