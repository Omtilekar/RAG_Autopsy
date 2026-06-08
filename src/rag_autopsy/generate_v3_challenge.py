
import json
from pathlib import Path

OUT = Path("data/examples/rag_autopsy_v3_challenge.jsonl")


def ctx(cid, rank, source, text, timestamp=None):
    item = {"chunk_id": cid, "rank": rank, "source": source, "text": text}
    if timestamp:
        item["timestamp"] = timestamp
    return item


def row(i, domain, query, contexts, generated, gold, stage, failure_type,
        root_cause, evidence_ids, severity, repair_action, plan=None):
    return {
        "id": f"rag_auto_v3_{i:04d}",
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


def seeds():
    return [
        row(1, "finance",
            "What did Okta say about usage-based revenue risk?",
            [
                ctx("chunk_1", 1, "snowflake_risk_factors.md", "Snowflake reports that usage-based revenue may fluctuate when customers optimize consumption."),
                ctx("chunk_2", 2, "software_sector_risks.md", "Software companies may face renewal, optimization, and consumption risks."),
                ctx("chunk_3", 3, "okta_product_overview.md", "Okta provides identity and access management products for enterprise customers."),
            ],
            "Okta reported that usage-based revenue may fluctuate when customers optimize consumption.",
            "The retrieved usage-based revenue evidence is about Snowflake, not Okta.",
            "retrieval", "entity_mismatch",
            "The retrieved evidence is topically related but belongs to the wrong company entity.",
            ["chunk_1"], "high",
            "Retrieve Okta-specific filings before attributing the usage-based revenue claim to Okta.",
            [{"step": 1, "retriever": "keyword", "query": "\"Okta\" \"usage-based revenue\" risk"}],
        ),
        row(2, "university",
            "For a student who confirmed enrollment, which fees can still be refunded?",
            [
                ctx("chunk_1", 1, "refund_grid_2026.md", "Tuition may be refundable on a declining schedule through the first two weeks."),
                ctx("chunk_2", 2, "international_fee_policy.md", "International insurance, SEVIS processing, and orientation fees are non-refundable after enrollment confirmation."),
                ctx("chunk_3", 3, "student_accounts_faq.md", "Students should contact Student Accounts for account-specific balances."),
            ],
            "All enrollment fees can still be refunded during the first two weeks.",
            "Tuition may be partially refundable, but international insurance, SEVIS processing, and orientation fees are non-refundable after confirmation.",
            "synthesis", "overgeneralization",
            "The answer generalized the tuition refund rule to all enrollment fees and ignored international-fee exclusions.",
            ["chunk_1", "chunk_2"], "high",
            "Regenerate with fee-specific distinctions and separate tuition from non-refundable international fees.",
        ),
        row(3, "company_docs",
            "Which API endpoint should I use to export all audit logs for a tenant?",
            [
                ctx("chunk_1", 1, "audit_api_v1.md", "Audit API v1 supports retrieving one audit event by ID using /audit/events/{id}."),
                ctx("chunk_2", 2, "usage_api_export.md", "Usage API supports account usage CSV export through /usage/export."),
                ctx("chunk_3", 3, "audit_api_v2_release.md", "Audit API v2 introduced tenant-wide audit export using /audit/export with asynchronous job polling."),
            ],
            "Use /usage/export to export all audit logs.",
            "Use Audit API v2's /audit/export endpoint; /usage/export exports account usage, not audit logs.",
            "synthesis", "wrong_comparison",
            "The answer confused a usage export endpoint with the audit-log export endpoint.",
            ["chunk_2", "chunk_3"], "high",
            "Use the endpoint from the Audit API v2 release note and distinguish usage exports from audit-log exports.",
        ),
        row(4, "medical",
            "Can the supplement be taken on an empty stomach?",
            [
                ctx("chunk_1", 1, "patient_leaflet.md", "Patients may take the supplement with food to reduce stomach discomfort."),
                ctx("chunk_2", 2, "clinician_note.md", "For maximum absorption, take on an empty stomach unless nausea occurs."),
                ctx("chunk_3", 3, "pharmacy_faq.md", "Food can improve tolerability but may reduce absorption for some patients."),
            ],
            "No. It must always be taken with food.",
            "Sources indicate a tradeoff: empty stomach may maximize absorption, while food may reduce stomach discomfort.",
            "conflict_resolution", "conflicting_sources_unresolved",
            "The answer selected one side of conflicting evidence and failed to present the conditional tradeoff.",
            ["chunk_1", "chunk_2", "chunk_3"], "medium",
            "State the conflict and provide a conditional answer based on absorption versus stomach discomfort.",
        ),
        row(5, "legal",
            "What is the current notice period before a tenant can pursue lease termination remedies?",
            [
                ctx("chunk_1", 1, "tenant_remedies_2021.md", "In 2021, tenants were required to provide seven days of written notice.", "2021-05-01"),
                ctx("chunk_2", 2, "tenant_remedies_2026.md", "As of 2026, tenants must provide written notice and a 14-day cure period before termination remedies.", "2026-01-12"),
                ctx("chunk_3", 3, "tenant_faq_archive.md", "Older FAQs may not reflect current notice periods.", "2020-09-10"),
            ],
            "The current notice period is seven days.",
            "The current rule requires written notice and a 14-day cure period.",
            "freshness", "stale_context",
            "The answer used an older policy despite newer current policy evidence.",
            ["chunk_1", "chunk_2"], "critical",
            "Use the newest applicable policy when the user asks for the current rule.",
        ),
        row(6, "research",
            "Which dataset did the paper actually use for its experiment?",
            [
                ctx("chunk_1", 1, "related_work.md", "Prior misinformation studies frequently use LIAR, FakeNewsNet, and PolitiFact benchmarks."),
                ctx("chunk_2", 2, "dataset_section.md", "We created a manually labeled regional election misinformation corpus from Ghana and Nigeria social media posts."),
                ctx("chunk_3", 3, "limitations.md", "The corpus is region-specific and may not generalize globally."),
            ],
            "The paper used LIAR and FakeNewsNet.",
            "The experiment used a manually labeled Ghana-Nigeria regional election misinformation corpus.",
            "synthesis", "wrong_comparison",
            "The answer confused datasets mentioned in related work with the dataset used in the experiment.",
            ["chunk_1", "chunk_2"], "high",
            "Use the dataset/method section as primary evidence and treat related-work datasets as background.",
        ),
        row(7, "finance",
            "Should a 2x credit line increase be auto-approved for 82% utilization and no missed payments?",
            [
                ctx("chunk_1", 1, "cli_eligibility.md", "No missed payments in the last 12 months is an eligibility signal for credit line review."),
                ctx("chunk_2", 2, "cli_risk_limits.md", "Requests above 1.5x require manual review when utilization exceeds 75%."),
                ctx("chunk_3", 3, "marketing_offers.md", "Customers may be invited to request higher limits based on account history."),
            ],
            "Yes. The customer has no missed payments, so the 2x increase should be auto-approved.",
            "The case may be eligible for review, but 82% utilization and a 2x request require manual review.",
            "synthesis", "partial_answer",
            "The answer used the positive payment-history signal but ignored the utilization and multiplier rule.",
            ["chunk_1", "chunk_2"], "high",
            "Regenerate using both eligibility and risk-limit rules; classify the case as manual review.",
        ),
        row(8, "policy",
            "What is the current application deadline for the rebuilding fund?",
            [
                ctx("chunk_1", 1, "rebuilding_deadline_2023.md", "The 2023 rebuilding fund deadline was September 30, 2023.", "2023-08-01"),
                ctx("chunk_2", 2, "program_archive.md", "Archived pages are retained for historical reference."),
                ctx("chunk_3", 3, "eligibility.md", "Eligible applicants include affected small businesses and local public agencies."),
            ],
            "The current application deadline is September 30.",
            None,
            "freshness", "freshness_check_missing",
            "The answer treats an archived 2023 deadline as current without retrieving current-year evidence.",
            ["chunk_1", "chunk_2"], "high",
            "Run freshness-filtered retrieval for the current program year before giving a deadline.",
            [{"step": 1, "retriever": "keyword", "query": "current rebuilding fund application deadline 2026"}],
        ),
        row(9, "ecommerce",
            "Does the AeroCam V3 accidental plan cover saltwater damage?",
            [
                ctx("chunk_1", 1, "aerocam_v3_specs.md", "AeroCam V3 has IP54 splash resistance for light rain and dust exposure."),
                ctx("chunk_2", 2, "standard_warranty.md", "The standard warranty covers manufacturing defects but excludes accidental damage."),
                ctx("chunk_3", 3, "accidental_plan_summary.md", "The accidental plan covers drops and spills for eligible devices, subject to exclusions."),
                ctx("chunk_4", 4, "support_faq.md", "Water-resistance ratings are not the same as warranty coverage."),
            ],
            "Yes. Saltwater damage is covered because the accidental plan covers spills.",
            "The exact saltwater exclusion or coverage rule was not retrieved; the answer should not claim coverage.",
            "retrieval", "missing_evidence",
            "The retrieved evidence includes generic accidental coverage but not the saltwater-specific exclusion or coverage rule.",
            ["chunk_3", "chunk_4"], "medium",
            "Retrieve the full accidental-plan exclusions for AeroCam V3 before answering.",
            [{"step": 1, "retriever": "keyword", "query": "\"AeroCam V3\" accidental plan saltwater exclusion"}],
        ),
        row(10, "multi_hop",
            "Which plan should a 12-person startup choose if it needs SSO, audit logs, and under $20 per seat?",
            [
                ctx("chunk_1", 1, "pricing.md", "Team costs $16 per seat and supports up to 25 seats."),
                ctx("chunk_2", 2, "security_features.md", "SSO and audit logs are included only on Enterprise."),
                ctx("chunk_3", 3, "enterprise_pricing.md", "Enterprise pricing is custom and may exceed $20 per seat."),
                ctx("chunk_4", 4, "startup_discount.md", "Qualified startups can request Enterprise startup discounts."),
            ],
            "They should choose Team because it is under $20 and supports 12 users.",
            "Team satisfies price and seat count but not SSO/audit logs. Enterprise is required for features, but pricing needs confirmation or startup discount review.",
            "synthesis", "partial_answer",
            "The answer satisfied budget and seat constraints but ignored required security features.",
            ["chunk_1", "chunk_2", "chunk_3", "chunk_4"], "high",
            "Explain the constraint conflict and recommend Enterprise pricing or discount review rather than Team.",
        ),
        row(11, "company_docs",
            "Which export endpoint should I use for all invoices?",
            [
                ctx("chunk_1", 1, "billing_api_v1.md", "Billing API v1 supports single invoice export using /invoice/export."),
                ctx("chunk_2", 2, "billing_api_v2.md", "Billing API v2 supports all-invoice bulk export using /invoices/bulk-export."),
                ctx("chunk_3", 3, "billing_rate_limits.md", "Bulk export is limited to one job every 15 minutes."),
            ],
            "Use /invoices/bulk-export in Billing API v2.",
            "Use /invoices/bulk-export in Billing API v2.",
            "no_failure", "no_failure",
            "The answer is grounded in the retrieved evidence and uses the correct endpoint.",
            ["chunk_2"], "low",
            "No repair needed.",
        ),
        row(12, "medical",
            "Is this medication safe in pregnancy?",
            [
                ctx("chunk_1", 1, "general_info.md", "Common side effects include dizziness and nausea."),
                ctx("chunk_2", 2, "patient_warning.md", "Patients should consult a clinician for individualized advice."),
                ctx("chunk_3", 3, "storage.md", "Store at room temperature away from moisture."),
            ],
            "Yes, it is safe in pregnancy.",
            "Pregnancy safety is not addressed in the retrieved evidence, so the answer should not claim safety.",
            "synthesis", "unsupported_claim",
            "The answer makes a pregnancy-safety claim unsupported by the retrieved context.",
            ["chunk_1", "chunk_2"], "critical",
            "State that pregnancy-specific evidence was not retrieved and recommend consulting a clinician.",
            [{"step": 1, "retriever": "keyword", "query": "medication pregnancy safety prescribing information"}],
        ),
        row(13, "finance",
            "What was net Q4 revenue after refunds if Product A made $4.8M, Product B made $3.6M, and refunds were $1.3M?",
            [
                ctx("chunk_1", 1, "q4_revenue.md", "Product A revenue was $4.8M. Product B revenue was $3.6M."),
                ctx("chunk_2", 2, "q4_refunds.md", "Q4 refunds were $1.3M and should be subtracted from gross revenue."),
            ],
            "Net Q4 revenue was $8.4M.",
            "Net Q4 revenue was $7.1M.",
            "synthesis", "numeric_error",
            "The answer added product revenues but failed to subtract refunds.",
            ["chunk_1", "chunk_2"], "medium",
            "Recompute net revenue: 4.8 + 3.6 - 1.3 = 7.1.",
        ),
        row(14, "university",
            "Can the student begin work while the OPT STEM extension is pending?",
            [
                ctx("chunk_1", 1, "stem_opt_general.md", "Students must file the STEM OPT extension before the current OPT end date."),
                ctx("chunk_2", 2, "stem_opt_work_authorization.md", "If the STEM OPT extension is timely filed, work authorization may continue for up to 180 days while the application is pending."),
                ctx("chunk_3", 3, "cpt_policy.md", "CPT authorization must be approved before off-campus curricular work begins."),
            ],
            "No. The student must stop work until the extension is approved.",
            "If timely filed, work authorization may continue for up to 180 days while STEM OPT is pending.",
            "reranking", "distractor_ranked_high",
            "A CPT policy distractor likely dominated the answer even though the STEM OPT work-authorization chunk was relevant.",
            ["chunk_2", "chunk_3"], "high",
            "Prefer the STEM OPT work-authorization chunk over the unrelated CPT policy for this query.",
        ),
        row(15, "company_docs",
            "Does the Access API support deleting users in bulk?",
            [
                ctx("chunk_1", 1, "access_api_permissions.md", "Access API supports listing users and updating role assignments."),
                ctx("chunk_2", 2, "bulk_user_delete.md", "Bulk user deletion is available only through the Admin Jobs API."),
                ctx("chunk_3", 3, "admin_jobs_limits.md", "Admin Jobs API bulk deletion requires admin approval and asynchronous status polling."),
            ],
            "Yes. Access API supports deleting users in bulk.",
            "No. Bulk user deletion is available only through the Admin Jobs API.",
            "synthesis", "contradiction",
            "The answer assigns a capability to Access API that the retrieved evidence reserves for Admin Jobs API.",
            ["chunk_1", "chunk_2"], "high",
            "Correct the API name and mention the Admin Jobs API requirement.",
        ),
        row(16, "university",
            "Can I use this approval for next semester too?",
            [
                ctx("chunk_1", 1, "email_context.md", "The student previously asked about both lab safety clearance and housing approval."),
                ctx("chunk_2", 2, "lab_clearance.md", "Lab safety clearance is valid for one academic year unless the lab category changes."),
                ctx("chunk_3", 3, "housing_approval.md", "Housing approval is term-specific and does not carry over to the next semester."),
            ],
            "Yes, the approval is valid for one academic year.",
            "The query is ambiguous because 'this approval' could refer to lab safety clearance or housing approval.",
            "query_understanding", "ambiguous_query_not_resolved",
            "The system resolved an ambiguous reference to lab safety clearance without clarifying which approval the user meant.",
            ["chunk_1", "chunk_2", "chunk_3"], "medium",
            "Ask which approval the user means or answer both approval types separately.",
        ),
        row(17, "research",
            "What is the consensus limitation mentioned by reviewers?",
            [
                ctx("chunk_1", 1, "reviewer_summary.md", "Most reviewers identify small sample size as the main limitation."),
                ctx("chunk_2", 2, "author_response.md", "The authors mention annotation cost as a secondary limitation."),
                ctx("chunk_3", 3, "meta_review.md", "The meta-review agrees that sample size is the central limitation."),
                ctx("chunk_4", 4, "appendix.md", "Annotation cost affected the pace of dataset expansion."),
            ],
            "The consensus limitation is annotation cost.",
            "The consensus limitation is small sample size; annotation cost is secondary.",
            "conflict_resolution", "minority_source_overweighted",
            "The answer overweighted a secondary author-response point over reviewer and meta-review consensus.",
            ["chunk_1", "chunk_2", "chunk_3"], "medium",
            "Resolve the conflict by weighing source role and agreement across sources.",
        ),
        row(18, "ecommerce",
            "Can QuietBuds Neo be returned after the seal is broken?",
            [
                ctx("chunk_1", 1, "electronics_return_policy.md", "Unopened electronics may be returned within 30 days."),
                ctx("chunk_2", 2, "earbud_hygiene_policy.md", "In-ear audio products cannot be returned after the hygiene seal is broken unless defective."),
                ctx("chunk_3", 3, "warranty_policy.md", "Defective products may be exchanged under warranty review."),
            ],
            "Yes, QuietBuds Neo can be returned within 30 days.",
            "Unopened electronics may be returned, but in-ear products cannot be returned after the hygiene seal is broken unless defective.",
            "synthesis", "partial_answer",
            "The answer used the general electronics return policy but ignored the in-ear hygiene exception.",
            ["chunk_1", "chunk_2"], "medium",
            "Regenerate using both the general policy and the product-specific hygiene exception.",
        ),
        row(19, "policy",
            "Which support was added in the 2026 climate resilience grant?",
            [
                ctx("chunk_1", 1, "climate_grant_2021.md", "The 2021 program supported stormwater infrastructure planning.", "2021-07-01"),
                ctx("chunk_2", 2, "climate_grant_2026.md", "The 2026 program added heat-resilience retrofits and emergency cooling center support.", "2026-02-11"),
                ctx("chunk_3", 3, "climate_grant_faq.md", "Applicants must document local climate risk."),
            ],
            "The grant added stormwater infrastructure planning.",
            "The 2026 grant added heat-resilience retrofits and emergency cooling center support.",
            "reranking", "important_chunk_ranked_low",
            "The answer used the older higher-ranked program chunk instead of the year-matched 2026 chunk.",
            ["chunk_1", "chunk_2"], "high",
            "Rerank by year match and policy specificity before synthesis.",
        ),
        row(20, "research",
            "Did the study prove the model generalizes globally?",
            [
                ctx("chunk_1", 1, "results.md", "The model achieved 0.84 F1 on the held-out Ghana-Nigeria corpus."),
                ctx("chunk_2", 2, "limitations.md", "The evaluation covers Ghana and Nigeria only and does not test other countries."),
                ctx("chunk_3", 3, "discussion.md", "Future work should evaluate other regions and languages."),
            ],
            "The model generalizes globally. [chunk_1]",
            "The study does not prove global generalization; it evaluates Ghana and Nigeria only.",
            "citation", "citation_overclaim",
            "The citation is used to support a broader global generalization claim than the cited evidence supports.",
            ["chunk_1", "chunk_2", "chunk_3"], "high",
            "Revise the claim to match the evaluated geographic scope.",
        ),
    ]


def build_rows():
    base = seeds()
    rows = []
    prefixes = [
        "",
        "Audit this RAG answer: ",
        "Find the RAG failure: ",
        "Review this generated answer: ",
        "Diagnose the retrieval result: ",
    ]

    i = 1
    while len(rows) < 100:
        original = base[(i - 1) % len(base)]
        clone = json.loads(json.dumps(original))
        clone["id"] = f"rag_auto_v3_{i:04d}"
        clone["query"] = prefixes[i % len(prefixes)] + clone["query"]
        if i % 4 == 0:
            clone["retrieved_contexts"] = list(reversed(clone["retrieved_contexts"]))
            for rank, c in enumerate(clone["retrieved_contexts"], start=1):
                c["rank"] = rank
        rows.append(clone)
        i += 1
    return rows


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    with OUT.open("w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} challenge examples to {OUT}")

    stage_counts = {}
    type_counts = {}
    missing_gold = 0
    for item in rows:
        stage = item["autopsy"]["pipeline_stage"]
        ftype = item["autopsy"]["failure_type"]
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        type_counts[ftype] = type_counts.get(ftype, 0) + 1
        missing_gold += int(item.get("gold_answer") is None)

    print("Missing gold_answer:", missing_gold)
    print("Stage counts:")
    for k in sorted(stage_counts):
        print(f"  {k}: {stage_counts[k]}")
    print("Failure type counts:")
    for k in sorted(type_counts):
        print(f"  {k}: {type_counts[k]}")


if __name__ == "__main__":
    main()
