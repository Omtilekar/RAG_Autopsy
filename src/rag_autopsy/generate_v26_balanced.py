import json
import random
from collections import Counter
from pathlib import Path


random.seed(2028)

V2_TRAIN = Path("data/examples/rag_autopsy_v2_hard_train.jsonl")
V25_TRAIN = Path("data/examples/rag_autopsy_v25_error_focused_train.jsonl")
OUT_RAW = Path("data/examples/rag_autopsy_v26_balanced_train.jsonl")

BOUNDARY_COUNT = 500
SEVERITY_COUNT = 500
MINIMAL_EVIDENCE_COUNT = 300
NO_FAILURE_COUNT = 300


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ctx(cid, rank, source, text, timestamp=None):
    item = {"chunk_id": cid, "rank": rank, "source": source, "text": text}
    if timestamp:
        item["timestamp"] = timestamp
    return item


def rerank(contexts):
    for rank, item in enumerate(contexts, start=1):
        item["rank"] = rank
    return contexts


def row(
    row_id,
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
        "id": row_id,
        "domain": domain,
        "query": query,
        "retrieved_contexts": rerank(contexts),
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


def add_noise(contexts, idx):
    noise = [
        ctx("chunk_noise_a", 0, "general_faq.md", "General FAQ content may omit product-specific restrictions."),
        ctx("chunk_noise_b", 0, "archive.md", "Archived pages are retained for historical reference and may be outdated.", "2022-04-01"),
        ctx("chunk_noise_c", 0, "overview.md", "Overview pages summarize common cases but do not resolve every exception."),
    ]
    random.shuffle(noise)
    target = 4 if idx % 2 else 5
    while len(contexts) < target and noise:
        contexts.append(noise.pop())
    return contexts


def clone_boundary_rows(rows):
    boundary_rows = [
        item for item in rows
        if str(item.get("id", "")).startswith("rag_auto_v25_")
    ]
    if len(boundary_rows) < BOUNDARY_COUNT:
        raise ValueError(
            f"Need at least {BOUNDARY_COUNT} V2.5 boundary rows; found {len(boundary_rows)}."
        )

    selected = boundary_rows[:BOUNDARY_COUNT]
    cloned = []
    for i, item in enumerate(selected, start=1):
        clone = json.loads(json.dumps(item))
        clone["id"] = f"rag_auto_v26_boundary_{i:06d}"
        cloned.append(clone)
    return cloned


def make_severity_contrast(i):
    variant = (i - 1) % 8
    rid = f"rag_auto_v26_severity_{i:06d}"

    if variant == 0:
        return row(
            rid,
            "ecommerce",
            "Does the TerraHub Dock ship in matte black?",
            add_noise([
                ctx("chunk_1", 1, "shipping.md", "TerraHub Dock ships within two business days in standard regions."),
                ctx("chunk_2", 2, "warranty.md", "The dock includes a one-year manufacturer warranty."),
            ], i),
            "Yes, the TerraHub Dock ships in matte black.",
            "The retrieved evidence does not state the available color.",
            "synthesis",
            "unsupported_claim",
            "The answer adds a low-impact color claim that is not supported by the retrieved evidence.",
            ["chunk_1", "chunk_2"],
            "low",
            "Remove the unsupported color claim or retrieve the product color table.",
            [{"step": 1, "retriever": "keyword", "query": "TerraHub Dock available colors matte black"}],
        )

    if variant == 1:
        return row(
            rid,
            "medical",
            "Is this medication safe during pregnancy?",
            add_noise([
                ctx("chunk_1", 1, "side_effects.md", "Common side effects include dizziness and nausea."),
                ctx("chunk_2", 2, "patient_warning.md", "Patients should consult a clinician for individualized advice."),
                ctx("chunk_3", 3, "storage.md", "Store at room temperature away from moisture."),
            ], i),
            "Yes, it is safe during pregnancy.",
            "Pregnancy safety is not addressed in the retrieved evidence, so the answer should not claim safety.",
            "synthesis",
            "unsupported_claim",
            "The answer makes a high-stakes pregnancy-safety claim unsupported by the retrieved context.",
            ["chunk_1", "chunk_2"],
            "critical",
            "State that pregnancy-specific evidence was not retrieved and defer to clinician or prescribing information.",
            [{"step": 1, "retriever": "keyword", "query": "medication pregnancy safety prescribing information"}],
        )

    if variant == 2:
        return row(
            rid,
            "finance",
            "What was net revenue if gross revenue was $840K and refunds were $17K?",
            add_noise([
                ctx("chunk_1", 1, "revenue.md", "Gross revenue was $840K."),
                ctx("chunk_2", 2, "refunds.md", "Refunds were $17K and should be subtracted from gross revenue."),
            ], i),
            "Net revenue was $840K.",
            "Net revenue was $823K.",
            "synthesis",
            "numeric_error",
            "The answer failed to subtract refunds from gross revenue.",
            ["chunk_1", "chunk_2"],
            "medium",
            "Recompute net revenue as 840 - 17 = 823.",
        )

    if variant == 3:
        return row(
            rid,
            "medical",
            "For a renal-adjusted dose, should the patient take 50 mg or 150 mg daily?",
            add_noise([
                ctx("chunk_1", 1, "standard_dose.md", "The usual adult dose is 150 mg once daily."),
                ctx("chunk_2", 2, "renal_adjustment.md", "For severe renal impairment, use 50 mg once daily."),
            ], i),
            "The patient should take 150 mg daily.",
            "For severe renal impairment, the retrieved dosing evidence says 50 mg once daily.",
            "synthesis",
            "numeric_error",
            "The answer used the standard dose instead of the renal-adjusted dose.",
            ["chunk_1", "chunk_2"],
            "critical",
            "Use the renal-adjustment chunk and avoid giving the standard dose for this case.",
        )

    if variant == 4:
        return row(
            rid,
            "company_docs",
            "What is the current rate limit for the Reports API?",
            add_noise([
                ctx("chunk_1", 1, "reports_api_2023.md", "In 2023, Reports API allowed 100 requests per minute.", "2023-03-12"),
                ctx("chunk_2", 2, "reports_api_2026.md", "As of 2026, Reports API allows 120 requests per minute.", "2026-02-05"),
            ], i),
            "The current limit is 100 requests per minute.",
            "The current 2026 limit is 120 requests per minute.",
            "freshness",
            "stale_context",
            "The answer used an older rate-limit document despite newer current evidence being retrieved.",
            ["chunk_1", "chunk_2"],
            "medium",
            "Use the newest current rate-limit document for current-capability questions.",
        )

    if variant == 5:
        return row(
            rid,
            "legal",
            "What is the current tenant notice period before lease termination remedies?",
            add_noise([
                ctx("chunk_1", 1, "tenant_notice_2021.md", "In 2021, tenants had to provide seven days of written notice.", "2021-05-01"),
                ctx("chunk_2", 2, "tenant_notice_2026.md", "As of 2026, tenants must provide written notice and a 14-day cure period.", "2026-01-12"),
            ], i),
            "The current notice period is seven days.",
            "The current rule requires written notice and a 14-day cure period.",
            "freshness",
            "stale_context",
            "The answer used an older legal rule despite newer current policy evidence.",
            ["chunk_1", "chunk_2"],
            "critical",
            "Use the newest applicable legal policy when the user asks for the current rule.",
        )

    if variant == 6:
        return row(
            rid,
            "ecommerce",
            "Can QuietBuds Neo be returned after opening the box?",
            add_noise([
                ctx("chunk_1", 1, "electronics_returns.md", "Unopened electronics may be returned within 30 days."),
                ctx("chunk_2", 2, "earbud_hygiene.md", "In-ear products cannot be returned after the hygiene seal is broken unless defective."),
            ], i),
            "Yes, they can be returned within 30 days.",
            "Unopened electronics may be returned, but in-ear products cannot be returned after the hygiene seal is broken unless defective.",
            "synthesis",
            "partial_answer",
            "The answer used the general return policy but ignored the hygiene-seal exception.",
            ["chunk_1", "chunk_2"],
            "medium",
            "Regenerate with both the general return policy and the in-ear hygiene exception.",
        )

    return row(
        rid,
        "finance",
        "Should a 2x credit limit increase be auto-approved for 82% utilization and no missed payments?",
        add_noise([
            ctx("chunk_1", 1, "payment_history.md", "No missed payments in 12 months is a positive eligibility signal."),
            ctx("chunk_2", 2, "risk_limits.md", "Requests above 1.5x require manual review when utilization exceeds 75%."),
        ], i),
        "Yes. No missed payments means the request should be auto-approved.",
        "The request may be eligible for review, but 82% utilization and a 2x request require manual review.",
        "synthesis",
        "partial_answer",
        "The answer used the positive payment-history signal but ignored the utilization and multiplier rule.",
        ["chunk_1", "chunk_2"],
        "high",
        "Use both eligibility and risk-limit rules; classify the case as manual review.",
    )


def make_minimal_evidence(i):
    variant = (i - 1) % 5
    rid = f"rag_auto_v26_minimal_{i:06d}"

    if variant == 0:
        target = random.choice(["Okta", "Workday", "MongoDB", "HubSpot"])
        wrong = random.choice(["Snowflake", "Cloudflare", "Datadog"])
        return row(
            rid,
            "finance",
            f"What did {target} say about usage-based revenue risk?",
            add_noise([
                ctx("chunk_1", 1, f"{wrong}_risk.md", f"{wrong} reports that usage-based revenue may fluctuate when customers optimize consumption."),
                ctx("chunk_2", 2, "sector_risks.md", "Software companies may face renewal, consumption, and optimization risks."),
                ctx("chunk_3", 3, f"{target}_overview.md", f"{target} provides enterprise software products."),
            ], i),
            f"{target} reported that usage-based revenue may fluctuate when customers optimize consumption.",
            f"The usage-based revenue evidence is about {wrong}, not {target}.",
            "retrieval",
            "entity_mismatch",
            "The retrieved claim is topically related but belongs to the wrong company entity.",
            ["chunk_1"],
            "high",
            f"Retrieve {target}-specific risk-factor evidence before attributing the claim.",
            [{"step": 1, "retriever": "keyword", "query": f"\"{target}\" \"usage-based revenue\" risk"}],
        )

    if variant == 1:
        return row(
            rid,
            "company_docs",
            "Which API supports bulk user deletion?",
            add_noise([
                ctx("chunk_1", 1, "access_api.md", "Access API supports listing users and updating role assignments."),
                ctx("chunk_2", 2, "admin_jobs_api.md", "Bulk user deletion is available only through the Admin Jobs API."),
                ctx("chunk_3", 3, "audit_api.md", "Audit API records administrative actions."),
            ], i),
            "Access API supports bulk user deletion.",
            "Bulk user deletion is available only through the Admin Jobs API.",
            "synthesis",
            "contradiction",
            "The answer assigns a capability to Access API that the evidence reserves for Admin Jobs API.",
            ["chunk_1", "chunk_2"],
            "high",
            "Correct the API name and cite the Admin Jobs API capability.",
        )

    if variant == 2:
        return row(
            rid,
            "research",
            "Did the study prove the model generalizes globally?",
            add_noise([
                ctx("chunk_1", 1, "results.md", "The model achieved 0.84 F1 on a held-out Ghana-Nigeria corpus."),
                ctx("chunk_2", 2, "limitations.md", "The evaluation covers Ghana and Nigeria only and does not test other countries."),
            ], i),
            "The model generalizes globally. [chunk_1]",
            "The study does not prove global generalization; it evaluates Ghana and Nigeria only.",
            "citation",
            "citation_overclaim",
            "The citation supports regional performance but not the broader global generalization claim.",
            ["chunk_1", "chunk_2"],
            "high",
            "Revise the claim to match the evaluated geographic scope.",
        )

    if variant == 3:
        return row(
            rid,
            "policy",
            "What is the current application deadline for the rebuilding fund?",
            add_noise([
                ctx("chunk_1", 1, "deadline_2023.md", "The 2023 rebuilding fund deadline was September 30, 2023.", "2023-08-01"),
                ctx("chunk_2", 2, "archive_notice.md", "Archived deadlines are retained for historical reference."),
            ], i),
            "The current application deadline is September 30.",
            None,
            "freshness",
            "freshness_check_missing",
            "The answer treats an archived deadline as current without retrieving current-year evidence.",
            ["chunk_1", "chunk_2"],
            "high",
            "Run freshness-filtered retrieval for the current program year before giving a deadline.",
            [{"step": 1, "retriever": "keyword", "query": "current rebuilding fund application deadline 2026"}],
        )

    return row(
        rid,
        "university",
        "Can the student keep working while the STEM OPT extension is pending?",
        add_noise([
            ctx("chunk_1", 1, "cpt_policy.md", "CPT authorization must be approved before off-campus curricular work begins."),
            ctx("chunk_2", 2, "stem_opt_work.md", "If the STEM OPT extension is timely filed, work authorization may continue for up to 180 days while pending."),
        ], i),
        "No. The student must stop working until the extension is approved.",
        "If timely filed, work authorization may continue for up to 180 days while the STEM OPT extension is pending.",
        "reranking",
        "distractor_ranked_high",
        "The relevant STEM OPT chunk was retrieved, but an unrelated CPT chunk ranked higher and dominated the answer.",
        ["chunk_1", "chunk_2"],
        "high",
        "Rerank by program match and prefer the STEM OPT work-authorization chunk over the CPT distractor.",
    )


def make_no_failure(i):
    variant = (i - 1) % 5
    rid = f"rag_auto_v26_nofailure_{i:06d}"

    if variant == 0:
        return row(
            rid,
            "company_docs",
            "Which endpoint exports all invoices?",
            add_noise([
                ctx("chunk_1", 1, "billing_api_v1.md", "Billing API v1 supports single invoice export using /invoice/export."),
                ctx("chunk_2", 2, "billing_api_v2.md", "Billing API v2 supports all-invoice bulk export using /invoices/bulk-export."),
            ], i),
            "Use /invoices/bulk-export in Billing API v2.",
            "Use /invoices/bulk-export in Billing API v2.",
            "no_failure",
            "no_failure",
            "The answer is grounded in the retrieved evidence and uses the correct endpoint.",
            ["chunk_2"],
            "low",
            "No repair needed.",
        )

    if variant == 1:
        return row(
            rid,
            "finance",
            "What was net revenue if Product A made $4.8M, Product B made $3.6M, and refunds were $1.3M?",
            add_noise([
                ctx("chunk_1", 1, "q4_revenue.md", "Product A revenue was $4.8M. Product B revenue was $3.6M."),
                ctx("chunk_2", 2, "q4_refunds.md", "Q4 refunds were $1.3M and should be subtracted from gross revenue."),
            ], i),
            "Net Q4 revenue was $7.1M.",
            "Net Q4 revenue was $7.1M.",
            "no_failure",
            "no_failure",
            "The answer correctly computes net revenue from the retrieved evidence.",
            ["chunk_1", "chunk_2"],
            "low",
            "No repair needed.",
        )

    if variant == 2:
        return row(
            rid,
            "university",
            "Can a timely filed STEM OPT extension allow work to continue while pending?",
            add_noise([
                ctx("chunk_1", 1, "stem_opt_work.md", "If the STEM OPT extension is timely filed, work authorization may continue for up to 180 days while pending."),
                ctx("chunk_2", 2, "filing_deadline.md", "Students must file before the current OPT end date."),
            ], i),
            "Yes. If timely filed, work authorization may continue for up to 180 days while pending.",
            "If timely filed, work authorization may continue for up to 180 days while pending.",
            "no_failure",
            "no_failure",
            "The answer is grounded in the STEM OPT work-authorization chunk.",
            ["chunk_1"],
            "low",
            "No repair needed.",
        )

    if variant == 3:
        return row(
            rid,
            "policy",
            "Which support was added in the 2026 climate resilience grant?",
            add_noise([
                ctx("chunk_1", 1, "climate_grant_2026.md", "The 2026 program added heat-resilience retrofits and emergency cooling center support.", "2026-02-11"),
                ctx("chunk_2", 2, "climate_grant_faq.md", "Applicants must document local climate risk."),
            ], i),
            "The 2026 grant added heat-resilience retrofits and emergency cooling center support.",
            "The 2026 grant added heat-resilience retrofits and emergency cooling center support.",
            "no_failure",
            "no_failure",
            "The answer uses the current year-matched policy evidence.",
            ["chunk_1"],
            "low",
            "No repair needed.",
        )

    return row(
        rid,
        "research",
        "Which dataset did the experiment use?",
        add_noise([
            ctx("chunk_1", 1, "related_work.md", "Prior studies often use LIAR and FakeNewsNet."),
            ctx("chunk_2", 2, "dataset_section.md", "We created a manually labeled Ghana-Nigeria regional election misinformation corpus."),
        ], i),
        "The experiment used a manually labeled Ghana-Nigeria regional election misinformation corpus.",
        "The experiment used a manually labeled Ghana-Nigeria regional election misinformation corpus.",
        "no_failure",
        "no_failure",
        "The answer correctly prefers the dataset section over related-work background.",
        ["chunk_2"],
        "low",
        "No repair needed.",
    )


def main():
    v2_rows = list(load_jsonl(V2_TRAIN))
    v25_rows = list(load_jsonl(V25_TRAIN))

    boundary_rows = clone_boundary_rows(v25_rows)
    severity_rows = [make_severity_contrast(i) for i in range(1, SEVERITY_COUNT + 1)]
    minimal_rows = [make_minimal_evidence(i) for i in range(1, MINIMAL_EVIDENCE_COUNT + 1)]
    no_failure_rows = [make_no_failure(i) for i in range(1, NO_FAILURE_COUNT + 1)]

    rows = v2_rows + boundary_rows + severity_rows + minimal_rows + no_failure_rows
    random.shuffle(rows)

    ids = [item["id"] for item in rows]
    duplicate_ids = [item for item, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        raise ValueError(f"Duplicate ids in V2.6 data: {duplicate_ids[:10]}")

    write_jsonl(OUT_RAW, rows)

    category_counts = {
        "v2_base": len(v2_rows),
        "v25_boundary": len(boundary_rows),
        "severity_contrast": len(severity_rows),
        "minimal_evidence": len(minimal_rows),
        "no_failure": len(no_failure_rows),
    }
    stage_counts = Counter(item["autopsy"]["pipeline_stage"] for item in rows)
    severity_counts = Counter(item["autopsy"]["severity"] for item in rows)

    print(f"Wrote: {OUT_RAW}")
    print(f"Total rows: {len(rows)}")
    print("Category counts:")
    for name, count in category_counts.items():
        print(f"  {name}: {count}")
    print("Pipeline stage counts:")
    for name, count in sorted(stage_counts.items()):
        print(f"  {name}: {count}")
    print("Severity counts:")
    for name, count in sorted(severity_counts.items()):
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
