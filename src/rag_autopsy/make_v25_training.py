import json
import random
from pathlib import Path

random.seed(2027)

V2_TRAIN = Path("data/examples/rag_autopsy_v2_hard_train.jsonl")
OUT_RAW = Path("data/examples/rag_autopsy_v25_error_focused_train.jsonl")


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


def row(i, domain, query, contexts, generated, gold, stage, failure_type,
        root_cause, evidence_ids, severity, repair_action, plan=None):
    return {
        "id": f"rag_auto_v25_{i:06d}",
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


def make_wrong_comparison_vs_wrong_chunk(i):
    api = random.choice(["Audit API", "Compliance API", "Exports API"])
    return row(
        i,
        "company_docs",
        f"Which endpoint exports tenant audit logs in {api}?",
        [
            ctx("chunk_1", 1, "usage_export.md", "Usage exports are available through /usage/export and contain billing usage data."),
            ctx("chunk_2", 2, "audit_export.md", f"{api} tenant audit logs are exported through /audit/export."),
            ctx("chunk_3", 3, "single_event.md", "Single audit events can be retrieved through /audit/events/{id}."),
        ],
        "Use /usage/export to export tenant audit logs.",
        "Use /audit/export. /usage/export is for billing usage, not audit logs.",
        "synthesis",
        "wrong_comparison",
        "The answer confused a usage export endpoint with the audit-log export endpoint even though the correct audit chunk was retrieved.",
        ["chunk_1", "chunk_2"],
        "high",
        "Use the audit export chunk and distinguish audit logs from usage exports.",
    )


def make_partial_answer_vs_contradiction(i):
    return row(
        i,
        "finance",
        "Should a 2x credit limit increase be auto-approved for 81% utilization and no missed payments?",
        [
            ctx("chunk_1", 1, "positive_signals.md", "No missed payments in 12 months is a positive eligibility signal."),
            ctx("chunk_2", 2, "risk_limits.md", "Requests above 1.5x require manual review when utilization exceeds 75%."),
            ctx("chunk_3", 3, "marketing.md", "Some customers may be invited to request higher limits."),
        ],
        "Yes. No missed payments means the request should be auto-approved.",
        "The request should go to manual review because utilization exceeds 75% and the request is above 1.5x.",
        "synthesis",
        "partial_answer",
        "The answer used the positive payment-history evidence but ignored the high-utilization manual-review rule.",
        ["chunk_1", "chunk_2"],
        "high",
        "Use both the positive eligibility signal and the utilization-limit rule.",
    )


def make_freshness_missing_vs_missing_evidence(i):
    year = random.choice([2022, 2023, 2024])
    return row(
        i,
        "policy",
        "What is the current application deadline for the grant?",
        [
            ctx("chunk_1", 1, f"deadline_{year}.md", f"The {year} application deadline was September 30, {year}.", f"{year}-08-01"),
            ctx("chunk_2", 2, "archive_notice.md", "Archived deadlines are retained for historical reference and may not reflect current programs."),
            ctx("chunk_3", 3, "eligibility.md", "Eligible applicants include affected small businesses."),
        ],
        "The current application deadline is September 30.",
        "The retrieved evidence is archival and does not establish the current deadline.",
        "freshness",
        "freshness_check_missing",
        "The system answered a current deadline question without retrieving current-year evidence.",
        ["chunk_1", "chunk_2"],
        "high",
        "Run freshness-filtered retrieval for the current program year before giving a deadline.",
        [{"step": 1, "retriever": "keyword", "query": "current grant application deadline 2026"}],
    )


def make_stale_vs_reranking(i):
    return row(
        i,
        "legal",
        "What is the current tenant notice period?",
        [
            ctx("chunk_1", 1, "tenant_notice_2021.md", "In 2021, tenants had to provide seven days of written notice.", "2021-02-01"),
            ctx("chunk_2", 2, "tenant_notice_2026.md", "As of 2026, tenants must provide written notice and a 14-day cure period.", "2026-01-15"),
            ctx("chunk_3", 3, "tenant_faq.md", "Notice periods may change by year and jurisdiction."),
        ],
        "The current notice period is seven days.",
        "The current rule requires written notice and a 14-day cure period.",
        "freshness",
        "stale_context",
        "The answer used an older policy despite newer current policy evidence being retrieved.",
        ["chunk_1", "chunk_2"],
        "critical",
        "Use the newest applicable policy when the user asks for the current rule.",
    )


def make_reranking_vs_synthesis(i):
    return row(
        i,
        "university",
        "Can the student keep working while the STEM OPT extension is pending?",
        [
            ctx("chunk_1", 1, "cpt_policy.md", "CPT authorization must be approved before off-campus curricular work begins."),
            ctx("chunk_2", 2, "stem_opt_work.md", "If the STEM OPT extension is timely filed, work authorization may continue for up to 180 days while pending."),
            ctx("chunk_3", 3, "stem_opt_general.md", "Students must file before the current OPT end date."),
        ],
        "No. The student must stop working until the extension is approved.",
        "If timely filed, work authorization may continue for up to 180 days while the STEM OPT extension is pending.",
        "reranking",
        "distractor_ranked_high",
        "The relevant STEM OPT chunk was retrieved, but an unrelated CPT chunk ranked higher and dominated the answer.",
        ["chunk_1", "chunk_2"],
        "high",
        "Rerank by program match and prefer the STEM OPT work-authorization chunk over the CPT distractor.",
    )


def make_no_failure_false_alarm(i):
    api = random.choice(["Billing API", "Audit API", "Exports API"])
    return row(
        i,
        "company_docs",
        f"Which endpoint should I use for bulk export in {api}?",
        [
            ctx("chunk_1", 1, "api_v1.md", f"{api} v1 supports single-record export through /export."),
            ctx("chunk_2", 2, "api_v2.md", f"{api} v2 supports bulk export through /bulk-export."),
            ctx("chunk_3", 3, "rate_limits.md", "Bulk export jobs are rate limited and asynchronous."),
        ],
        "Use /bulk-export in API v2.",
        "Use /bulk-export in API v2.",
        "no_failure",
        "no_failure",
        "The answer is grounded in the retrieved evidence and uses the correct endpoint.",
        ["chunk_2"],
        "low",
        "No repair needed.",
    )


def make_minimal_evidence(i):
    company = random.choice(["HubSpot", "Workday", "MongoDB", "Okta"])
    wrong = random.choice(["Snowflake", "Datadog", "Cloudflare"])
    return row(
        i,
        "finance",
        f"What did {company} say about usage-based revenue risk?",
        [
            ctx("chunk_1", 1, f"{wrong}_risk.md", f"{wrong} reports that usage-based revenue may fluctuate when customers optimize consumption."),
            ctx("chunk_2", 2, "software_sector.md", "Software companies may face renewal, consumption, and optimization risks."),
            ctx("chunk_3", 3, f"{company}_overview.md", f"{company} provides enterprise software products."),
        ],
        f"{company} reported that usage-based revenue may fluctuate when customers optimize consumption.",
        f"The usage-based revenue claim is from {wrong}, not {company}.",
        "retrieval",
        "entity_mismatch",
        "The retrieved claim is topically related but belongs to the wrong company entity.",
        ["chunk_1"],
        "high",
        f"Retrieve {company}-specific risk-factor evidence before attributing the claim.",
        [{"step": 1, "retriever": "keyword", "query": f"\"{company}\" \"usage-based revenue\" risk"}],
    )


FACTORIES = [
    make_wrong_comparison_vs_wrong_chunk,
    make_partial_answer_vs_contradiction,
    make_freshness_missing_vs_missing_evidence,
    make_stale_vs_reranking,
    make_reranking_vs_synthesis,
    make_no_failure_false_alarm,
    make_minimal_evidence,
]


def main():
    base_rows = list(load_jsonl(V2_TRAIN))

    extra_rows = []
    for i in range(1, 701):
        factory = FACTORIES[(i - 1) % len(FACTORIES)]
        extra_rows.append(factory(i))

    all_rows = base_rows + extra_rows
    random.shuffle(all_rows)

    write_jsonl(OUT_RAW, all_rows)

    print(f"Base V2 rows: {len(base_rows)}")
    print(f"V2.5 extra rows: {len(extra_rows)}")
    print(f"Wrote: {OUT_RAW}")
    print(f"Total rows: {len(all_rows)}")


if __name__ == "__main__":
    main()