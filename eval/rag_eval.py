import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import psycopg

from app.config import settings
from app.rag.retrieve import (
    bm25_search,
    build_legal_context,
    get_bm25_index,
    get_current_chunk_count,
    get_query_embedding,
    hybrid_search,
    type_hybrid_search,
    vector_search,
)

ROOT_DIR = Path(__file__).resolve().parent.parent



def calculate_metrics_for_query(
    retrieved_chunk_ids: list[str],
    gold_chunk_ids: list[str],
) -> tuple[dict[int, float], float, int | None]:
    """Calculates hit@1, hit@3, hit@5, hit@8, MRR, and 1-based gold_rank for a single query."""
    gold_set = set(gold_chunk_ids)
    hits = {}
    for k in (1, 3, 5, 8):
        top_k = retrieved_chunk_ids[:k]
        hits[k] = 1.0 if any(cid in gold_set for cid in top_k) else 0.0

    mrr = 0.0
    gold_rank = None
    for rank, cid in enumerate(retrieved_chunk_ids[:8], 1):
        if cid in gold_set:
            mrr = 1.0 / rank
            gold_rank = rank
            break

    return hits, mrr, gold_rank


def run_evaluation(dataset_arg: str | None = None) -> dict[str, Any]:
    """Runs E5 retrieval evaluation across methods: fixed, bm25, vector, hybrid, type_hybrid, and bundle."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    if dataset_arg is None:
        parser = argparse.ArgumentParser(description="E5 retrieval evaluation runner")
        parser.add_argument(
            "--dataset",
            type=str,
            default="eval/datasets/law_queries_v1.jsonl",
            help="Path to dataset JSONL file",
        )
        args, _ = parser.parse_known_args()
        dataset_arg = args.dataset

    d_path = Path(dataset_arg).resolve()
    if not d_path.exists():
        d_path = ROOT_DIR / dataset_arg
    if not d_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_arg}")
    dataset_path = d_path

    dataset_bytes = dataset_path.read_bytes()
    dataset_md5 = hashlib.md5(dataset_bytes).hexdigest()

    queries = [json.loads(line) for line in dataset_bytes.decode("utf-8").splitlines() if line.strip()]
    logger_str = f"Loaded {len(queries)} queries from {dataset_path.name} (MD5: {dataset_md5})"
    print(f"[INFO] {logger_str}")

    # Check search target count vs DB current active rows
    bm25_idx = get_bm25_index()
    n_search_target = len(bm25_idx.chunks)
    m_current_active = get_current_chunk_count()
    print(f"검색 대상 행 수: {n_search_target} (현행 행 수: {m_current_active})")

    # Query current kb_version from DB
    try:
        conn = psycopg.connect(settings.DATABASE_URL, connect_timeout=10, gssencmode="disable")
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(MAX(version), 1) FROM safedrive.kb_versions;")
                kb_ver_row = cur.fetchone()
                kb_version = kb_ver_row[0] if kb_ver_row else 1
        conn.close()
    except Exception:
        kb_version = 2

    rank_methods = ["fixed", "bm25", "vector", "hybrid", "type_hybrid"]
    per_query_results = []


    api_call_counter = 0

    # Execute evaluation for each query
    for q in queries:
        qid = q["qid"]
        query_str = q["query"]
        v_type = q.get("violation_type", "none")
        category = q.get("category", "default")
        gold = q.get("gold", [])
        gold_set = set(gold)

        # Method 1: fixed
        if v_type == "lane_change":
            retrieved_fixed = ["road_traffic_act:14:5:0"]
        elif v_type == "center_line":
            retrieved_fixed = ["road_traffic_act:13:3:0"]
        else:
            retrieved_fixed = []

        # Method 2: bm25
        res_bm25 = bm25_search(query_str, k=8)
        retrieved_bm25 = [item["chunk_id"] for item in res_bm25]

        # Method 3: vector (assert no new API call)
        vec, is_cached = get_query_embedding(query_str)
        if not is_cached:
            api_call_counter += 1
            print(f"[ERROR] Query embedding API call was made for query '{query_str}' (qid: {qid})! Halting.")
            raise RuntimeError(f"Unexpected query embedding API call made for query '{query_str}'!")

        res_vector = vector_search(query_str, k=8)
        retrieved_vector = [item["chunk_id"] for item in res_vector]

        # Method 4: hybrid
        res_hybrid = hybrid_search(query_str, top_k=8)
        retrieved_hybrid = [item["chunk_id"] for item in res_hybrid]

        # Method 5: type_hybrid
        res_type_hybrid = type_hybrid_search(query_str, violation_type=v_type, top_k=8)
        retrieved_type_hybrid = [item["chunk_id"] for item in res_type_hybrid]

        # Bundle context
        context_bundle = build_legal_context(query_str, violation_type=v_type)
        bundle_chunk_ids = context_bundle["chunk_ids"]

        q_method_results = {}
        for m_name, ret_ids in [
            ("fixed", retrieved_fixed),
            ("bm25", retrieved_bm25),
            ("vector", retrieved_vector),
            ("hybrid", retrieved_hybrid),
            ("type_hybrid", retrieved_type_hybrid),
        ]:
            hits, mrr, rank = calculate_metrics_for_query(ret_ids, gold)
            q_method_results[m_name] = {
                "retrieved": ret_ids,
                "hits": hits,
                "mrr": mrr,
                "gold_rank": rank,
            }

        bundle_has_gold = 1.0 if any(cid in gold_set for cid in bundle_chunk_ids) else 0.0

        per_query_results.append({
            "qid": qid,
            "query": query_str,
            "violation_type": v_type,
            "category": category,
            "gold": gold,
            "methods": q_method_results,
            "bundle": {
                "chunk_ids": bundle_chunk_ids,
                "total_chunks": context_bundle["total_chunks"],
                "has_gold": bundle_has_gold,
            },
            "hybrid_top3": retrieved_hybrid[:3],
        })

    if api_call_counter > 0:
        raise RuntimeError(f"Query embedding API call limit violated: {api_call_counter} API calls made!")

    # Summary metrics per rank method
    summary_metrics = {}
    for m in rank_methods:
        h1 = sum(r["methods"][m]["hits"][1] for r in per_query_results) / len(queries)
        h3 = sum(r["methods"][m]["hits"][3] for r in per_query_results) / len(queries)
        h5 = sum(r["methods"][m]["hits"][5] for r in per_query_results) / len(queries)
        h8 = sum(r["methods"][m]["hits"][8] for r in per_query_results) / len(queries)
        mrr = sum(r["methods"][m]["mrr"] for r in per_query_results) / len(queries)

        summary_metrics[m] = {
            "hit@1": round(h1, 4),
            "hit@3": round(h3, 4),
            "hit@5": round(h5, 4),
            "hit@8": round(h8, 4),
            "mrr": round(mrr, 4),
        }

    # Bundle Coverage and Average Size comparison
    fixed_coverage = sum(1.0 if any(cid in set(r["gold"]) for cid in r["methods"]["fixed"]["retrieved"]) else 0.0 for r in per_query_results) / len(queries)
    fixed_avg_size = sum(len(r["methods"]["fixed"]["retrieved"]) for r in per_query_results) / len(queries)

    hybrid_coverage = sum(1.0 if any(cid in set(r["gold"]) for cid in r["methods"]["hybrid"]["retrieved"]) else 0.0 for r in per_query_results) / len(queries)
    hybrid_avg_size = sum(len(r["methods"]["hybrid"]["retrieved"]) for r in per_query_results) / len(queries)

    bundle_coverage = sum(r["bundle"]["has_gold"] for r in per_query_results) / len(queries)
    bundle_avg_size = sum(r["bundle"]["total_chunks"] for r in per_query_results) / len(queries)

    bundle_comparison = {
        "fixed": {"coverage": round(fixed_coverage, 4), "avg_size": round(fixed_avg_size, 2)},
        "hybrid_top8": {"coverage": round(hybrid_coverage, 4), "avg_size": round(hybrid_avg_size, 2)},
        "bundle": {"coverage": round(bundle_coverage, 4), "avg_size": round(bundle_avg_size, 2)},
    }

    # Category metrics (hit@3 per category per method + bundle coverage)
    categories = sorted({q.get("category", "default") for q in queries})
    category_metrics = {}
    for cat in categories:
        cat_queries = [r for r in per_query_results if r["category"] == cat]
        category_metrics[cat] = {}
        for m in rank_methods:
            cat_h3 = sum(r["methods"][m]["hits"][3] for r in cat_queries) / len(cat_queries)
            category_metrics[cat][m] = round(cat_h3, 4)
        cat_bundle_cov = sum(r["bundle"]["has_gold"] for r in cat_queries) / len(cat_queries)
        category_metrics[cat]["bundle_coverage"] = round(cat_bundle_cov, 4)

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    report_dir = ROOT_DIR / "eval" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    json_report_path = report_dir / f"e5_retrieval_{timestamp_str}.json"
    md_report_path = report_dir / f"e5_retrieval_{timestamp_str}.md"

    report_data = {
        "timestamp": timestamp_str,
        "dataset": dataset_path.name,
        "dataset_md5": dataset_md5,
        "kb_version": kb_version,
        "query_embedding_api_calls": api_call_counter,
        "summary_metrics": summary_metrics,
        "bundle_comparison": bundle_comparison,
        "category_metrics": category_metrics,
        "per_query_results": per_query_results,
    }

    json_report_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate Markdown Report
    md_lines = [
        f"# E5 Retrieval Evaluation Report ({timestamp_str})",
        "",
        f"- **Dataset**: `{dataset_path.name}` (MD5: `{dataset_md5}`)",
        f"- **KB Version**: `{kb_version}`",
        f"- **Query Embedding API Calls**: `{api_call_counter}`",
        "",
        "## Summary Metrics",
        "",
        "| Method | hit@1 | hit@3 | hit@5 | hit@8 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for m in rank_methods:
        sm = summary_metrics[m]
        md_lines.append(f"| **{m}** | {sm['hit@1']:.4f} | {sm['hit@3']:.4f} | {sm['hit@5']:.4f} | {sm['hit@8']:.4f} | {sm['mrr']:.4f} |")

    md_lines.extend([
        "",
        "## Bundle Coverage Comparison",
        "",
        "| Method / Strategy | Coverage (Gold in Bundle) | Avg Bundle Size |",
        "|---|---|---|",
        f"| **fixed** | {fixed_coverage:.4f} | {fixed_avg_size:.2f} |",
        f"| **hybrid (top 8)** | {hybrid_coverage:.4f} | {hybrid_avg_size:.2f} |",
        f"| **bundle (legal context)** | {bundle_coverage:.4f} | {bundle_avg_size:.2f} |",
        "",
        "## Category-wise Metrics (hit@3 & Bundle Coverage)",
        "",
        "| Category | fixed | bm25 | vector | hybrid | type_hybrid | bundle_coverage |",
        "|---|---|---|---|---|---|---|",
    ])
    for cat in categories:
        cm = category_metrics[cat]
        md_lines.append(f"| **{cat}** | {cm['fixed']:.4f} | {cm['bm25']:.4f} | {cm['vector']:.4f} | {cm['hybrid']:.4f} | {cm['type_hybrid']:.4f} | {cm['bundle_coverage']:.4f} |")

    # Add Bundle Misses section to Markdown report
    bundle_misses = [r for r in per_query_results if r["bundle"]["has_gold"] == 0.0]
    md_lines.extend([
        "",
        f"## Bundle Misses (coverage == 0): {len(bundle_misses)} queries",
        "",
    ])
    if bundle_misses:
        md_lines.append("| qid | query | gold | bundle chunk_ids |")
        md_lines.append("|---|---|---|---|")
        for bm in bundle_misses:
            gold_str = ", ".join(bm["gold"])
            bundle_str = ", ".join(bm["bundle"]["chunk_ids"])
            md_lines.append(f"| {bm['qid']} | {bm['query']} | {gold_str} | {bundle_str} |")
    else:
        md_lines.append("None (100% coverage achieved for legal context bundle!).")

    md_report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[INFO] Saved reports to {json_report_path.name} and {md_report_path.name}")

    # Output Tables to Stdout
    print("\n" + "=" * 65)
    print(" === E5 Retrieval Evaluation Summary Table ===")
    print("=" * 65)
    print(f"{'Method':<12} | {'hit@1':<8} | {'hit@3':<8} | {'hit@5':<8} | {'hit@8':<8} | {'MRR':<8}")
    print("-" * 65)
    for m in rank_methods:
        sm = summary_metrics[m]
        print(f"{m:<12} | {sm['hit@1']:<8.4f} | {sm['hit@3']:<8.4f} | {sm['hit@5']:<8.4f} | {sm['hit@8']:<8.4f} | {sm['mrr']:<8.4f}")
    print("-" * 65)

    print("\n" + "=" * 65)
    print(" === Bundle Coverage & Avg Size Table ===")
    print("=" * 65)
    print(f"{'Strategy':<20} | {'Coverage':<12} | {'Avg Size':<10}")
    print("-" * 65)
    print(f"{'fixed':<20} | {fixed_coverage:<12.4f} | {fixed_avg_size:<10.2f}")
    print(f"{'hybrid (top 8)':<20} | {hybrid_coverage:<12.4f} | {hybrid_avg_size:<10.2f}")
    print(f"{'bundle (legal context)':<20} | {bundle_coverage:<12.4f} | {bundle_avg_size:<10.2f}")
    print("-" * 65)

    print("\n" + "=" * 75)
    print(" === Category-wise hit@3 & Bundle Coverage Table ===")
    print("=" * 75)
    print(f"{'Category':<15} | {'fixed':<7} | {'bm25':<7} | {'vector':<7} | {'hybrid':<7} | {'t_hybrid':<8} | {'b_coverage':<10}")
    print("-" * 75)
    for cat in categories:
        cm = category_metrics[cat]
        print(f"{cat:<15} | {cm['fixed']:<7.4f} | {cm['bm25']:<7.4f} | {cm['vector']:<7.4f} | {cm['hybrid']:<7.4f} | {cm['type_hybrid']:<8.4f} | {cm['bundle_coverage']:<10.4f}")
    print("-" * 75)

    print(f"\n[INFO] Total Query Embedding API Calls Made: {api_call_counter}")

    print(f"\n=== Bundle Misses (coverage == 0): {len(bundle_misses)} queries ===")
    for bm in bundle_misses:
        print(f" - QID: {bm['qid']} | Query: {bm['query']!r}")
        print(f"   Gold: {bm['gold']}")
        print(f"   Bundle Chunk IDs ({bm['bundle']['total_chunks']}): {bm['bundle']['chunk_ids']}")

    for r in per_query_results:
        if r["qid"] in ("q22", "q23", "q26"):
            print(f"\n=== {r['qid'].upper()} ('{r['query']}') Details ===")
            print(f"Gold: {r['gold']}")
            print(f"Hybrid Top 5: {r['methods']['hybrid']['retrieved'][:5]}")
            print(f"Bundle Chunk IDs ({r['bundle']['total_chunks']}): {r['bundle']['chunk_ids']}")

    return report_data



if __name__ == "__main__":
    run_evaluation()
