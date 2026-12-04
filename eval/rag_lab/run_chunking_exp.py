"""Stage 1-C: Chunking & Overlap Experiment (C0..C5, 12 conditions) with E0 (gemini-embedding-2)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(BACKEND_DIR / ".env")

from eval.rag_lab.chunking import (
    ALL_CHUNKING_CONDITIONS,
    GoldChunkSpan,
    build_canonical_articles,
    build_condition_documents,
    load_scoped_c0_chunks,
)
from eval.rag_lab.embedders import DiskCachedEmbedder
from eval.rag_lab.retrieval_runner import (
    DATA_DIR,
    EXP_DIR,
    evaluate_condition_all_methods,
    load_query_datasets,
)

FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def configure_korean_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def verify_reproducibility(
    cond_id: str,
    run1_res: dict[str, Any],
    docs: list[Any],
    embedder: DiskCachedEmbedder,
    all_queries: list[dict[str, Any]],
    gold_lookup: dict[str, GoldChunkSpan],
) -> dict[str, Any]:
    """Runs `cond_id` a second time without overwriting files and verifies bit-for-bit identical results."""
    run2_res = evaluate_condition_all_methods(
        run_tag=f"{cond_id}_repro",
        condition_id=cond_id,
        model_code="E0",
        docs=docs,
        embedder=embedder,
        queries_all=all_queries,
        gold_lookup=gold_lookup,
        csv_prefix="chunking",
        save_outputs=False,
    )
    method_checks: dict[str, Any] = {}
    all_identical = True

    for method in ("vector", "bm25", "hybrid"):
        r1_rows = run1_res["methods"][method]["per_query_rows"]
        r2_rows = run2_res["methods"][method]["per_query_rows"]
        rank_mismatches = 0
        max_metric_diff = 0.0
        for row1, row2 in zip(r1_rows, r2_rows, strict=True):
            for k in range(1, 9):
                if row1[f"rank{k}_id"] != row2[f"rank{k}_id"]:
                    rank_mismatches += 1
            for m_key in ("span_hit@1", "span_hit@3", "span_hit@5", "span_hit@8", "span_MRR"):
                diff = abs(float(row1[m_key]) - float(row2[m_key]))
                max_metric_diff = max(max_metric_diff, diff)
        is_same = (rank_mismatches == 0) and (max_metric_diff == 0.0)
        if not is_same:
            all_identical = False
        method_checks[method] = {
            "identical": is_same,
            "rank_mismatches_out_of_140x8": rank_mismatches,
            "max_metric_diff": max_metric_diff,
            "run1_total_hit@3": run1_res["methods"][method]["total"]["span"]["hit@3"],
            "run2_total_hit@3": run2_res["methods"][method]["total"]["span"]["hit@3"],
            "run1_total_MRR": run1_res["methods"][method]["total"]["span"]["MRR"],
            "run2_total_MRR": run2_res["methods"][method]["total"]["span"]["MRR"],
        }

    return {
        "condition": cond_id,
        "all_methods_identical": all_identical,
        "methods": method_checks,
    }


def select_representative_diff_queries(
    completed_conditions: list[str],
    c0_chunk_map: dict[str, str],
    method: str = "hybrid",
) -> list[dict[str, Any]]:
    """Finds 5 representative queries where hit@3 or rank changes meaningfully across chunking conditions."""
    records_by_cond: dict[str, dict[str, dict[str, Any]]] = {}
    for cond in completed_conditions:
        jl_path = DATA_DIR / f"retrieved_{cond}_{method}.jsonl"
        if not jl_path.exists():
            continue
        q_map: dict[str, dict[str, Any]] = {}
        for line in jl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                q_map[obj["qid"]] = obj
        records_by_cond[cond] = q_map

    if "C0" not in records_by_cond:
        return []

    candidates: list[tuple[float, str, dict[str, Any]]] = []
    for qid, c0_rec in records_by_cond["C0"].items():
        hits_across = {cond: records_by_cond[cond][qid]["span_hit@3"] for cond in records_by_cond}
        mrr_across = {cond: records_by_cond[cond][qid]["span_MRR"] for cond in records_by_cond}
        unique_hits = set(hits_across.values())
        if len(unique_hits) < 2:
            continue

        # Score variance + interesting transitions (C0 vs C1/C2/C3/C4/C5)
        hit_vals = list(hits_across.values())
        mrr_spread = max(mrr_across.values()) - min(mrr_across.values())
        score = mrr_spread + (1.0 if 0.0 in unique_hits and 1.0 in unique_hits else 0.0)

        cond_snapshots: dict[str, Any] = {}
        for cond in completed_conditions:
            if cond not in records_by_cond:
                continue
            r = records_by_cond[cond][qid]
            cond_snapshots[cond] = {
                "span_hit@3": r["span_hit@3"],
                "span_MRR": r["span_MRR"],
                "art_para_hit@3": r["art_para_hit@3"],
                "art_para_MRR": r["art_para_MRR"],
                "top3": [
                    {
                        "rank": item["rank"],
                        "chunk_id": item["chunk_id"],
                        "hit_span": item["hit_span"],
                        "char_len": item["char_len"],
                        "content": item["content"],
                    }
                    for item in r["retrieved"][:3]
                ],
            }

        gold_texts = [
            {"chunk_id": gid, "text": c0_chunk_map.get(gid, "")}
            for gid in c0_rec["gold_ids"]
        ]

        candidates.append(
            (
                score,
                qid,
                {
                    "qid": qid,
                    "dataset": c0_rec["dataset"],
                    "category": c0_rec["category"],
                    "style": c0_rec["style"],
                    "query": c0_rec["query"],
                    "gold": gold_texts,
                    "conditions": cond_snapshots,
                },
            )
        )

    # Sort descending by score, pick diverse patterns across C0, C1..C3, C4, C5
    candidates.sort(key=lambda x: (-x[0], x[1]))
    selected: list[dict[str, Any]] = []
    seen_categories: set[str] = set()
    for _, _, item in candidates:
        if len(selected) >= 5:
            break
        if item["category"] not in seen_categories or len(selected) >= 3:
            selected.append(item)
            seen_categories.add(item["category"])

    if len(selected) < 5:
        for _, _, item in candidates:
            if item not in selected:
                selected.append(item)
            if len(selected) >= 5:
                break

    return selected


def plot_chunking_comparison(cond_results: dict[str, dict[str, Any]], suffix: str = "") -> Path:
    """Plots hit@3 and MRR across all chunking conditions faceted by vector / bm25 / hybrid."""
    configure_korean_font()
    conds_all = [c for c in ALL_CHUNKING_CONDITIONS if c in cond_results]
    fig, axes = plt.subplots(3, 1, figsize=(14, 11.5), dpi=150)

    methods = [
        ("vector", "Vector 검색"),
        ("bm25", "BM25 키워드 검색 (정규식 토크나이저)"),
        ("hybrid", "Hybrid 검색 (Vector + BM25, RRF k=60)"),
    ]

    width = 0.26

    for idx, (m_key, m_title) in enumerate(methods):
        ax = axes[idx]
        conds = [c for c in conds_all if m_key in cond_results[c]["methods"]]
        x = np.arange(len(conds))
        total_hit3 = [cond_results[c]["methods"][m_key]["total"]["span"]["hit@3"] for c in conds]
        total_mrr = [cond_results[c]["methods"][m_key]["total"]["span"]["MRR"] for c in conds]
        v3_hit3 = [cond_results[c]["methods"][m_key]["v3"]["span"]["hit@3"] for c in conds]

        b1 = ax.bar(x - width, total_hit3, width, label="전체(140) hit@3 (span)", color="#2563eb")
        b2 = ax.bar(x, total_mrr, width, label="전체(140) MRR (span)", color="#059669")
        b3 = ax.bar(x + width, v3_hit3, width, label="v3(100) hit@3 (span)", color="#d97706")

        if "C0" in cond_results and m_key in cond_results["C0"]["methods"]:
            c0_hit3 = cond_results["C0"]["methods"][m_key]["total"]["span"]["hit@3"]
            ax.axhline(c0_hit3, color="#dc2626", linestyle="--", linewidth=1.2, label=f"C0 전체 hit@3 기준선 ({c0_hit3:.4f})")

        ax.set_title(f"[{m_title}] 청킹·오버랩 조건별 검색 단계 성능 비교", fontsize=11, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("지표 값")
        ax.set_xticks(x)
        ax.set_xticklabels(conds, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", ncol=2, fontsize=8.5)

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    axes[-1].set_xlabel("청킹·오버랩 실험 조건 (C0 ~ C5)", fontsize=10)

    plt.tight_layout()
    out_path = FIG_DIR / f"chunking_hit3_mrr{suffix}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    print("=== Stage 1-C: Chunking & Overlap Experiment (12 conditions, E0) ===", flush=True)
    t_all0 = time.perf_counter()
    _, scoped_chunks = load_scoped_c0_chunks()
    articles, gold_lookup = build_canonical_articles(scoped_chunks)
    c0_chunk_map = {c["chunk_id"]: c["text"] for c in scoped_chunks}

    v2_queries, v3_queries, all_queries = load_query_datasets()

    # Build documents for all 12 conditions upfront
    docs_by_cond: dict[str, list[Any]] = {}
    for cond_id in ALL_CHUNKING_CONDITIONS:
        docs_by_cond[cond_id] = build_condition_documents(cond_id, scoped_chunks, articles, gold_lookup)
        lengths = [len(d.page_content) for d in docs_by_cond[cond_id]]
        print(
            f"  Built {cond_id}: {len(docs_by_cond[cond_id])} chunks "
            f"(mean={np.mean(lengths):.1f}, min={np.min(lengths)}, max={np.max(lengths)} chars)",
            flush=True,
        )

    # Order execution so C0 and C1..C3 grid run first, followed by C4 and C5
    execution_order = [
        "C0",
        "C2_o0",
        "C2_o50",
        "C2_o100",
        "C3_o0",
        "C3_o80",
        "C3_o160",
        "C1_o0",
        "C1_o30",
        "C1_o60",
        "C4",
        "C5",
    ]

    embedder = DiskCachedEmbedder("E0")
    cond_results: dict[str, dict[str, Any]] = {}
    errors_by_cond: dict[str, str] = {}
    e0_quota_exhausted = False

    for cond_id in execution_order:
        print(f"\n--- Evaluating condition {cond_id} with E0 ---", flush=True)
        if not e0_quota_exhausted:
            try:
                res = evaluate_condition_all_methods(
                    run_tag=cond_id,
                    condition_id=cond_id,
                    model_code="E0",
                    docs=docs_by_cond[cond_id],
                    embedder=embedder,
                    queries_all=all_queries,
                    gold_lookup=gold_lookup,
                    csv_prefix="chunking",
                    save_outputs=True,
                )
                cond_results[cond_id] = res
                for m in ("vector", "bm25", "hybrid"):
                    md = res["methods"][m]
                    print(
                        f"  [{cond_id} | {m}] "
                        f"v2(span) hit@3={md['v2']['span']['hit@3']:.4f} MRR={md['v2']['span']['MRR']:.4f} | "
                        f"v3(span) hit@3={md['v3']['span']['hit@3']:.4f} MRR={md['v3']['span']['MRR']:.4f} | "
                        f"total(span) hit@3={md['total']['span']['hit@3']:.4f} MRR={md['total']['span']['MRR']:.4f} | "
                        f"total(art_para) hit@3={md['total']['art_para']['hit@3']:.4f} MRR={md['total']['art_para']['MRR']:.4f}",
                        flush=True,
                    )
                continue
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"  [ERROR on {cond_id} E0] {err_msg}", flush=True)
                errors_by_cond[cond_id] = err_msg
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                    e0_quota_exhausted = True

        # Fallback when E0 hits daily quota: still evaluate BM25 for this condition
        if cond_id not in errors_by_cond:
            errors_by_cond[cond_id] = "Skipped E0 embedding due to prior 429 daily quota exhaustion (BM25 evaluated)."
        print(f"  [{cond_id}] Evaluating BM25-only due to E0 quota exhaustion...", flush=True)
        res_bm25 = evaluate_condition_all_methods(
            run_tag=cond_id,
            condition_id=cond_id,
            model_code="E0",
            docs=docs_by_cond[cond_id],
            embedder=embedder,
            queries_all=all_queries,
            gold_lookup=gold_lookup,
            csv_prefix="chunking",
            save_outputs=True,
            methods=("bm25",),
        )
        cond_results[cond_id] = res_bm25
        md = res_bm25["methods"]["bm25"]
        print(
            f"  [{cond_id} | bm25] "
            f"v2(span) hit@3={md['v2']['span']['hit@3']:.4f} MRR={md['v2']['span']['MRR']:.4f} | "
            f"v3(span) hit@3={md['v3']['span']['hit@3']:.4f} MRR={md['v3']['span']['MRR']:.4f} | "
            f"total(span) hit@3={md['total']['span']['hit@3']:.4f} MRR={md['total']['span']['MRR']:.4f}",
            flush=True,
        )

    # Reproducibility check on C0 and C2_o50
    repro_results: dict[str, Any] = {}
    for r_cond in ("C0", "C2_o50"):
        if r_cond in cond_results and "vector" in cond_results[r_cond]["methods"]:
            print(f"\n--- Running reproducibility check (2nd execution) for {r_cond} ---", flush=True)
            repro = verify_reproducibility(
                r_cond,
                cond_results[r_cond],
                docs_by_cond[r_cond],
                embedder,
                all_queries,
                gold_lookup,
            )
            repro_results[r_cond] = repro
            print(f"  Reproducibility {r_cond}: all_methods_identical={repro['all_methods_identical']}", flush=True)

    # Assemble summary rows in canonical ALL_CHUNKING_CONDITIONS order
    summary_rows: list[dict[str, Any]] = []
    for cond_id in ALL_CHUNKING_CONDITIONS:
        if cond_id not in cond_results:
            continue
        res = cond_results[cond_id]
        for method in ("vector", "bm25", "hybrid"):
            if method not in res["methods"]:
                continue
            md = res["methods"][method]
            summary_rows.append(
                {
                    "condition": cond_id,
                    "model": "E0",
                    "method": method,
                    "chunk_count": res["chunk_count"],
                    "corpus_mean_chars": res["corpus_mean_chars"],
                    "avg_retrieved_chunk_chars": md["avg_retrieved_chunk_chars"],
                    "v2_span_hit@1": md["v2"]["span"]["hit@1"],
                    "v2_span_hit@3": md["v2"]["span"]["hit@3"],
                    "v2_span_hit@5": md["v2"]["span"]["hit@5"],
                    "v2_span_hit@8": md["v2"]["span"]["hit@8"],
                    "v2_span_MRR": md["v2"]["span"]["MRR"],
                    "v3_span_hit@1": md["v3"]["span"]["hit@1"],
                    "v3_span_hit@3": md["v3"]["span"]["hit@3"],
                    "v3_span_hit@5": md["v3"]["span"]["hit@5"],
                    "v3_span_hit@8": md["v3"]["span"]["hit@8"],
                    "v3_span_MRR": md["v3"]["span"]["MRR"],
                    "total_span_hit@1": md["total"]["span"]["hit@1"],
                    "total_span_hit@3": md["total"]["span"]["hit@3"],
                    "total_span_hit@5": md["total"]["span"]["hit@5"],
                    "total_span_hit@8": md["total"]["span"]["hit@8"],
                    "total_span_MRR": md["total"]["span"]["MRR"],
                    "v2_art_para_hit@3": md["v2"]["art_para"]["hit@3"],
                    "v2_art_para_MRR": md["v2"]["art_para"]["MRR"],
                    "v3_art_para_hit@3": md["v3"]["art_para"]["hit@3"],
                    "v3_art_para_MRR": md["v3"]["art_para"]["MRR"],
                    "total_art_para_hit@1": md["total"]["art_para"]["hit@1"],
                    "total_art_para_hit@3": md["total"]["art_para"]["hit@3"],
                    "total_art_para_hit@5": md["total"]["art_para"]["hit@5"],
                    "total_art_para_hit@8": md["total"]["art_para"]["hit@8"],
                    "total_art_para_MRR": md["total"]["art_para"]["MRR"],
                    "total_exp_span_hit@3": md["total"]["exp_span"]["hit@3"],
                    "total_exp_span_MRR": md["total"]["exp_span"]["MRR"],
                    "v3_formal_hit@3": md["v3_by_style"]["formal"]["span"]["hit@3"],
                    "v3_formal_MRR": md["v3_by_style"]["formal"]["span"]["MRR"],
                    "v3_colloquial_hit@3": md["v3_by_style"]["colloquial"]["span"]["hit@3"],
                    "v3_colloquial_MRR": md["v3_by_style"]["colloquial"]["span"]["MRR"],
                    "v3_situation_hit@3": md["v3_by_style"]["situation"]["span"]["hit@3"],
                    "v3_situation_MRR": md["v3_by_style"]["situation"]["span"]["MRR"],
                    "v3_keyword_hit@3": md["v3_by_style"]["keyword"]["span"]["hit@3"],
                    "v3_keyword_MRR": md["v3_by_style"]["keyword"]["span"]["MRR"],
                    "doc_api_calls": res["doc_api_calls"],
                    "doc_new_embedded": res["doc_new_embedded"],
                    "doc_cache_hits": res["doc_cache_hits"],
                    "query_api_calls": res["query_api_calls"],
                    "query_new_embedded": res["query_new_embedded"],
                    "query_cache_hits": res["query_cache_hits"],
                    "embedding_elapsed_sec": res["embedding_elapsed_sec"],
                    "search_elapsed_sec": md["search_elapsed_sec"],
                }
            )

    summary_csv_path = DATA_DIR / "chunking_summary_metrics.csv"
    if summary_rows:
        with open(summary_csv_path, "w", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    completed_conds = [c for c in ALL_CHUNKING_CONDITIONS if c in cond_results]
    diff_queries_hybrid = select_representative_diff_queries(completed_conds, c0_chunk_map, method="hybrid")
    diff_queries_vector = select_representative_diff_queries(completed_conds, c0_chunk_map, method="vector")
    fig_path = plot_chunking_comparison(cond_results)

    details = {
        "total_elapsed_sec": round(time.perf_counter() - t_all0, 2),
        "completed_conditions": completed_conds,
        "errors_by_cond": errors_by_cond,
        "embedder_total_stats": embedder.stats.to_dict(),
        "reproducibility": repro_results,
        "summary_rows": summary_rows,
        "diff_queries_hybrid": diff_queries_hybrid,
        "diff_queries_vector": diff_queries_vector,
        "figure_path": str(fig_path),
    }
    details_path = DATA_DIR / "chunking_exp_details.json"
    details_path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved chunking summary CSV to {summary_csv_path}")
    print(f"Saved chunking details JSON to {details_path}")
    print(f"Saved chunking figure to {fig_path}")


def run_supplementary_e2_full12() -> None:
    """Runs all 12 chunking conditions (C0..C5) with local E2 (BAAI/bge-m3) using cached embeddings."""
    print("=== Stage 1-C Supplementary: Full 12 Conditions (C0..C5) with E2 (BAAI/bge-m3) ===", flush=True)
    t_all0 = time.perf_counter()
    _, scoped_chunks = load_scoped_c0_chunks()
    articles, gold_lookup = build_canonical_articles(scoped_chunks)
    c0_chunk_map = {c["chunk_id"]: c["text"] for c in scoped_chunks}
    _, _, all_queries = load_query_datasets()

    docs_by_cond: dict[str, list[Any]] = {}
    for cond_id in ALL_CHUNKING_CONDITIONS:
        docs_by_cond[cond_id] = build_condition_documents(cond_id, scoped_chunks, articles, gold_lookup)

    embedder = DiskCachedEmbedder("E2")
    cond_results: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for cond_id in ALL_CHUNKING_CONDITIONS:
        save_tag = f"{cond_id}_E2"
        save_files = cond_id in ("C1_o0", "C1_o30", "C1_o60", "C4", "C5")
        res = evaluate_condition_all_methods(
            run_tag=save_tag,
            condition_id=cond_id,
            model_code="E2",
            docs=docs_by_cond[cond_id],
            embedder=embedder,
            queries_all=all_queries,
            gold_lookup=gold_lookup,
            csv_prefix="chunking_E2",
            save_outputs=save_files,
        )
        cond_results[cond_id] = res
        for method in ("vector", "bm25", "hybrid"):
            md = res["methods"][method]
            summary_rows.append(
                {
                    "condition": cond_id,
                    "model": "E2",
                    "method": method,
                    "chunk_count": res["chunk_count"],
                    "corpus_mean_chars": res["corpus_mean_chars"],
                    "avg_retrieved_chunk_chars": md["avg_retrieved_chunk_chars"],
                    "v2_span_hit@1": md["v2"]["span"]["hit@1"],
                    "v2_span_hit@3": md["v2"]["span"]["hit@3"],
                    "v2_span_hit@5": md["v2"]["span"]["hit@5"],
                    "v2_span_hit@8": md["v2"]["span"]["hit@8"],
                    "v2_span_MRR": md["v2"]["span"]["MRR"],
                    "v3_span_hit@1": md["v3"]["span"]["hit@1"],
                    "v3_span_hit@3": md["v3"]["span"]["hit@3"],
                    "v3_span_hit@5": md["v3"]["span"]["hit@5"],
                    "v3_span_hit@8": md["v3"]["span"]["hit@8"],
                    "v3_span_MRR": md["v3"]["span"]["MRR"],
                    "total_span_hit@1": md["total"]["span"]["hit@1"],
                    "total_span_hit@3": md["total"]["span"]["hit@3"],
                    "total_span_hit@5": md["total"]["span"]["hit@5"],
                    "total_span_hit@8": md["total"]["span"]["hit@8"],
                    "total_span_MRR": md["total"]["span"]["MRR"],
                    "v2_art_para_hit@3": md["v2"]["art_para"]["hit@3"],
                    "v2_art_para_MRR": md["v2"]["art_para"]["MRR"],
                    "v3_art_para_hit@3": md["v3"]["art_para"]["hit@3"],
                    "v3_art_para_MRR": md["v3"]["art_para"]["MRR"],
                    "total_art_para_hit@1": md["total"]["art_para"]["hit@1"],
                    "total_art_para_hit@3": md["total"]["art_para"]["hit@3"],
                    "total_art_para_hit@5": md["total"]["art_para"]["hit@5"],
                    "total_art_para_hit@8": md["total"]["art_para"]["hit@8"],
                    "total_art_para_MRR": md["total"]["art_para"]["MRR"],
                    "total_exp_span_hit@3": md["total"]["exp_span"]["hit@3"],
                    "total_exp_span_MRR": md["total"]["exp_span"]["MRR"],
                    "v3_formal_hit@3": md["v3_by_style"]["formal"]["span"]["hit@3"],
                    "v3_formal_MRR": md["v3_by_style"]["formal"]["span"]["MRR"],
                    "v3_colloquial_hit@3": md["v3_by_style"]["colloquial"]["span"]["hit@3"],
                    "v3_colloquial_MRR": md["v3_by_style"]["colloquial"]["span"]["MRR"],
                    "v3_situation_hit@3": md["v3_by_style"]["situation"]["span"]["hit@3"],
                    "v3_situation_MRR": md["v3_by_style"]["situation"]["span"]["MRR"],
                    "v3_keyword_hit@3": md["v3_by_style"]["keyword"]["span"]["hit@3"],
                    "v3_keyword_MRR": md["v3_by_style"]["keyword"]["span"]["MRR"],
                }
            )
        hyb = res["methods"]["hybrid"]
        vec = res["methods"]["vector"]
        print(
            f"  [{cond_id} | E2] chunks={res['chunk_count']} "
            f"| vec total_span={vec['total']['span']['hit@3']:.4f}/{vec['total']['span']['MRR']:.4f} "
            f"| hyb total_span={hyb['total']['span']['hit@3']:.4f}/{hyb['total']['span']['MRR']:.4f} "
            f"(exp_span={hyb['total']['exp_span']['hit@3']:.4f}/{hyb['total']['exp_span']['MRR']:.4f})",
            flush=True,
        )

    csv_path = DATA_DIR / "chunking_summary_metrics_E2_full12.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    fig_path = plot_chunking_comparison(cond_results, suffix="_E2_full12")
    details = {
        "total_elapsed_sec": round(time.perf_counter() - t_all0, 2),
        "model": "E2",
        "embedder_total_stats": embedder.stats.to_dict(),
        "summary_rows": summary_rows,
        "figure_path": str(fig_path),
    }
    json_path = DATA_DIR / "chunking_exp_details_E2_full12.json"
    json_path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {csv_path} and {json_path}", flush=True)


if __name__ == "__main__":
    if "--e2-only" in sys.argv:
        run_supplementary_e2_full12()
    else:
        main()
