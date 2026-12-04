"""Stage 1-D: Embedding models comparison (E0, E1, E2, E3) on C0 (1,001 chunks)."""

from __future__ import annotations

import csv
import json
import sys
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
    build_canonical_articles,
    build_condition_documents,
    load_scoped_c0_chunks,
)
from eval.rag_lab.embedders import DiskCachedEmbedder, sha256_text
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


def jaccard_set(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def compute_pairwise_top3_jaccard(
    model_results: dict[str, dict[str, Any]],
    method: str = "vector",
) -> dict[str, dict[str, float]]:
    """Computes average Jaccard similarity of top-3 retrieved chunk_id sets across all 140 queries."""
    models = list(model_results.keys())
    matrix: dict[str, dict[str, float]] = {m: {} for m in models}

    rows_by_model: dict[str, dict[str, set[str]]] = {}
    for m in models:
        rows = model_results[m]["methods"][method]["per_query_rows"]
        q_map: dict[str, set[str]] = {}
        for r in rows:
            top3 = {r["rank1_id"], r["rank2_id"], r["rank3_id"]} - {""}
            q_map[r["qid"]] = top3
        rows_by_model[m] = q_map

    all_qids = list(next(iter(rows_by_model.values())).keys())
    for m1 in models:
        for m2 in models:
            scores = [jaccard_set(rows_by_model[m1][qid], rows_by_model[m2][qid]) for qid in all_qids]
            matrix[m1][m2] = round(float(np.mean(scores)), 4)
    return matrix


def compare_e1_e2_vectors(
    c0_texts: list[str],
    query_texts: list[str],
    e1_emb: DiskCachedEmbedder,
    e2_emb: DiskCachedEmbedder,
) -> dict[str, Any]:
    """Compares numerical cosine similarity and L2 difference between Ollama bge-m3 (E1) and HF BAAI/bge-m3 (E2)."""
    doc_cos: list[float] = []
    doc_l2: list[float] = []
    for t in c0_texts:
        h = sha256_text(t)
        v1 = np.array(e1_emb.doc_cache[h], dtype=np.float64)
        v2 = np.array(e2_emb.doc_cache[h], dtype=np.float64)
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        l2 = float(np.linalg.norm(v1 - v2))
        doc_cos.append(cos)
        doc_l2.append(l2)

    q_cos: list[float] = []
    q_l2: list[float] = []
    for q in query_texts:
        h = sha256_text(q)
        v1 = np.array(e1_emb.query_cache[h], dtype=np.float64)
        v2 = np.array(e2_emb.query_cache[h], dtype=np.float64)
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        l2 = float(np.linalg.norm(v1 - v2))
        q_cos.append(cos)
        q_l2.append(l2)

    return {
        "doc_cosine_mean": round(float(np.mean(doc_cos)), 6),
        "doc_cosine_min": round(float(np.min(doc_cos)), 6),
        "doc_cosine_max": round(float(np.max(doc_cos)), 6),
        "doc_l2_mean": round(float(np.mean(doc_l2)), 6),
        "doc_l2_max": round(float(np.max(doc_l2)), 6),
        "query_cosine_mean": round(float(np.mean(q_cos)), 6),
        "query_cosine_min": round(float(np.min(q_cos)), 6),
        "query_cosine_max": round(float(np.max(q_cos)), 6),
        "query_l2_mean": round(float(np.mean(q_l2)), 6),
        "query_l2_max": round(float(np.max(q_l2)), 6),
    }


def find_comparison_cases(
    c0_chunk_map: dict[str, str],
    method: str = "vector",
) -> dict[str, list[dict[str, Any]]]:
    """Finds 3 cases where E0 hit@3=1 and E1/E2 hit@3=0, and 3 cases where E1/E2 hit@3=1 and E0 hit@3=0."""
    rec_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for m in ("E0", "E1", "E2", "E3"):
        jl_path = DATA_DIR / f"retrieved_{m}_{method}.jsonl"
        q_map: dict[str, dict[str, Any]] = {}
        for line in jl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                q_map[obj["qid"]] = obj
        rec_by_model[m] = q_map

    e0_wins: list[dict[str, Any]] = []
    bge_wins: list[dict[str, Any]] = []

    for qid, r_e0 in rec_by_model["E0"].items():
        r_e1 = rec_by_model["E1"][qid]
        r_e2 = rec_by_model["E2"][qid]
        r_e3 = rec_by_model["E3"][qid]

        e0_hit = r_e0["span_hit@3"] == 1.0
        e1_hit = r_e1["span_hit@3"] == 1.0
        e2_hit = r_e2["span_hit@3"] == 1.0

        gold_texts = [
            {"chunk_id": gid, "text": c0_chunk_map.get(gid, "")}
            for gid in r_e0["gold_ids"]
        ]

        if e0_hit and (not e1_hit) and (not e2_hit):
            e0_wins.append(
                {
                    "qid": qid,
                    "dataset": r_e0["dataset"],
                    "category": r_e0["category"],
                    "style": r_e0["style"],
                    "query": r_e0["query"],
                    "gold": gold_texts,
                    "E0_MRR": r_e0["span_MRR"],
                    "E1_MRR": r_e1["span_MRR"],
                    "E2_MRR": r_e2["span_MRR"],
                    "E3_MRR": r_e3["span_MRR"],
                    "E0_top3": r_e0["retrieved"][:3],
                    "E1_top3": r_e1["retrieved"][:3],
                    "E2_top3": r_e2["retrieved"][:3],
                }
            )
        elif (not e0_hit) and (e1_hit or e2_hit):
            bge_wins.append(
                {
                    "qid": qid,
                    "dataset": r_e0["dataset"],
                    "category": r_e0["category"],
                    "style": r_e0["style"],
                    "query": r_e0["query"],
                    "gold": gold_texts,
                    "E0_MRR": r_e0["span_MRR"],
                    "E1_MRR": r_e1["span_MRR"],
                    "E2_MRR": r_e2["span_MRR"],
                    "E3_MRR": r_e3["span_MRR"],
                    "E0_top3": r_e0["retrieved"][:3],
                    "E1_top3": r_e1["retrieved"][:3],
                    "E2_top3": r_e2["retrieved"][:3],
                }
            )

    return {
        "e0_hit_bge_miss_count": len(e0_wins),
        "bge_hit_e0_miss_count": len(bge_wins),
        "e0_hit_bge_miss_top3": e0_wins[:3],
        "bge_hit_e0_miss_top3": bge_wins[:3],
    }


def plot_embedding_comparison(model_results: dict[str, dict[str, Any]]) -> Path:
    """Plots model x retrieval method hit@3 and MRR bar chart on v2 (40), v3 (100), and total (140)."""
    configure_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=150)

    models = ["E0", "E1", "E2", "E3"]
    model_labels = [
        "E0\ngemini-embedding-2\n(768d)",
        "E1\nOllama bge-m3\n(1024d)",
        "E2\nHF BAAI/bge-m3\n(1024d)",
        "E3\nHF multilingual-e5-large\n(1024d)",
    ]
    x = np.arange(len(models))
    width = 0.25

    # Panel 1: Total (140 queries) hit@3 by method
    ax1 = axes[0]
    vec_hit3 = [model_results[m]["methods"]["vector"]["total"]["span"]["hit@3"] for m in models]
    hyb_hit3 = [model_results[m]["methods"]["hybrid"]["total"]["span"]["hit@3"] for m in models]
    v3_vec_hit3 = [model_results[m]["methods"]["vector"]["v3"]["span"]["hit@3"] for m in models]
    bm25_hit3 = model_results["E0"]["methods"]["bm25"]["total"]["span"]["hit@3"]

    b1 = ax1.bar(x - width, vec_hit3, width, label="Vector (전체 140질의)", color="#2563eb")
    b2 = ax1.bar(x, hyb_hit3, width, label="Hybrid RRF (전체 140질의)", color="#059669")
    b3 = ax1.bar(x + width, v3_vec_hit3, width, label="Vector (v3 100질의)", color="#7c3aed")
    ax1.axhline(bm25_hit3, color="#dc2626", linestyle="--", linewidth=1.5, label=f"BM25 기준선 (전체={bm25_hit3:.4f})")

    ax1.set_title("임베딩 모델별 검색 단계 hit@3 비교 (C0 고정)", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_labels, fontsize=9)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("hit@3")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    # Panel 2: Total (140 queries) MRR by method
    ax2 = axes[1]
    vec_mrr = [model_results[m]["methods"]["vector"]["total"]["span"]["MRR"] for m in models]
    hyb_mrr = [model_results[m]["methods"]["hybrid"]["total"]["span"]["MRR"] for m in models]
    v3_vec_mrr = [model_results[m]["methods"]["vector"]["v3"]["span"]["MRR"] for m in models]
    bm25_mrr = model_results["E0"]["methods"]["bm25"]["total"]["span"]["MRR"]

    m1 = ax2.bar(x - width, vec_mrr, width, label="Vector (전체 140질의)", color="#2563eb")
    m2 = ax2.bar(x, hyb_mrr, width, label="Hybrid RRF (전체 140질의)", color="#059669")
    m3 = ax2.bar(x + width, v3_vec_mrr, width, label="Vector (v3 100질의)", color="#7c3aed")
    ax2.axhline(bm25_mrr, color="#dc2626", linestyle="--", linewidth=1.5, label=f"BM25 기준선 (전체={bm25_mrr:.4f})")

    ax2.set_title("임베딩 모델별 검색 단계 MRR 비교 (C0 고정)", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_labels, fontsize=9)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("MRR")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5)

    for bars in (m1, m2, m3):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    plt.tight_layout()
    out_path = FIG_DIR / "embedding_models_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    print("=== Stage 1-D: Embedding Models Comparison (C0 fixed, E0..E3) ===", flush=True)
    _, scoped_chunks = load_scoped_c0_chunks()
    articles, gold_lookup = build_canonical_articles(scoped_chunks)
    c0_docs = build_condition_documents("C0", scoped_chunks, articles, gold_lookup)
    c0_chunk_map = {c["chunk_id"]: c["text"] for c in scoped_chunks}

    v2_queries, v3_queries, all_queries = load_query_datasets()
    print(f"Loaded C0 docs={len(c0_docs)}, queries: v2={len(v2_queries)}, v3={len(v3_queries)}, total={len(all_queries)}", flush=True)

    embedders: dict[str, DiskCachedEmbedder] = {}
    model_results: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for model_code in ("E0", "E1", "E2", "E3"):
        print(f"\n--- Running model {model_code} on C0 ---", flush=True)
        emb = DiskCachedEmbedder(model_code)
        embedders[model_code] = emb
        res = evaluate_condition_all_methods(
            run_tag=model_code,
            condition_id="C0",
            model_code=model_code,
            docs=c0_docs,
            embedder=emb,
            queries_all=all_queries,
            gold_lookup=gold_lookup,
            csv_prefix="embedding",
            save_outputs=True,
        )
        res["embedder_stats"] = emb.stats.to_dict()
        model_results[model_code] = res

        for method in ("vector", "bm25", "hybrid"):
            # Include bm25 once (for E0 as reference row) AND also in summary with clear model tag
            m_data = res["methods"][method]
            summary_rows.append(
                {
                    "condition": "C0",
                    "model_code": model_code,
                    "model_name": emb.model_name,
                    "dim": emb.dim,
                    "method": method,
                    "chunk_count": res["chunk_count"],
                    "corpus_mean_chars": res["corpus_mean_chars"],
                    "v2_hit@1": m_data["v2"]["span"]["hit@1"],
                    "v2_hit@3": m_data["v2"]["span"]["hit@3"],
                    "v2_hit@5": m_data["v2"]["span"]["hit@5"],
                    "v2_hit@8": m_data["v2"]["span"]["hit@8"],
                    "v2_MRR": m_data["v2"]["span"]["MRR"],
                    "v3_hit@1": m_data["v3"]["span"]["hit@1"],
                    "v3_hit@3": m_data["v3"]["span"]["hit@3"],
                    "v3_hit@5": m_data["v3"]["span"]["hit@5"],
                    "v3_hit@8": m_data["v3"]["span"]["hit@8"],
                    "v3_MRR": m_data["v3"]["span"]["MRR"],
                    "total_hit@1": m_data["total"]["span"]["hit@1"],
                    "total_hit@3": m_data["total"]["span"]["hit@3"],
                    "total_hit@5": m_data["total"]["span"]["hit@5"],
                    "total_hit@8": m_data["total"]["span"]["hit@8"],
                    "total_MRR": m_data["total"]["span"]["MRR"],
                    "v3_formal_hit@3": m_data["v3_by_style"]["formal"]["span"]["hit@3"],
                    "v3_formal_MRR": m_data["v3_by_style"]["formal"]["span"]["MRR"],
                    "v3_colloquial_hit@3": m_data["v3_by_style"]["colloquial"]["span"]["hit@3"],
                    "v3_colloquial_MRR": m_data["v3_by_style"]["colloquial"]["span"]["MRR"],
                    "v3_situation_hit@3": m_data["v3_by_style"]["situation"]["span"]["hit@3"],
                    "v3_situation_MRR": m_data["v3_by_style"]["situation"]["span"]["MRR"],
                    "v3_keyword_hit@3": m_data["v3_by_style"]["keyword"]["span"]["hit@3"],
                    "v3_keyword_MRR": m_data["v3_by_style"]["keyword"]["span"]["MRR"],
                    "doc_new_embedded": emb.stats.doc_new_embedded,
                    "doc_cache_hits": emb.stats.doc_cache_hits,
                    "doc_api_or_batch_calls": emb.stats.doc_api_or_batch_calls,
                    "doc_elapsed_sec": round(emb.stats.doc_elapsed_sec, 4),
                    "doc_ms_per_new_chunk": round(emb.stats.doc_ms_per_new_chunk, 3),
                    "doc_ms_per_total_chunk": round(emb.stats.doc_ms_per_total_chunk, 3),
                    "query_new_embedded": emb.stats.query_new_embedded,
                    "query_cache_hits": emb.stats.query_cache_hits,
                    "query_api_or_batch_calls": emb.stats.query_api_or_batch_calls,
                    "query_elapsed_sec": round(emb.stats.query_elapsed_sec, 4),
                    "normalized_count": emb.stats.normalized_count,
                    "raw_norm_min": round(emb.stats.raw_norm_min, 6),
                    "raw_norm_max": round(emb.stats.raw_norm_max, 6),
                    "gpu_mem_before_mib": emb.stats.gpu_mem_before_mib,
                    "gpu_mem_peak_mib": emb.stats.gpu_mem_peak_mib,
                    "torch_cuda_peak_mib": round(emb.stats.torch_cuda_peak_mib, 2)
                    if emb.stats.torch_cuda_peak_mib is not None
                    else None,
                }
            )
            print(
                f"  [{model_code} | {method}] v2 hit@3={m_data['v2']['span']['hit@3']:.4f} MRR={m_data['v2']['span']['MRR']:.4f} | "
                f"v3 hit@3={m_data['v3']['span']['hit@3']:.4f} MRR={m_data['v3']['span']['MRR']:.4f} | "
                f"total hit@3={m_data['total']['span']['hit@3']:.4f} MRR={m_data['total']['span']['MRR']:.4f}",
                flush=True,
            )

    summary_csv_path = DATA_DIR / "embedding_summary_metrics.csv"
    with open(summary_csv_path, "w", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    jaccard_vector = compute_pairwise_top3_jaccard(model_results, "vector")
    jaccard_hybrid = compute_pairwise_top3_jaccard(model_results, "hybrid")
    e1_vs_e2 = compare_e1_e2_vectors(
        [d.page_content for d in c0_docs],
        [q["query"] for q in all_queries],
        embedders["E1"],
        embedders["E2"],
    )
    cases_vector = find_comparison_cases(c0_chunk_map, method="vector")
    cases_hybrid = find_comparison_cases(c0_chunk_map, method="hybrid")
    fig_path = plot_embedding_comparison(model_results)

    details = {
        "summary_rows": summary_rows,
        "embedder_stats": {m: embedders[m].stats.to_dict() for m in ("E0", "E1", "E2", "E3")},
        "jaccard_top3_vector": jaccard_vector,
        "jaccard_top3_hybrid": jaccard_hybrid,
        "e1_vs_e2_numerical": e1_vs_e2,
        "cases_vector": cases_vector,
        "cases_hybrid": cases_hybrid,
        "v3_by_category": {
            m: {
                method: model_results[m]["methods"][method]["v3_by_category"]
                for method in ("vector", "bm25", "hybrid")
            }
            for m in ("E0", "E1", "E2", "E3")
        },
        "v3_by_style": {
            m: {
                method: model_results[m]["methods"][method]["v3_by_style"]
                for method in ("vector", "bm25", "hybrid")
            }
            for m in ("E0", "E1", "E2", "E3")
        },
        "figure_path": str(fig_path),
    }

    details_path = DATA_DIR / "embedding_exp_details.json"
    details_path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary CSV to {summary_csv_path}")
    print(f"Saved details JSON to {details_path}")
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
