"""Retrieval runner and evaluation metrics for RAG Lab Stage 1 (C0..C5 and E0..E3)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.retrieve import tokenize
from eval.rag_lab.chunking import (
    GoldChunkSpan,
    check_chunk_hit_article_paragraph,
    check_chunk_hit_span,
    intervals_overlap,
)
from eval.rag_lab.embedders import DiskCachedEmbedder, sha256_text

EXP_DIR = ROOT_DIR / "docs" / "experiments" / "rag_lab_20261114"
DATA_DIR = EXP_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_query_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Loads v2 (40), v3 (100), and combined (140) query datasets with dataset tags."""
    v2_path = ROOT_DIR / "eval" / "datasets" / "law_queries_v2.jsonl"
    v3_path = ROOT_DIR / "eval" / "datasets" / "law_queries_v3.jsonl"

    v2_md5 = hashlib.md5(v2_path.read_bytes()).hexdigest()
    v3_md5 = hashlib.md5(v3_path.read_bytes()).hexdigest()
    if v2_md5 != "74cffadd75215ba3b0d075aba5cbc6ea":
        raise RuntimeError(f"v2 MD5 mismatch: {v2_md5}")
    if v3_md5 != "2a8706401fb39b7d5654761b34f2929d":
        raise RuntimeError(f"v3 MD5 mismatch: {v3_md5}")

    v2_items = []
    for line in v2_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            obj["dataset"] = "v2"
            obj["style"] = obj.get("style", "v2_unlabeled")
            v2_items.append(obj)

    v3_items = []
    for line in v3_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            obj["dataset"] = "v3"
            v3_items.append(obj)

    return v2_items, v3_items, v2_items + v3_items


def check_chunk_hit_expanded_span(
    doc_meta: dict[str, Any],
    gold_ids: list[str],
    gold_lookup: dict[str, GoldChunkSpan],
) -> bool:
    """Checks whether a C4 Document's expanded_span (including ±1 neighbor paragraph) overlaps any gold chunk."""
    doc_law = str(doc_meta.get("law_id", ""))
    doc_art = str(doc_meta.get("article_no", ""))
    doc_start = int(doc_meta.get("expanded_span_start", doc_meta.get("span_start", -1)))
    doc_end = int(doc_meta.get("expanded_span_end", doc_meta.get("span_end", -1)))
    if doc_start < 0 or doc_end <= doc_start:
        return False

    for gid in gold_ids:
        g_span = gold_lookup.get(gid)
        if g_span is None:
            continue
        if g_span.law_id == doc_law and g_span.article_no == doc_art:
            if intervals_overlap(doc_start, doc_end, g_span.span_start, g_span.span_end):
                return True
    return False


def compute_metrics_from_hit_flags(hit_flags: list[bool]) -> dict[str, float]:
    """Computes hit@1, hit@3, hit@5, hit@8, and MRR (top 8) from a boolean hit list of length <= 8."""
    top8 = hit_flags[:8]
    hit_1 = 1.0 if any(top8[:1]) else 0.0
    hit_3 = 1.0 if any(top8[:3]) else 0.0
    hit_5 = 1.0 if any(top8[:5]) else 0.0
    hit_8 = 1.0 if any(top8[:8]) else 0.0
    mrr = 0.0
    for rank_idx, is_hit in enumerate(top8, 1):
        if is_hit:
            mrr = 1.0 / rank_idx
            break
    return {
        "hit@1": hit_1,
        "hit@3": hit_3,
        "hit@5": hit_5,
        "hit@8": hit_8,
        "MRR": mrr,
    }


def aggregate_query_metrics(rows: list[dict[str, Any]], prefix: str = "span") -> dict[str, float]:
    """Averages hit@1/3/5/8 and MRR across a subset of query result rows."""
    if not rows:
        return {"count": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "hit@8": 0.0, "MRR": 0.0}
    n = len(rows)
    return {
        "count": n,
        "hit@1": round(sum(float(r[f"{prefix}_hit@1"]) for r in rows) / n, 4),
        "hit@3": round(sum(float(r[f"{prefix}_hit@3"]) for r in rows) / n, 4),
        "hit@5": round(sum(float(r[f"{prefix}_hit@5"]) for r in rows) / n, 4),
        "hit@8": round(sum(float(r[f"{prefix}_hit@8"]) for r in rows) / n, 4),
        "MRR": round(sum(float(r[f"{prefix}_MRR"]) for r in rows) / n, 4),
    }


class ConditionRetriever:
    """Builds in-memory Vector + BM25 + RRF Hybrid search over a list of LangChain Documents."""

    def __init__(
        self,
        docs: list[Document],
        doc_vectors: dict[str, list[float]],
        query_vectors: dict[str, list[float]],
    ) -> None:
        self.docs = docs
        self.chunk_ids = [str(d.metadata["chunk_id"]) for d in docs]
        self.texts = [d.page_content for d in docs]

        # Build normalized embedding matrix (N, D)
        mat = np.array([doc_vectors[sha256_text(t)] for t in self.texts], dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.doc_matrix = mat / norms
        self.query_vectors = query_vectors

        # Build BM25 index using the exact service tokenizer
        self.corpus_tokens = [tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search_vector(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        q_vec = np.array(self.query_vectors[sha256_text(query)], dtype=np.float64)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        sims = self.doc_matrix @ q_vec
        # Stable sort descending
        top_indices = sorted(range(len(sims)), key=lambda i: float(sims[i]), reverse=True)[:k]
        results = []
        for rank, idx in enumerate(top_indices, 1):
            d = self.docs[idx]
            results.append(
                {
                    "rank": rank,
                    "doc_idx": idx,
                    "chunk_id": d.metadata["chunk_id"],
                    "content": d.page_content,
                    "score": round(float(sims[idx]), 6),
                    "vector_rank": rank,
                    "bm25_rank": None,
                    "metadata": d.metadata,
                }
            )
        return results

    def search_bm25(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:k]
        results = []
        for rank, idx in enumerate(top_indices, 1):
            d = self.docs[idx]
            results.append(
                {
                    "rank": rank,
                    "doc_idx": idx,
                    "chunk_id": d.metadata["chunk_id"],
                    "content": d.page_content,
                    "score": round(float(scores[idx]), 6),
                    "vector_rank": None,
                    "bm25_rank": rank,
                    "metadata": d.metadata,
                }
            )
        return results

    def search_hybrid(self, query: str, top_k: int = 8, candidates: int = 20, rrf_c: int = 60) -> list[dict[str, Any]]:
        vec_res = self.search_vector(query, k=candidates)
        bm25_res = self.search_bm25(query, k=candidates)

        rrf_scores: dict[str, float] = {}
        doc_by_cid: dict[str, dict[str, Any]] = {}
        vec_ranks: dict[str, int] = {}
        bm25_ranks: dict[str, int] = {}

        for rank, item in enumerate(vec_res, 1):
            cid = item["chunk_id"]
            doc_by_cid[cid] = item
            vec_ranks[cid] = rank
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_c + rank))

        for rank, item in enumerate(bm25_res, 1):
            cid = item["chunk_id"]
            if cid not in doc_by_cid:
                doc_by_cid[cid] = item
            bm25_ranks[cid] = rank
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_c + rank))

        sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        results = []
        for rank, cid in enumerate(sorted_cids, 1):
            base = doc_by_cid[cid]
            results.append(
                {
                    "rank": rank,
                    "doc_idx": base["doc_idx"],
                    "chunk_id": cid,
                    "content": base["content"],
                    "score": round(rrf_scores[cid], 6),
                    "vector_rank": vec_ranks.get(cid),
                    "bm25_rank": bm25_ranks.get(cid),
                    "metadata": base["metadata"],
                }
            )
        return results


def evaluate_condition_all_methods(
    run_tag: str,
    condition_id: str,
    model_code: str,
    docs: list[Document],
    embedder: DiskCachedEmbedder,
    queries_all: list[dict[str, Any]],
    gold_lookup: dict[str, GoldChunkSpan],
    csv_prefix: str = "chunking",
    save_outputs: bool = True,
    methods: tuple[str, ...] = ("vector", "bm25", "hybrid"),
) -> dict[str, Any]:
    """Embeds documents and queries (with cache), runs vector/bm25/hybrid, saves CSV & JSONL, and returns metrics."""
    t_start = time.perf_counter()

    doc_texts = [d.page_content for d in docs]
    query_texts = [q["query"] for q in queries_all]

    # Snapshot embedder counters before this condition
    doc_calls_before = embedder.stats.doc_api_or_batch_calls
    doc_new_before = embedder.stats.doc_new_embedded
    doc_hits_before = embedder.stats.doc_cache_hits
    q_calls_before = embedder.stats.query_api_or_batch_calls
    q_new_before = embedder.stats.query_new_embedded
    q_hits_before = embedder.stats.query_cache_hits

    t_emb0 = time.perf_counter()
    if any(m in ("vector", "hybrid") for m in methods):
        doc_vectors = embedder.embed_documents_with_cache(doc_texts)
        query_vectors = embedder.embed_queries_with_cache(query_texts)
    else:
        doc_vectors = {sha256_text(t): [1.0] for t in doc_texts}
        query_vectors = {sha256_text(q): [1.0] for q in query_texts}
    emb_elapsed = time.perf_counter() - t_emb0

    cond_doc_calls = embedder.stats.doc_api_or_batch_calls - doc_calls_before
    cond_doc_new = embedder.stats.doc_new_embedded - doc_new_before
    cond_doc_hits = embedder.stats.doc_cache_hits - doc_hits_before
    cond_q_calls = embedder.stats.query_api_or_batch_calls - q_calls_before
    cond_q_new = embedder.stats.query_new_embedded - q_new_before
    cond_q_hits = embedder.stats.query_cache_hits - q_hits_before

    retriever = ConditionRetriever(docs, doc_vectors, query_vectors)
    corpus_mean_chars = round(float(np.mean([len(t) for t in doc_texts])), 2) if doc_texts else 0.0

    methods_results: dict[str, Any] = {}

    for method in methods:
        t_m0 = time.perf_counter()
        per_query_rows: list[dict[str, Any]] = []
        retrieved_jsonl_records: list[dict[str, Any]] = []
        retrieved_lengths: list[int] = []

        for q_obj in queries_all:
            qid = q_obj["qid"]
            q_text = q_obj["query"]
            gold_ids = q_obj["gold"]
            dataset_name = q_obj["dataset"]
            category = q_obj.get("category", "")
            style = q_obj.get("style", "v2_unlabeled")

            if method == "vector":
                top8 = retriever.search_vector(q_text, k=8)
            elif method == "bm25":
                top8 = retriever.search_bm25(q_text, k=8)
            else:
                top8 = retriever.search_hybrid(q_text, top_k=8, candidates=20, rrf_c=60)

            span_hits = [check_chunk_hit_span(item["metadata"], gold_ids, gold_lookup) for item in top8]
            art_para_hits = [
                check_chunk_hit_article_paragraph(item["metadata"], gold_ids, gold_lookup) for item in top8
            ]
            exp_span_hits = [check_chunk_hit_expanded_span(item["metadata"], gold_ids, gold_lookup) for item in top8]

            span_m = compute_metrics_from_hit_flags(span_hits)
            art_m = compute_metrics_from_hit_flags(art_para_hits)
            exp_m = compute_metrics_from_hit_flags(exp_span_hits)

            top8_cids = [item["chunk_id"] for item in top8]
            top8_mean_len = round(float(np.mean([len(item["content"]) for item in top8])), 2) if top8 else 0.0
            retrieved_lengths.extend(len(item["content"]) for item in top8)

            first_hit_rank_span = next((i + 1 for i, h in enumerate(span_hits) if h), 0)
            first_hit_rank_art = next((i + 1 for i, h in enumerate(art_para_hits) if h), 0)

            row = {
                "condition": condition_id,
                "model": model_code,
                "method": method,
                "dataset": dataset_name,
                "qid": qid,
                "category": category,
                "style": style,
                "query": q_text,
                "gold_ids": ";".join(gold_ids),
                "span_hit@1": span_m["hit@1"],
                "span_hit@3": span_m["hit@3"],
                "span_hit@5": span_m["hit@5"],
                "span_hit@8": span_m["hit@8"],
                "span_MRR": round(span_m["MRR"], 6),
                "span_first_hit_rank": first_hit_rank_span,
                "art_para_hit@1": art_m["hit@1"],
                "art_para_hit@3": art_m["hit@3"],
                "art_para_hit@5": art_m["hit@5"],
                "art_para_hit@8": art_m["hit@8"],
                "art_para_MRR": round(art_m["MRR"], 6),
                "art_para_first_hit_rank": first_hit_rank_art,
                "exp_span_hit@1": exp_m["hit@1"],
                "exp_span_hit@3": exp_m["hit@3"],
                "exp_span_hit@5": exp_m["hit@5"],
                "exp_span_hit@8": exp_m["hit@8"],
                "exp_span_MRR": round(exp_m["MRR"], 6),
                "top8_mean_chars": top8_mean_len,
                "rank1_id": top8_cids[0] if len(top8_cids) > 0 else "",
                "rank2_id": top8_cids[1] if len(top8_cids) > 1 else "",
                "rank3_id": top8_cids[2] if len(top8_cids) > 2 else "",
                "rank4_id": top8_cids[3] if len(top8_cids) > 3 else "",
                "rank5_id": top8_cids[4] if len(top8_cids) > 4 else "",
                "rank6_id": top8_cids[5] if len(top8_cids) > 5 else "",
                "rank7_id": top8_cids[6] if len(top8_cids) > 6 else "",
                "rank8_id": top8_cids[7] if len(top8_cids) > 7 else "",
            }
            per_query_rows.append(row)

            retrieved_jsonl_records.append(
                {
                    "condition": condition_id,
                    "model": model_code,
                    "method": method,
                    "dataset": dataset_name,
                    "qid": qid,
                    "category": category,
                    "style": style,
                    "query": q_text,
                    "gold_ids": gold_ids,
                    "span_hit@3": span_m["hit@3"],
                    "span_MRR": round(span_m["MRR"], 6),
                    "art_para_hit@3": art_m["hit@3"],
                    "art_para_MRR": round(art_m["MRR"], 6),
                    "retrieved": [
                        {
                            "rank": item["rank"],
                            "chunk_id": item["chunk_id"],
                            "source_chunk_ids": item["metadata"].get("source_chunk_ids", []),
                            "law_id": item["metadata"].get("law_id"),
                            "article_no": item["metadata"].get("article_no"),
                            "paragraph_no": item["metadata"].get("paragraph_no"),
                            "item_no": item["metadata"].get("item_no"),
                            "score": item["score"],
                            "vector_rank": item["vector_rank"],
                            "bm25_rank": item["bm25_rank"],
                            "hit_span": span_hits[idx],
                            "hit_art_para": art_para_hits[idx],
                            "char_len": len(item["content"]),
                            "content": item["content"],
                        }
                        for idx, item in enumerate(top8)
                    ],
                }
            )

        method_elapsed = time.perf_counter() - t_m0

        if save_outputs:
            csv_file = DATA_DIR / f"{csv_prefix}_per_query_{run_tag}_{method}.csv"
            with open(csv_file, "w", encoding="utf-8", newline="") as f_csv:
                writer = csv.DictWriter(f_csv, fieldnames=list(per_query_rows[0].keys()))
                writer.writeheader()
                writer.writerows(per_query_rows)

            jsonl_file = DATA_DIR / f"retrieved_{run_tag}_{method}.jsonl"
            with open(jsonl_file, "w", encoding="utf-8") as f_jl:
                for rec in retrieved_jsonl_records:
                    f_jl.write(json.dumps(rec, ensure_ascii=False) + "\n")

        v2_rows = [r for r in per_query_rows if r["dataset"] == "v2"]
        v3_rows = [r for r in per_query_rows if r["dataset"] == "v3"]

        v3_by_style: dict[str, Any] = {}
        for st in ("formal", "colloquial", "situation", "keyword"):
            st_rows = [r for r in v3_rows if r["style"] == st]
            v3_by_style[st] = {
                "span": aggregate_query_metrics(st_rows, "span"),
                "art_para": aggregate_query_metrics(st_rows, "art_para"),
            }

        v3_by_category: dict[str, Any] = {}
        for cat in sorted({r["category"] for r in v3_rows}):
            c_rows = [r for r in v3_rows if r["category"] == cat]
            v3_by_category[cat] = {
                "span": aggregate_query_metrics(c_rows, "span"),
                "art_para": aggregate_query_metrics(c_rows, "art_para"),
            }

        v2_by_category: dict[str, Any] = {}
        for cat in sorted({r["category"] for r in v2_rows}):
            c_rows = [r for r in v2_rows if r["category"] == cat]
            v2_by_category[cat] = {
                "span": aggregate_query_metrics(c_rows, "span"),
                "art_para": aggregate_query_metrics(c_rows, "art_para"),
            }

        methods_results[method] = {
            "method": method,
            "search_elapsed_sec": round(method_elapsed, 4),
            "avg_retrieved_chunk_chars": round(float(np.mean(retrieved_lengths)), 2) if retrieved_lengths else 0.0,
            "v2": {
                "span": aggregate_query_metrics(v2_rows, "span"),
                "art_para": aggregate_query_metrics(v2_rows, "art_para"),
                "exp_span": aggregate_query_metrics(v2_rows, "exp_span"),
            },
            "v3": {
                "span": aggregate_query_metrics(v3_rows, "span"),
                "art_para": aggregate_query_metrics(v3_rows, "art_para"),
                "exp_span": aggregate_query_metrics(v3_rows, "exp_span"),
            },
            "total": {
                "span": aggregate_query_metrics(per_query_rows, "span"),
                "art_para": aggregate_query_metrics(per_query_rows, "art_para"),
                "exp_span": aggregate_query_metrics(per_query_rows, "exp_span"),
            },
            "v3_by_style": v3_by_style,
            "v3_by_category": v3_by_category,
            "v2_by_category": v2_by_category,
            "per_query_rows": per_query_rows,
        }

    total_cond_elapsed = time.perf_counter() - t_start
    return {
        "run_tag": run_tag,
        "condition": condition_id,
        "model": model_code,
        "chunk_count": len(docs),
        "corpus_mean_chars": corpus_mean_chars,
        "doc_api_calls": cond_doc_calls,
        "doc_new_embedded": cond_doc_new,
        "doc_cache_hits": cond_doc_hits,
        "query_api_calls": cond_q_calls,
        "query_new_embedded": cond_q_new,
        "query_cache_hits": cond_q_hits,
        "embedding_elapsed_sec": round(emb_elapsed, 4),
        "total_elapsed_sec": round(total_cond_elapsed, 4),
        "methods": methods_results,
    }
