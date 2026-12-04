import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import kiwipiepy
import psycopg
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

from app.config import settings
from app.observability import extract_genai_usage, mask_sensitive_data, trace_embedding
from app.domain.violation_types import (
    VIOLATION_BASIS_MAP,
    VIOLATION_TYPES,
    is_ai_supported,
)
from app.rag.citations import find_citing_penalties, parse_article_citations

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)

ALLOWED_POS = {"NNG", "NNP", "NR", "SN", "SL", "SH", "XR", "VV", "VA"}

_kiwi_instance: kiwipiepy.Kiwi | None = None


def get_kiwi() -> kiwipiepy.Kiwi:
    global _kiwi_instance
    if _kiwi_instance is None:
        _kiwi_instance = kiwipiepy.Kiwi()
    return _kiwi_instance


def tokenize(text: str) -> list[str]:
    """Tokenizes Korean text using Kiwi morpheme analysis + legal citation regex."""
    if not text or not isinstance(text, str):
        return []

    kiwi = get_kiwi()
    tokens: list[str] = []

    for m in kiwi.tokenize(text):
        if m.tag in ALLOWED_POS:
            tokens.append(m.form)

    # Extract exact legal citations e.g. "제14조", "제46조의3", "제5항", "제2호"
    citation_pattern = re.compile(r"제\d+조(?:의\d+)?|제\d+항|제\d+호(?:의\d+)?")
    citations = citation_pattern.findall(text)
    tokens.extend(citations)

    return tokens


class BM25Index:
    """In-memory BM25 index built on current law chunks."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.corpus_tokens = [tokenize(c["content"]) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = []
        for idx in top_indices:
            results.append({
                "chunk_id": self.chunks[idx]["chunk_id"],
                "content": self.chunks[idx]["content"],
                "bm25_score": float(scores[idx]),
            })
        return results


_bm25_index_instance: BM25Index | None = None


def get_current_chunk_count(db_url: str | None = None) -> int:
    """Returns the count of active chunks (is_current = true) in safedrive.law_chunks."""
    target_db_url = db_url if db_url is not None else settings.DATABASE_URL
    conn = psycopg.connect(target_db_url, connect_timeout=10, gssencmode="disable")
    with conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM safedrive.law_chunks WHERE is_current = true;")
            row = cur.fetchone()
            count = row[0] if row else 0
    conn.close()
    return count


def get_bm25_index(db_url: str | None = None, chunks_override: list[dict[str, Any]] | None = None) -> BM25Index:
    global _bm25_index_instance
    if chunks_override is not None:
        return BM25Index(chunks_override)

    if _bm25_index_instance is None:
        target_db_url = db_url if db_url is not None else settings.DATABASE_URL
        conn = psycopg.connect(target_db_url, connect_timeout=10, gssencmode="disable")
        with conn:
            with conn.cursor() as cur:
                sql = """
                SELECT chunk_id, content
                FROM safedrive.law_chunks
                WHERE is_current = true
                ORDER BY id ASC;
                """
                cur.execute(sql)
                rows = cur.fetchall()

        chunks = [{"chunk_id": r[0], "content": r[1]} for r in rows]
        conn.close()

        active_count = get_current_chunk_count(target_db_url)
        if len(chunks) != active_count:
            raise RuntimeError(
                f"BM25 index document count ({len(chunks)}) does not match DB current active row count ({active_count})!"
            )

        _bm25_index_instance = BM25Index(chunks)

    return _bm25_index_instance


def reset_bm25_index() -> None:
    global _bm25_index_instance
    _bm25_index_instance = None


def get_query_embedding(
    query: str,
    cache_dir: str | Path = "data/law/embeddings",
    client: Any | None = None,
) -> tuple[list[float], bool]:
    """Retrieves query embedding from cache or calls Gemini API.

    Returns (embedding_vector, is_from_cache).
    """
    model_name = settings.require_gemini_embed_model()
    model_clean = model_name.replace("models/", "")
    dim = settings.EMBED_DIM

    q_bytes = query.encode("utf-8")
    q_hash = hashlib.sha256(q_bytes).hexdigest()

    cache_path = Path(cache_dir).resolve()
    if not cache_path.exists():
        cache_path = ROOT_DIR / cache_dir
    cache_path.mkdir(parents=True, exist_ok=True)

    cache_file = cache_path / f"query_cache_{model_clean}_{dim}.jsonl"

    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    if rec.get("sha256") == q_hash:
                        return rec["embedding"], True
                except Exception:  # noqa: S110
                    pass

    # Call Gemini API if not in cache
    if client is None:
        client = genai.Client(api_key=settings.require_gemini_api_key())

    api_model_id = model_name if model_name.startswith("models/") else f"models/{model_name}"

    try:
        with trace_embedding(
            name="embed_query",
            model=model_name,
            input_data={"query": mask_sensitive_data(query), "dim": dim},
        ) as emb_trace:
            res = client.models.embed_content(
                model=api_model_id,
                contents=query,
                config=types.EmbedContentConfig(
                    output_dimensionality=dim,
                    task_type="RETRIEVAL_QUERY",
                ),
            )
            if hasattr(res, "embeddings") and res.embeddings:
                vec = list(res.embeddings[0].values)
            elif hasattr(res, "embedding") and res.embedding:
                vec = list(res.embedding.values)
            else:
                raise RuntimeError("No embedding returned in response")
            emb_trace.record_success(
                output={"dimensions": len(vec)},
                usage=extract_genai_usage(res),
            )
    except Exception as exc:
        err_str = str(exc)
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota" in err_str:
            raise RuntimeError(f"Embedding API 429 Rate Limit error on query '{query}': {exc}") from exc
        raise exc

    # Append to cache file
    record = {"sha256": q_hash, "query": query, "embedding": vec}
    with open(cache_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return vec, False


def vector_search(
    query: str,
    k: int = 20,
    db_url: str | None = None,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """Performs vector similarity search against safedrive.law_chunks."""
    vec, _ = get_query_embedding(query, client=client)
    vec_str = "[" + ",".join(str(x) for x in vec) + "]"

    target_db_url = db_url if db_url is not None else settings.DATABASE_URL
    conn = psycopg.connect(target_db_url, connect_timeout=10, gssencmode="disable")

    results = []
    with conn:
        with conn.cursor() as cur:
            sql = """
            SELECT chunk_id, content, 1 - (embedding <=> %s::vector) AS similarity
            FROM safedrive.law_chunks
            WHERE is_current = true
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s;
            """
            cur.execute(sql, (vec_str, vec_str, k))
            rows = cur.fetchall()
            for r in rows:
                results.append({
                    "chunk_id": r[0],
                    "content": r[1],
                    "similarity": float(r[2]),
                })

    conn.close()
    return results


def bm25_search(query: str, k: int = 20, db_url: str | None = None) -> list[dict[str, Any]]:
    """Performs BM25 keyword search using in-memory BM25Index."""
    bm25_idx = get_bm25_index(db_url=db_url)
    return bm25_idx.search(query, k=k)


def compute_rrf(
    vector_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    top_k: int = 8,
    c: int = 60,
) -> list[dict[str, Any]]:
    """Combines vector search and BM25 search results using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    content_map: dict[str, str] = {}
    vector_ranks: dict[str, int] = {}
    bm25_ranks: dict[str, int] = {}

    for rank, item in enumerate(vector_results, 1):
        cid = item["chunk_id"]
        content_map[cid] = item["content"]
        vector_ranks[cid] = rank
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (c + rank))

    for rank, item in enumerate(bm25_results, 1):
        cid = item["chunk_id"]
        content_map[cid] = item["content"]
        bm25_ranks[cid] = rank
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (c + rank))

    sorted_chunk_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]

    results = []
    for cid in sorted_chunk_ids:
        results.append({
            "chunk_id": cid,
            "content": content_map[cid],
            "rrf_score": round(scores[cid], 6),
            "vector_rank": vector_ranks.get(cid),
            "bm25_rank": bm25_ranks.get(cid),
        })

    return results


def hybrid_search(
    query: str,
    top_k: int = 8,
    candidates: int = 20,
    db_url: str | None = None,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """Performs hybrid search by combining top vector and BM25 results with RRF."""
    vec_results = vector_search(query, k=candidates, db_url=db_url, client=client)
    bm25_res = bm25_search(query, k=candidates, db_url=db_url)
    return compute_rrf(vec_results, bm25_res, top_k=top_k)


def get_chunk_by_id(
    chunk_id: str,
    db_url: str | None = None,
    chunks_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Retrieves a single chunk by chunk_id."""
    clean_id = re.sub(r":v\d+$", "", chunk_id.strip())
    if chunks_override is not None:
        for c in chunks_override:
            c_cid = re.sub(r":v\d+$", "", c["chunk_id"].strip())
            if c_cid == clean_id or (clean_id.endswith(":0") and c_cid == clean_id[:-2]) or (c_cid.endswith(":0") and c_cid[:-2] == clean_id):
                return {"chunk_id": c["chunk_id"], "content": c["content"]}
        return None

    target_db_url = db_url if db_url is not None else settings.DATABASE_URL
    conn = psycopg.connect(target_db_url, connect_timeout=10, gssencmode="disable")
    res = None
    with conn:
        with conn.cursor() as cur:
            sql = """
            SELECT chunk_id, content
            FROM safedrive.law_chunks
            WHERE (chunk_id = %s OR chunk_id = %s) AND is_current = true
            LIMIT 1;
            """
            cur.execute(sql, (clean_id, f"{clean_id}:0"))
            row = cur.fetchone()
            if row:
                res = {"chunk_id": row[0], "content": row[1]}
    conn.close()
    return res


def type_hybrid_search(
    query: str,
    violation_type: str | None = None,
    top_k: int = 8,
    candidates: int = 20,
    db_url: str | None = None,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """Type-conditional hybrid search placing statutory basis at rank 1."""
    basis_cid = VIOLATION_BASIS_MAP.get(violation_type or "")
    if not basis_cid:
        return hybrid_search(query, top_k=top_k, candidates=candidates, db_url=db_url, client=client)

    b_chunk = get_chunk_by_id(basis_cid, db_url=db_url)
    basis_item = {
        "chunk_id": basis_cid,
        "content": b_chunk["content"] if b_chunk else "",
        "rrf_score": 1.0,
        "vector_rank": None,
        "bm25_rank": None,
    }

    hybrid_res = hybrid_search(query, top_k=candidates, candidates=candidates, db_url=db_url, client=client)
    results = [basis_item]

    for item in hybrid_res:
        if item["chunk_id"] != basis_cid:
            results.append(item)
            if len(results) >= top_k:
                break

    return results


def build_legal_context(
    query: str,
    violation_type: str | None = None,
    report_mode: str = "single",
    db_url: str | None = None,
    client: Any | None = None,
    chunks_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Builds legal context bundle with basis, citing penalties, and related hybrid chunks (SPEC 8-3, 14-6-1, T19-5)."""
    # 0. T19-5: multi 모드: 사용자 설명 기반 하이브리드 검색. 결과가 0건이어도 예외 없이 빈 묶음 반환.
    if report_mode == "multi":
        try:
            hybrid_res = hybrid_search(query, top_k=10, candidates=20, db_url=db_url, client=client)
        except Exception as exc:
            logger.warning(f"hybrid_search failed in multi mode ({exc}). Returning empty bundle.")
            hybrid_res = []

        chunk_ids = [c["chunk_id"] for c in hybrid_res]
        return {
            "basis": [],
            "penalties": [],
            "related": hybrid_res,
            "chunk_ids": chunk_ids,
            "total_chunks": len(chunk_ids),
        }

    # 1. other 유형: 법령 조문 인용 불가 (빈 묶음 반환)
    if violation_type == "other":
        return {
            "basis": [],
            "penalties": [],
            "related": [],
            "chunk_ids": [],
            "total_chunks": 0,
        }

    # 2. AI 미지원 유형 (turn_signal, night_lights, highway_lane): 검색 스킵, 지정 chunk_id만 DB 직접 조회
    if violation_type and not is_ai_supported(violation_type):
        info = VIOLATION_TYPES.get(violation_type)
        basis_cids = info.basis_chunk_ids if info else []
        basis_chunks = []
        for cid in basis_cids:
            b_chunk = get_chunk_by_id(cid, db_url=db_url, chunks_override=chunks_override)
            if b_chunk:
                basis_chunks.append(b_chunk)
        all_chunk_ids = [c["chunk_id"] for c in basis_chunks]
        return {
            "basis": basis_chunks,
            "penalties": [],
            "related": [],
            "chunk_ids": all_chunk_ids,
            "total_chunks": len(all_chunk_ids),
        }

    # 3. AI 지원 유형: 기존 하이브리드 검색 기반 번들 구성
    basis_chunks = []
    penalty_chunks = []

    basis_cid = VIOLATION_BASIS_MAP.get(violation_type or "")
    if basis_cid:
        b_chunk = get_chunk_by_id(basis_cid, db_url=db_url, chunks_override=chunks_override)
        if b_chunk:
            basis_chunks.append(b_chunk)

        parts = basis_cid.split(":")
        if len(parts) >= 3:
            art_no = parts[1]
            para_no = int(parts[2]) if parts[2].isdigit() else None
            p_cids = sorted(find_citing_penalties(art_no, para_no, db_url=db_url, chunks_override=chunks_override))
            for p_cid in p_cids:
                p_chunk = get_chunk_by_id(p_cid, db_url=db_url, chunks_override=chunks_override)
                if p_chunk:
                    penalty_chunks.append(p_chunk)

    already_included = {c["chunk_id"] for c in basis_chunks + penalty_chunks}

    hybrid_res = hybrid_search(query, top_k=10, candidates=20, db_url=db_url, client=client)
    related_chunks = []
    for item in hybrid_res:
        if item["chunk_id"] not in already_included:
            related_chunks.append(item)
            if len(related_chunks) >= 5:
                break

    all_chunk_ids = [c["chunk_id"] for c in basis_chunks + penalty_chunks + related_chunks]

    return {
        "basis": basis_chunks,
        "penalties": penalty_chunks,
        "related": related_chunks,
        "chunk_ids": all_chunk_ids,
        "total_chunks": len(all_chunk_ids),
    }
