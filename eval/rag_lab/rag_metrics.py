"""Pure evaluation metrics, citation verification, article regex extraction, and prompt hashing for RAG Stage 2."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from eval.rag_lab.chunking import GoldChunkSpan, check_chunk_hit_span

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# Matches Korean law article/paragraph/annex expressions:
# Examples:
# - "제14조 제5항", "제14조제5항", "제14조(차로의 설치 등) 제5항"
# - "제13조의2 제1항", "제14조제2항·제3항·제5항", "제13조제1항부터 제3항까지 및 제5항"
# - "별표 8", "별표8"
_ARTICLE_BLOCK_RE = re.compile(
    r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?(?:\([^)]*\))?"
    r"((?:\s*(?:제\s*\d+\s*항|[·ㆍ,~부터까지및과와\s])+)?)"
)
_PARAGRAPH_NUM_RE = re.compile(r"제\s*(\d+)\s*항")
_RANGE_PARAGRAPH_RE = re.compile(r"제\s*(\d+)\s*항\s*부터\s*제\s*(\d+)\s*항\s*까지")
_ANNEX_RE = re.compile(r"별표\s*(\d+)")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def compute_prompt_hash(prompt_path: str | Path) -> dict[str, str]:
    """Computes SHA-256 and MD5 hashes and line/char counts of a prompt file."""
    path = Path(prompt_path)
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8")
    return {
        "name": path.name,
        "path": str(path),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "md5": hashlib.md5(raw_bytes).hexdigest(),
        "lines": str(len(text.splitlines())),
        "chars": str(len(text)),
    }


def get_all_prompt_hashes(prompts_dir: str | Path = PROMPTS_DIR) -> dict[str, dict[str, str]]:
    """Returns hash metadata for all .md files in prompts_dir."""
    pdir = Path(prompts_dir)
    result: dict[str, dict[str, str]] = {}
    if not pdir.exists():
        return result
    for fp in sorted(pdir.glob("*.md")):
        result[fp.name] = compute_prompt_hash(fp)
    return result


def extract_text_from_lc_content(content: Any) -> str:
    """Extracts plain string text from LangChain AIMessage.content (str or list of content blocks)."""
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    if isinstance(content, str):
        stripped = content.strip()
        if stripped.startswith("[{") and stripped.endswith("}]"):
            try:
                blocks = json.loads(stripped)
                if isinstance(blocks, list) and all(isinstance(b, dict) for b in blocks):
                    parts = [str(b["text"]) for b in blocks if "text" in b]
                    if parts:
                        return "\n".join(parts).strip()
            except Exception:
                pass
        return stripped
    return str(content).strip()


def parse_rag_json_response(raw_text: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parses LLM output into {"answer": str, "citations": list[str], "abstain": bool}.

    Returns (parsed_dict, error_reason). If valid, error_reason is None.
    """
    if raw_text is None:
        return None, "empty_response"
    extracted = extract_text_from_lc_content(raw_text)
    cleaned = _THINK_BLOCK_RE.sub("", extracted).strip()
    if not cleaned:
        return None, "empty_after_strip"

    candidate_str = cleaned
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        candidate_str = fence_match.group(1).strip()
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            candidate_str = cleaned[first_brace : last_brace + 1]

    try:
        obj = json.loads(candidate_str)
    except Exception as exc:
        return None, f"json_decode_error:{type(exc).__name__}"

    if not isinstance(obj, dict):
        return None, "json_not_object"

    if "answer" not in obj or "citations" not in obj or "abstain" not in obj:
        missing = [k for k in ("answer", "citations", "abstain") if k not in obj]
        return None, f"missing_keys:{','.join(missing)}"

    answer = obj.get("answer")
    citations = obj.get("citations")
    abstain = obj.get("abstain")

    if not isinstance(answer, str):
        return None, "invalid_type_answer"
    if not isinstance(citations, list) or not all(isinstance(c, str) for c in citations):
        return None, "invalid_type_citations"
    if not isinstance(abstain, bool):
        return None, "invalid_type_abstain"

    # Deduplicate citations preserving order
    dedup_citations: list[str] = []
    seen: set[str] = set()
    for c in citations:
        c_clean = c.strip()
        if c_clean and c_clean not in seen:
            seen.add(c_clean)
            dedup_citations.append(c_clean)

    return {
        "answer": answer.strip(),
        "citations": dedup_citations,
        "abstain": bool(abstain),
    }, None


def extract_law_references(text: str) -> list[tuple[str, int | None]]:
    """Extracts normalized (article_no, paragraph_no) tuples from Korean text.

    Examples:
    - "제14조(차로의 설치 등) 제5항" -> [("14", 5)]
    - "제13조의2 제1항" -> [("13의2", 1)]
    - "제14조제2항·제3항·제5항" -> [("14", 2), ("14", 3), ("14", 5)]
    - "제13조제1항부터 제3항까지 및 제5항" -> [("13", 1), ("13", 2), ("13", 3), ("13", 5)]
    - "제23조" -> [("23", None)]
    - "별표 8" -> [("별표8", None)]
    """
    if not text:
        return []

    refs: list[tuple[str, int | None]] = []
    seen: set[tuple[str, int | None]] = set()

    def _add(art: str, para: int | None) -> None:
        key = (art, para)
        if key not in seen:
            seen.add(key)
            refs.append(key)

    for m in _ARTICLE_BLOCK_RE.finditer(text):
        art_raw = f"{m.group(1)}의{m.group(2)}" if m.group(2) else m.group(1)
        tail = m.group(3) or ""
        paras: list[int] = []

        for rm in _RANGE_PARAGRAPH_RE.finditer(tail):
            start_p = int(rm.group(1))
            end_p = int(rm.group(2))
            if start_p <= end_p and (end_p - start_p) <= 20:
                paras.extend(range(start_p, end_p + 1))

        for pm in _PARAGRAPH_NUM_RE.finditer(tail):
            p_val = int(pm.group(1))
            if p_val not in paras:
                paras.append(p_val)

        if paras:
            for p_val in paras:
                _add(art_raw, p_val)
        else:
            _add(art_raw, None)

    for am in _ANNEX_RE.finditer(text):
        annex_no = f"별표{am.group(1)}"
        _add(annex_no, None)

    return refs


def build_reference_set_from_chunks(chunks: list[dict[str, Any]]) -> tuple[set[tuple[str, int | None]], set[str]]:
    """Builds a set of (article_no, paragraph_no) and a set of article_no from chunk metadata and content."""
    ref_pairs: set[tuple[str, int | None]] = set()
    ref_articles: set[str] = set()

    for ch in chunks:
        art = str(ch.get("article_no") or "").strip()
        para = ch.get("paragraph_no")
        para_int = int(para) if isinstance(para, int) and not isinstance(para, bool) else None
        if art:
            ref_articles.add(art)
            ref_pairs.add((art, para_int))
            ref_pairs.add((art, None))

        content = str(ch.get("content") or "")
        for r_art, r_para in extract_law_references(content):
            ref_articles.add(r_art)
            ref_pairs.add((r_art, r_para))
            ref_pairs.add((r_art, None))

    return ref_pairs, ref_articles


def reference_matches(
    ref: tuple[str, int | None],
    allowed_pairs: set[tuple[str, int | None]],
    allowed_articles: set[str],
) -> bool:
    """Checks whether an extracted (article_no, paragraph_no) matches the allowed reference set."""
    art, para = ref
    if para is None:
        return art in allowed_articles
    if (art, para) in allowed_pairs:
        return True
    # Also match if the chunk in allowed_pairs is a whole-article chunk (art, None) without paragraph subdivisions
    return (art, None) in allowed_pairs and not any(a == art and p is not None for a, p in allowed_pairs)


def verify_citations_and_references(
    *,
    parsed: dict[str, Any] | None,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verifies whether citations and article numbers in the generated response are grounded in retrieved_chunks.

    Used by the LangGraph `verify_citations` node (and triggers 1-time retry in R3 if `passed=False`).
    """
    if parsed is None:
        return {
            "passed": False,
            "failure_reasons": ["json_parse_failed"],
            "valid_citations": [],
            "hallucinated_citations": [],
            "extracted_refs": [],
            "hallucinated_refs": [],
        }

    citations: list[str] = parsed.get("citations", [])
    abstain: bool = bool(parsed.get("abstain", False))
    answer: str = str(parsed.get("answer", ""))

    allowed_ids = {str(ch.get("chunk_id")) for ch in retrieved_chunks if ch.get("chunk_id")}
    valid_citations = [c for c in citations if c in allowed_ids]
    hallucinated_citations = [c for c in citations if c not in allowed_ids]

    ctx_pairs, ctx_articles = build_reference_set_from_chunks(retrieved_chunks)
    extracted_refs = extract_law_references(answer)
    hallucinated_refs = [
        ref for ref in extracted_refs if not reference_matches(ref, ctx_pairs, ctx_articles)
    ]

    failure_reasons: list[str] = []
    if hallucinated_citations:
        failure_reasons.append(f"컨텍스트에 없는 chunk_id 인용: {hallucinated_citations}")
    if not abstain and not citations and allowed_ids:
        failure_reasons.append("abstain=false임에도 인용(citations)이 비어 있음")
    if not abstain and hallucinated_refs and allowed_ids:
        fmt_refs = [f"제{a}조" + (f" 제{p}항" if p is not None else "") if not a.startswith("별표") else a for a, p in hallucinated_refs]
        failure_reasons.append(f"컨텍스트에 없는 조문번호 언급: {fmt_refs}")

    return {
        "passed": len(failure_reasons) == 0,
        "failure_reasons": failure_reasons,
        "valid_citations": valid_citations,
        "hallucinated_citations": hallucinated_citations,
        "extracted_refs": [
            f"{a}:{p if p is not None else '*'}" for a, p in extracted_refs
        ],
        "hallucinated_refs": [
            f"{a}:{p if p is not None else '*'}" for a, p in hallucinated_refs
        ],
    }


def evaluate_single_rag_output(
    *,
    parsed: dict[str, Any] | None,
    retrieved_chunks: list[dict[str, Any]],
    gold_ids: list[str],
    gold_spans: list[dict[str, Any]],
    gold_chunks: list[dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Computes all Stage 2 per-query RAG metrics.

    Metrics:
    - parse_success: 1.0 if parsed is not None else 0.0
    - abstain: 1.0 if abstain is True else 0.0
    - citation_validity: |valid_citations| / |citations| when |citations| > 0;
      if |citations| == 0: 1.0 when abstain=True (no invalid citation), 0.0 when abstain=False.
    - citation_validity_strict_active: |valid_citations| / |citations| when |citations| > 0 else 0.0.
    - hallucinated_citation_count: number of cited chunk_ids not in retrieved_chunks.
    - citation_precision: fraction of cited chunk_ids that overlap at least one gold span.
    - citation_recall: fraction of gold spans overlapped by at least one cited chunk_id.
    - grounded_citation_recall: fraction of gold spans overlapped by at least one VALID cited chunk_id (in retrieved_chunks).
    - article_match_rate: fraction of article/paragraph refs in `answer` that exist in (retrieved_chunks U gold_chunks).
    - article_ctx_match_rate: fraction of article/paragraph refs in `answer` that exist in retrieved_chunks.
    - article_gold_match_rate: fraction of article/paragraph refs in `answer` that exist in gold_chunks.
    - hallucinated_article_count: number of article/paragraph refs in `answer` not in retrieved_chunks.
    """
    if parsed is None:
        return {
            "parse_success": 0.0,
            "abstain": 0.0,
            "cited_count": 0,
            "valid_citation_count": 0,
            "hallucinated_citation_count": 0,
            "citation_validity": 0.0,
            "citation_validity_strict_active": 0.0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "grounded_citation_recall": 0.0,
            "extracted_ref_count": 0,
            "matched_ref_union_count": 0,
            "matched_ref_ctx_count": 0,
            "matched_ref_gold_count": 0,
            "hallucinated_article_count": 0,
            "article_match_rate": 0.0,
            "article_ctx_match_rate": 0.0,
            "article_gold_match_rate": 0.0,
            "valid_citations": [],
            "hallucinated_citations": [],
            "extracted_refs": [],
            "hallucinated_refs": [],
        }

    citations: list[str] = parsed.get("citations", [])
    abstain: bool = bool(parsed.get("abstain", False))
    answer: str = str(parsed.get("answer", ""))

    ret_map = {str(ch.get("chunk_id")): ch for ch in retrieved_chunks if ch.get("chunk_id")}
    valid_citations = [c for c in citations if c in ret_map]
    hallucinated_citations = [c for c in citations if c not in ret_map]

    cited_count = len(citations)
    valid_count = len(valid_citations)
    halluc_cit_count = len(hallucinated_citations)

    if cited_count > 0:
        citation_validity = valid_count / cited_count
        citation_validity_strict_active = valid_count / cited_count
    else:
        citation_validity = 1.0 if abstain else 0.0
        citation_validity_strict_active = 0.0

    # Citation precision & recall using Stage 1 span overlap
    gold_id_set = set(gold_ids)

    def _chunk_hits_gold(cid: str, single_gold_id: str) -> bool:
        if cid == single_gold_id:
            return True
        ch_obj = ret_map.get(cid) or chunk_lookup.get(cid)
        if ch_obj is None:
            return False
        if single_gold_id in ch_obj.get("source_chunk_ids", []):
            return True
        if isinstance(gold_spans_by_id, dict) and single_gold_id in gold_spans_by_id:
            return check_chunk_hit_span(ch_obj, [single_gold_id], gold_spans_by_id)
        return False

    def _chunk_hits_any_gold(cid: str) -> bool:
        if cid in gold_id_set:
            return True
        ch_obj = ret_map.get(cid) or chunk_lookup.get(cid)
        if ch_obj is None:
            return False
        if any(gid in gold_id_set for gid in ch_obj.get("source_chunk_ids", [])):
            return True
        if isinstance(gold_spans_by_id, dict) and gold_ids:
            return check_chunk_hit_span(ch_obj, gold_ids, gold_spans_by_id)
        return False

    gold_spans_by_id = gold_spans if isinstance(gold_spans, dict) else {}

    if cited_count > 0:
        hit_cited = sum(1 for cid in citations if _chunk_hits_any_gold(cid))
        citation_precision = hit_cited / cited_count
    else:
        citation_precision = 0.0

    num_gold = len(gold_ids)
    if num_gold > 0:
        recalled_all = 0
        recalled_grounded = 0
        for gid in gold_ids:
            if any(_chunk_hits_gold(cid, gid) for cid in citations):
                recalled_all += 1
            if any(_chunk_hits_gold(cid, gid) for cid in valid_citations):
                recalled_grounded += 1
        citation_recall = recalled_all / num_gold
        grounded_citation_recall = recalled_grounded / num_gold
    else:
        citation_recall = 0.0
        grounded_citation_recall = 0.0

    # Article-paragraph reference matching in answer text
    ctx_pairs, ctx_articles = build_reference_set_from_chunks(retrieved_chunks)
    gold_pairs, gold_articles = build_reference_set_from_chunks(gold_chunks)
    union_pairs = ctx_pairs | gold_pairs
    union_articles = ctx_articles | gold_articles

    extracted_refs = extract_law_references(answer)
    ext_count = len(extracted_refs)

    matched_union = [r for r in extracted_refs if reference_matches(r, union_pairs, union_articles)]
    matched_ctx = [r for r in extracted_refs if reference_matches(r, ctx_pairs, ctx_articles)]
    matched_gold = [r for r in extracted_refs if reference_matches(r, gold_pairs, gold_articles)]
    halluc_refs = [r for r in extracted_refs if not reference_matches(r, ctx_pairs, ctx_articles)]

    if ext_count > 0:
        article_match_rate = len(matched_union) / ext_count
        article_ctx_match_rate = len(matched_ctx) / ext_count
        article_gold_match_rate = len(matched_gold) / ext_count
    else:
        article_match_rate = 1.0 if abstain else 0.0
        article_ctx_match_rate = 1.0 if abstain else 0.0
        article_gold_match_rate = 0.0

    return {
        "parse_success": 1.0,
        "abstain": 1.0 if abstain else 0.0,
        "cited_count": cited_count,
        "valid_citation_count": valid_count,
        "hallucinated_citation_count": halluc_cit_count,
        "citation_validity": round(citation_validity, 6),
        "citation_validity_strict_active": round(citation_validity_strict_active, 6),
        "citation_precision": round(citation_precision, 6),
        "citation_recall": round(citation_recall, 6),
        "grounded_citation_recall": round(grounded_citation_recall, 6),
        "extracted_ref_count": ext_count,
        "matched_ref_union_count": len(matched_union),
        "matched_ref_ctx_count": len(matched_ctx),
        "matched_ref_gold_count": len(matched_gold),
        "hallucinated_article_count": len(halluc_refs),
        "article_match_rate": round(article_match_rate, 6),
        "article_ctx_match_rate": round(article_ctx_match_rate, 6),
        "article_gold_match_rate": round(article_gold_match_rate, 6),
        "valid_citations": valid_citations,
        "hallucinated_citations": hallucinated_citations,
        "extracted_refs": [f"{a}:{p if p is not None else '*'}" for a, p in extracted_refs],
        "hallucinated_refs": [f"{a}:{p if p is not None else '*'}" for a, p in halluc_refs],
    }


def compute_paired_win_loss_tie(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric_key: str = "citation_recall",
    tol: float = 1e-6,
) -> dict[str, int | float]:
    """Computes paired win/loss/tie counts of A vs B on matching qids."""
    map_a = {str(r["qid"]): float(r.get(metric_key, 0.0)) for r in rows_a if "qid" in r}
    map_b = {str(r["qid"]): float(r.get(metric_key, 0.0)) for r in rows_b if "qid" in r}
    common_qids = sorted(set(map_a.keys()) & set(map_b.keys()))
    wins_a = 0
    wins_b = 0
    ties = 0
    for qid in common_qids:
        diff = map_a[qid] - map_b[qid]
        if diff > tol:
            wins_a += 1
        elif diff < -tol:
            wins_b += 1
        else:
            ties += 1
    return {
        "n_paired": len(common_qids),
        "metric": metric_key,
        "a_wins": wins_a,
        "b_wins": wins_b,
        "ties": ties,
    }


def compute_abstention_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes abstention accuracy and supporting metrics for expected-abstain queries."""
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "abstain_count": 0,
            "non_abstain_count": 0,
            "abstention_accuracy": 0.0,
            "hallucinated_citation_total": 0,
            "mean_latency_ms": 0.0,
            "total_tokens": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
        }
    abstain_count = sum(1 for r in rows if bool(r.get("abstain", False)))
    non_abstain_count = n - abstain_count
    hall_cit_total = sum(int(r.get("hallucinated_citation_count", 0)) for r in rows)
    mean_latency = sum(float(r.get("latency_ms", 0.0)) for r in rows) / n
    in_tok = sum(int(r.get("input_tokens", 0)) for r in rows)
    out_tok = sum(int(r.get("output_tokens", 0)) for r in rows)
    reas_tok = sum(int(r.get("reasoning_tokens", 0)) for r in rows)
    tot_tok = sum(int(r.get("total_tokens", 0)) for r in rows)
    return {
        "count": n,
        "abstain_count": abstain_count,
        "non_abstain_count": non_abstain_count,
        "abstention_accuracy": round(abstain_count / n, 4),
        "hallucinated_citation_total": hall_cit_total,
        "mean_latency_ms": round(mean_latency, 2),
        "total_tokens": tot_tok,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reas_tok,
    }
