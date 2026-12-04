import re
from typing import Any

import psycopg

from app.config import settings


def parse_article_citations(text: str) -> set[tuple[str, int | None]]:
    """Parses legal citations in law text and extracts (article_no_str, paragraph_no_int_or_None) pairs.

    Handles:
    - Single: "제13조제3항" -> {("13", 3)}
    - Enumeration: "제14조제2항ㆍ제3항ㆍ제5항", "제14조제2항·제3항·제5항" -> {("14", 2), ("14", 3), ("14", 5)}
    - Range: "제13조제1항부터 제3항", "제13조제1항부터 제3항까지 및 제5항"
    - Branch articles: "제53조의5", "제15조의2제3항"
    - Same article references: "같은 조제2항"
    """
    results: set[tuple[str, int | None]] = set()
    if not text or not isinstance(text, str):
        return results

    art_pattern = re.compile(
        r"(?:제(\d+)(?:조의(\d+)|의(\d+)조|조)|같은\s*조)"
    )

    matches = list(art_pattern.finditer(text))
    if not matches:
        return results

    last_article: str | None = None

    for idx, m in enumerate(matches):
        span_end = m.end()
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[span_end:next_start]

        matched_str = m.group(0)
        if "같은" in matched_str:
            art_no = last_article
        else:
            base = m.group(1)
            branch = m.group(2) or m.group(3)
            art_no = f"{base}의{branch}" if branch else base
            last_article = art_no

        if not art_no:
            continue

        paras_found = set()
        for rm in re.finditer(r"제(\d+)항부터\s*(?:제)?(\d+)항", body):
            start_p = int(rm.group(1))
            end_p = int(rm.group(2))
            for p in range(start_p, end_p + 1):
                paras_found.add(p)
                results.add((art_no, p))

        for pm in re.finditer(r"제(\d+)항", body):
            p = int(pm.group(1))
            paras_found.add(p)
            results.add((art_no, p))

        if not paras_found:
            results.add((art_no, None))

    return results


def find_citing_penalties(
    article_no: str | int,
    paragraph_no: int | None = None,
    db_url: str | None = None,
    chunks_override: list[dict[str, Any]] | None = None,
) -> set[str]:
    """Finds chunk_ids of penalty/fine articles (title contains '벌칙' or '과태료', or Annex 8) that cite the specified article and paragraph."""
    art_str = str(article_no).strip()

    if chunks_override is not None:
        penalty_chunks = [
            (c["chunk_id"], c.get("title", ""), c.get("content") or c.get("text", ""))
            for c in chunks_override
            if "벌칙" in c.get("title", "")
            or "과태료" in c.get("title", "")
            or c.get("article_no") == "별표8"
            or str(c.get("chunk_id", "")).startswith("enforcement_decree:annex8:")
        ]
    else:
        target_db_url = db_url if db_url is not None else settings.DATABASE_URL
        conn = psycopg.connect(target_db_url, connect_timeout=10, gssencmode="disable")
        with conn:
            with conn.cursor() as cur:
                sql = """
                SELECT chunk_id, title, content
                FROM safedrive.law_chunks
                WHERE is_current = true
                  AND (title LIKE '%벌칙%' OR title LIKE '%과태료%' OR article_no = '별표8')
                ORDER BY chunk_id ASC;
                """
                cur.execute(sql)
                penalty_chunks = cur.fetchall()
        conn.close()

    matching_ids: set[str] = set()
    for item in penalty_chunks:
        if isinstance(item, tuple):
            cid, title, content = item
        else:
            cid, title, content = item["chunk_id"], item["title"], item["content"]

        cited = parse_article_citations(content)
        if (art_str, paragraph_no) in cited or (art_str, None) in cited:
            matching_ids.add(cid)

    return matching_ids

