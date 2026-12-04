"""LangChain-based chunking conditions (C0..C5) and canonical article coordinate span mapping."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.scope import filter_scoped_chunks

HEADER_TAG_RE = re.compile(r"^(\[[^\]]+\])\s*")


def split_header_and_body(text: str) -> tuple[str, str]:
    """Splits a chunk text into (header_tag, body_text). Returns ('', text) if no bracket header."""
    if not text:
        return "", ""
    m = HEADER_TAG_RE.match(text)
    if m:
        header = m.group(1)
        body = text[m.end() :]
        return header, body
    return "", text


def classify_chunk_unit(chunk: dict[str, Any]) -> str:
    """Classifies a C0 chunk into 'annex8', 'ho', 'hang', or 'jo'."""
    if str(chunk.get("article_no", "")) == "별표8" or str(chunk.get("chunk_id", "")).startswith(
        "enforcement_decree:annex8:"
    ):
        return "annex8"
    if chunk.get("item_no") is not None:
        return "ho"
    if chunk.get("paragraph_no") is not None:
        return "hang"
    return "jo"


@dataclass(frozen=True)
class GoldChunkSpan:
    """Represents a C0 chunk's exact span in its canonical (law_id, article_no) coordinate space."""

    chunk_id: str
    law_id: str
    article_no: str
    paragraph_no: int | None
    item_no: str | None
    header: str
    body_text: str
    full_text: str
    span_start: int
    span_end: int

    @property
    def article_key(self) -> tuple[str, str]:
        return (self.law_id, self.article_no)

    @property
    def article_paragraph_key(self) -> tuple[str, str, int | None, str | None]:
        """Returns the tuple used for article+paragraph matching.

        For Annex 8, item_no distinguishes each table row; for regular articles,
        (law_id, article_no, paragraph_no, None) identifies the article & paragraph.
        """
        if self.article_no == "별표8":
            return (self.law_id, self.article_no, None, self.item_no)
        return (self.law_id, self.article_no, self.paragraph_no, None)


@dataclass
class CanonicalArticle:
    """Canonical full text of a (law_id, article_no) unit and its constituent C0 chunk spans."""

    law_id: str
    law_name: str
    article_no: str
    title: str
    full_text: str
    chunk_spans: list[GoldChunkSpan]


def load_scoped_c0_chunks(
    chunks_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Loads all chunks and scoped chunks (1,001) from data/law/chunks/law_chunks.jsonl."""
    if chunks_path is None:
        chunks_path = ROOT_DIR / "data" / "law" / "chunks" / "law_chunks.jsonl"
    p = Path(chunks_path)
    all_chunks = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    scoped_chunks = filter_scoped_chunks(all_chunks)
    return all_chunks, scoped_chunks


def build_canonical_articles(
    scoped_chunks: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], CanonicalArticle], dict[str, GoldChunkSpan]]:
    """Builds canonical article texts and exact disjoint character spans for all 1,001 C0 chunks.

    Coordinate construction rules:
    1. Group C0 chunks by `(law_id, article_no)` preserving original corpus order.
    2. For each C0 chunk in an article:
       - Extract `header` (`[...]`) and `body_text`.
       - If the chunk is an item (`ho`, `item_no is not None`) whose parent paragraph/article
         lead text is already present as an earlier chunk in the same article, extract the
         item-specific segment so the parent lead sentence is not duplicated in the canonical
         article text.
       - For the first chunk of the article, prepend the article-level header `[법령명 제X조(제목)] `
         so that the canonical article text begins with the article title and every character
         in `[0, len(article_text))` belongs to a well-defined C0 chunk span.
    3. Concatenate segments with `\\n`. Each C0 chunk `i` gets exact disjoint span `[start_i, end_i)`.
    """
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in scoped_chunks:
        key = (str(c["law_id"]).strip(), str(c["article_no"]).strip())
        grouped.setdefault(key, []).append(c)

    articles: dict[tuple[str, str], CanonicalArticle] = {}
    gold_lookup: dict[str, GoldChunkSpan] = {}

    for (law_id, article_no), group in grouped.items():
        first = group[0]
        law_name = str(first.get("law_name", "")).strip()
        title = str(first.get("title", "")).strip()

        # Map (paragraph_no, None) -> body_text for parent lead stripping in ho chunks
        parent_bodies: dict[int | None, str] = {}
        for c in group:
            if c.get("item_no") is None and article_no != "별표8":
                _, b_txt = split_header_and_body(c["text"])
                parent_bodies[c.get("paragraph_no")] = b_txt.strip()

        segments: list[str] = []
        spans: list[GoldChunkSpan] = []
        cursor = 0

        for idx, c in enumerate(group):
            cid = c["chunk_id"]
            p_no = c.get("paragraph_no")
            it_no = str(c["item_no"]) if c.get("item_no") is not None else None
            header, body = split_header_and_body(c["text"])
            body_clean = body.strip()

            if it_no is not None and article_no != "별표8":
                parent_lead = parent_bodies.get(p_no, "")
                if parent_lead and body_clean.startswith(parent_lead):
                    remainder = body_clean[len(parent_lead) :].strip()
                    if remainder:
                        body_clean = remainder

            if len(group) == 1:
                seg_text = c["text"]
            elif idx == 0:
                if article_no == "별표8":
                    art_header = "[도로교통법 시행령 별표 8]"
                else:
                    art_fmt = (
                        f"제{article_no.split('의', 1)[0]}조의{article_no.split('의', 1)[1]}"
                        if "의" in article_no
                        else f"제{article_no}조"
                    )
                    title_part = f"({title})" if title else ""
                    art_header = f"[{law_name} {art_fmt}{title_part}]"
                seg_text = f"{art_header} {body_clean}" if body_clean else art_header
            else:
                seg_text = body_clean if body_clean else header

            start = cursor
            end = start + len(seg_text)
            span_obj = GoldChunkSpan(
                chunk_id=cid,
                law_id=law_id,
                article_no=article_no,
                paragraph_no=p_no,
                item_no=it_no,
                header=header,
                body_text=body.strip(),
                full_text=c["text"],
                span_start=start,
                span_end=end,
            )
            spans.append(span_obj)
            gold_lookup[cid] = span_obj
            segments.append(seg_text)
            cursor = end + 1  # +1 for '\n' separator

        full_article_text = "\n".join(segments)
        articles[(law_id, article_no)] = CanonicalArticle(
            law_id=law_id,
            law_name=law_name,
            article_no=article_no,
            title=title,
            full_text=full_article_text,
            chunk_spans=spans,
        )

    return articles, gold_lookup


def intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Returns True iff half-open intervals [a_start, a_end) and [b_start, b_end) have >0 overlap."""
    return max(a_start, b_start) < min(a_end, b_end)


def check_chunk_hit_span(
    doc_meta: dict[str, Any],
    gold_ids: list[str],
    gold_lookup: dict[str, GoldChunkSpan],
) -> bool:
    """Checks whether a retrieved Document's character span overlaps any gold chunk's span."""
    doc_law = str(doc_meta.get("law_id", ""))
    doc_art = str(doc_meta.get("article_no", ""))
    doc_start = int(doc_meta.get("span_start", -1))
    doc_end = int(doc_meta.get("span_end", -1))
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


def check_chunk_hit_article_paragraph(
    doc_meta: dict[str, Any],
    gold_ids: list[str],
    gold_lookup: dict[str, GoldChunkSpan],
) -> bool:
    """Checks whether a retrieved Document's covered (law_id, article_no, paragraph_no) matches any gold chunk."""
    covered: list[tuple[str, str, int | None, str | None]] = doc_meta.get("covered_units", [])
    if not covered:
        law_id = str(doc_meta.get("law_id", ""))
        art_no = str(doc_meta.get("article_no", ""))
        p_no = doc_meta.get("paragraph_no")
        it_no = doc_meta.get("item_no")
        if art_no == "별표8":
            covered = [(law_id, art_no, None, str(it_no) if it_no is not None else None)]
        else:
            covered = [(law_id, art_no, p_no, None)]

    covered_set = set(covered)
    for gid in gold_ids:
        g_span = gold_lookup.get(gid)
        if g_span is None:
            continue
        if g_span.article_paragraph_key in covered_set:
            return True
    return False


def build_condition_documents(
    condition_id: str,
    scoped_chunks: list[dict[str, Any]],
    articles: dict[tuple[str, str], CanonicalArticle],
    gold_lookup: dict[str, GoldChunkSpan],
) -> list[Document]:
    """Builds LangChain Document list for a specified chunking condition:

    - 'C0': Current structural chunking (1,001 chunks, overlap 0, with header)
    - 'C1_o0', 'C1_o30', 'C1_o60': RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0/30/60)
    - 'C2_o0', 'C2_o50', 'C2_o100': RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0/50/100)
    - 'C3_o0', 'C3_o80', 'C3_o160': RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=0/80/160)
    - 'C4': Structural chunking + neighbor context (±1 chunk within the same article appended)
    - 'C5': Structural chunking without bracket header tag (header ablation)
    """
    docs: list[Document] = []

    if condition_id == "C0":
        for c in scoped_chunks:
            cid = c["chunk_id"]
            g = gold_lookup[cid]
            docs.append(
                Document(
                    page_content=c["text"],
                    metadata={
                        "chunk_id": cid,
                        "condition": "C0",
                        "law_id": g.law_id,
                        "article_no": g.article_no,
                        "paragraph_no": g.paragraph_no,
                        "item_no": g.item_no,
                        "span_start": g.span_start,
                        "span_end": g.span_end,
                        "covered_units": [g.article_paragraph_key],
                        "source_chunk_ids": [cid],
                    },
                )
            )
        return docs

    if condition_id == "C5":
        for c in scoped_chunks:
            cid = c["chunk_id"]
            g = gold_lookup[cid]
            body_only = g.body_text if g.body_text else c["text"]
            docs.append(
                Document(
                    page_content=body_only,
                    metadata={
                        "chunk_id": f"{cid}__noheader",
                        "base_chunk_id": cid,
                        "condition": "C5",
                        "law_id": g.law_id,
                        "article_no": g.article_no,
                        "paragraph_no": g.paragraph_no,
                        "item_no": g.item_no,
                        "span_start": g.span_start,
                        "span_end": g.span_end,
                        "covered_units": [g.article_paragraph_key],
                        "source_chunk_ids": [cid],
                    },
                )
            )
        return docs

    if condition_id == "C4":
        # Structural chunking + neighbor paragraph (±1 항 within the same article) appended at the end
        for (law_id, article_no), art in articles.items():
            spans = art.chunk_spans
            # Extract paragraph-level (hang) spans in order for this article
            hang_spans = [
                sp for sp in spans if sp.paragraph_no is not None and sp.item_no is None and article_no != "별표8"
            ]
            hang_idx_map = {sp.chunk_id: i for i, sp in enumerate(hang_spans)}

            for g in spans:
                neighbor_parts: list[str] = []
                expanded_start = g.span_start
                expanded_end = g.span_end
                if g.chunk_id in hang_idx_map and len(hang_spans) > 1:
                    h_idx = hang_idx_map[g.chunk_id]
                    if h_idx > 0:
                        prev_g = hang_spans[h_idx - 1]
                        if prev_g.body_text:
                            neighbor_parts.append(f"[앞 항(제{prev_g.paragraph_no}항)] {prev_g.body_text}")
                        expanded_start = min(expanded_start, prev_g.span_start)
                    if h_idx + 1 < len(hang_spans):
                        next_g = hang_spans[h_idx + 1]
                        if next_g.body_text:
                            neighbor_parts.append(f"[뒤 항(제{next_g.paragraph_no}항)] {next_g.body_text}")
                        expanded_end = max(expanded_end, next_g.span_end)

                if neighbor_parts:
                    aug_text = g.full_text + "\n" + "\n".join(neighbor_parts)
                else:
                    aug_text = g.full_text

                docs.append(
                    Document(
                        page_content=aug_text,
                        metadata={
                            "chunk_id": f"{g.chunk_id}__ctx",
                            "base_chunk_id": g.chunk_id,
                            "condition": "C4",
                            "law_id": law_id,
                            "article_no": article_no,
                            "paragraph_no": g.paragraph_no,
                            "item_no": g.item_no,
                            "span_start": g.span_start,
                            "span_end": g.span_end,
                            "expanded_span_start": expanded_start,
                            "expanded_span_end": expanded_end,
                            "covered_units": [g.article_paragraph_key],
                            "source_chunk_ids": [g.chunk_id],
                        },
                    )
                )
        return docs

    # RecursiveCharacterTextSplitter conditions: C1_o*, C2_o*, C3_o*
    m = re.match(r"^C([123])_o(\d+)$", condition_id)
    if not m:
        raise ValueError(f"Unknown chunking condition_id: {condition_id}")

    size_map = {"1": 300, "2": 500, "3": 800}
    chunk_size = size_map[m.group(1)]
    chunk_overlap = int(m.group(2))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for (law_id, article_no), art in articles.items():
        base_doc = Document(
            page_content=art.full_text,
            metadata={"law_id": law_id, "article_no": article_no},
        )
        split_docs = splitter.split_documents([base_doc])
        for s_idx, s_doc in enumerate(split_docs):
            s_text = s_doc.page_content
            start_idx = int(s_doc.metadata.get("start_index", 0))
            end_idx = start_idx + len(s_text)

            overlapping_spans = [
                sp
                for sp in art.chunk_spans
                if intervals_overlap(start_idx, end_idx, sp.span_start, sp.span_end)
            ]
            covered_units = []
            seen_u = set()
            for sp in overlapping_spans:
                u = sp.article_paragraph_key
                if u not in seen_u:
                    seen_u.add(u)
                    covered_units.append(u)

            src_cids = [sp.chunk_id for sp in overlapping_spans]
            first_p = overlapping_spans[0].paragraph_no if overlapping_spans else None
            first_it = overlapping_spans[0].item_no if overlapping_spans else None

            cid = f"{law_id}:{article_no}:{condition_id}:{s_idx}"
            docs.append(
                Document(
                    page_content=s_text,
                    metadata={
                        "chunk_id": cid,
                        "condition": condition_id,
                        "chunk_size_param": chunk_size,
                        "chunk_overlap_param": chunk_overlap,
                        "law_id": law_id,
                        "article_no": article_no,
                        "paragraph_no": first_p,
                        "item_no": first_it,
                        "span_start": start_idx,
                        "span_end": end_idx,
                        "covered_units": covered_units,
                        "source_chunk_ids": src_cids,
                    },
                )
            )

    return docs


ALL_CHUNKING_CONDITIONS = [
    "C0",
    "C1_o0",
    "C1_o30",
    "C1_o60",
    "C2_o0",
    "C2_o50",
    "C2_o100",
    "C3_o0",
    "C3_o80",
    "C3_o160",
    "C4",
    "C5",
]
