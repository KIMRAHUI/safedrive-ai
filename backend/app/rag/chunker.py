import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import settings

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)

CIRCLE_NUM_MAP = {
    "①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5,
    "⑥": 6, "⑦": 7, "⑧": 8, "⑨": 9, "⑩": 10,
    "⑪": 11, "⑫": 12, "⑬": 13, "⑭": 14, "⑮": 15,
    "⑯": 16, "⑰": 17, "⑱": 18, "۱۹": 19, "⑳": 20,
}


def parse_paragraph_no(para_dict: dict[str, Any], fallback_idx: int) -> int | None:
    """Extracts 1-based integer paragraph number from para_dict or returns None if no paragraph number exists."""
    if not para_dict or not isinstance(para_dict, dict):
        return None
    num_str = str(para_dict.get("항번호", "")).strip()
    if not num_str:
        return None
    if num_str in CIRCLE_NUM_MAP:
        return CIRCLE_NUM_MAP[num_str]
    m = re.search(r"\d+", num_str)
    if m:
        return int(m.group(0))
    return fallback_idx


def parse_item_no_str(ho_dict: dict[str, Any], fallback_idx: int) -> str | None:
    """Extracts item number string (e.g. '7', '7의2') from ho_dict or returns None if no item number exists."""
    if not ho_dict or not isinstance(ho_dict, dict):
        return None
    raw_num = str(ho_dict.get("호번호", "")).strip().rstrip(".")
    if not raw_num:
        return None
    m = re.search(r"\d+", raw_num)
    num_part = m.group(0) if m else str(fallback_idx)
    branch = str(ho_dict.get("호가지번호", "")).strip()
    if branch and branch != "0":
        return f"{num_part}의{branch}"
    return num_part


def format_article_title_tag(
    law_name: str,
    article_no: str,
    title: str,
    paragraph_no: int | None = None,
    item_no: str | None = None,
) -> str:
    """Formats legal header tag, e.g. [도로교통법 시행규칙 제46조의3(75세 이상...) 제2항]."""
    if "의" in article_no:
        parts = article_no.split("의", 1)
        art_fmt = f"제{parts[0]}조의{parts[1]}"
    else:
        art_fmt = f"제{article_no}조"

    title_part = f"({title})" if title else ""
    tag_parts = [f"{law_name} {art_fmt}{title_part}"]

    if paragraph_no is not None:
        tag_parts.append(f"제{paragraph_no}항")

    if item_no is not None:
        if "의" in item_no:
            iparts = item_no.split("의", 1)
            item_fmt = f"제{iparts[0]}호의{iparts[1]}"
        else:
            item_fmt = f"제{item_no}호"
        tag_parts.append(item_fmt)

    return f"[{' '.join(tag_parts)}]"


def clean_text(raw_str: str, article_header: str | None = None, exact_prefix: str | None = None) -> tuple[str, str]:
    """Strips ONLY the exact prefix symbol/number, article header, and trailing amendment notes.

    Returns (cleaned_text, amend_note).
    """
    text = raw_str.strip()
    notes: list[str] = []

    # Strip trailing amendment notes (e.g. <개정 ...>, [전문개정 ...], <신설 ...>)
    while True:
        m = re.search(r"\s*([<\[][^>\]]+[>\]])\s*$", text)
        if not m:
            break
        note_content = m.group(1).strip()
        notes.insert(0, note_content)
        text = text[:m.start()].strip()

    # Strip leading article header e.g. "제14조(차로의 설치 등)" if present at start
    if article_header and text.startswith(article_header):
        text = text[len(article_header):].strip()

    # Strip ONLY the exact prefix (e.g. exact 항번호 '⑤' or 호번호 '17.') at start
    if exact_prefix and text.startswith(exact_prefix):
        text = text[len(exact_prefix):].strip()

    amend_note = " ".join(notes)
    return text, amend_note


def _flatten_strings(item: Any) -> list[str]:
    """Recursively flattens nested lists/dicts to plain string items."""
    res: list[str] = []
    if isinstance(item, str):
        s = item.strip()
        if s:
            res.append(s)
    elif isinstance(item, (list, tuple)):
        for elem in item:
            res.extend(_flatten_strings(elem))
    elif isinstance(item, dict):
        for k in ("호내용", "목내용", "목", "호"):
            if k in item:
                res.extend(_flatten_strings(item[k]))
    return res


def _normalize_list(val: Any) -> list[dict[str, Any]]:
    if isinstance(val, list):
        return [item for item in val if isinstance(item, dict)]
    elif isinstance(val, dict):
        return [val]
    return []


def _extract_item_raw_text(ho: dict[str, Any]) -> str:
    """Extracts raw text from item (호) and sub-items (목), flattening nested list structures."""
    flattened_parts = _flatten_strings(ho)
    return " ".join(flattened_parts)


def chunk_laws(
    raw_dir: str | Path = "data/law/raw",
    out_file: str | Path = "data/law/chunks/law_chunks.jsonl",
) -> dict[str, Any]:
    """Chunks law JSON files into JSONL according to Task 2 & bugfix specifications."""
    raw_path = Path(raw_dir).resolve()
    if not raw_path.exists():
        raw_path = ROOT_DIR / raw_dir

    out_path = Path(out_file).resolve()
    if not out_path.parent.exists():
        out_path = ROOT_DIR / out_file
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_file = raw_path / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_map = {item["law_id"]: item for item in manifest}

    kb_version = f"kb_{datetime.now().strftime('%Y%m%d')}"

    all_chunks: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    stats = {
        "total_chunks": 0,
        "counts_by_law": {},
        "counts_by_type": {"jo": 0, "hang": 0, "ho": 0},
        "counts_null_paragraph": {},
        "skipped": {"jeonmun": 0, "deleted": 0},
    }

    target_files = [
        ("road_traffic_act", "road_traffic_act.json"),
        ("enforcement_decree", "enforcement_decree.json"),
        ("enforcement_rule", "enforcement_rule.json"),
    ]

    for law_id, fname in target_files:
        fpath = raw_path / fname
        if not fpath.exists():
            continue

        law_meta = manifest_map.get(law_id, {})
        law_name = law_meta.get("law_name", "")
        mst = law_meta.get("mst", "")
        effective_date = law_meta.get("effective_date", "")
        promulgation_date = law_meta.get("promulgation_date", "")

        law_data = json.loads(fpath.read_text(encoding="utf-8"))
        unit_list = law_data.get("법령", {}).get("조문", {}).get("조문단위", [])

        law_chunk_count = 0
        null_para_count = 0

        for unit in unit_list:
            if not isinstance(unit, dict):
                continue

            jomun_type = str(unit.get("조문여부", "")).strip()
            if jomun_type != "조문":
                stats["skipped"]["jeonmun"] += 1
                continue

            raw_article_no = str(unit.get("조문번호", "")).strip()
            branch_no = str(unit.get("조문가지번호", "")).strip()
            if branch_no and branch_no != "0":
                article_no = f"{raw_article_no}의{branch_no}"
            else:
                article_no = raw_article_no

            if "의" in article_no:
                parts = article_no.split("의", 1)
                art_fmt = f"제{parts[0]}조의{parts[1]}"
            else:
                art_fmt = f"제{article_no}조"

            title = str(unit.get("조문제목", "")).strip()
            article_header = f"{art_fmt}({title})" if title else art_fmt

            raw_article_content = str(unit.get("조문내용", "")).strip()
            raw_paras = _normalize_list(unit.get("항"))

            # Filter valid paragraphs that have a non-empty 항번호
            valid_paras = [p for p in raw_paras if str(p.get("항번호", "")).strip()]

            if valid_paras:
                for p_idx, para in enumerate(valid_paras, 1):
                    p_no = parse_paragraph_no(para, p_idx)
                    p_num_str = str(para.get("항번호", "")).strip()
                    raw_para_text = str(para.get("항내용", "")).strip() or raw_article_content

                    ho_items = _normalize_list(para.get("호"))

                    cleaned_p_text, p_note = clean_text(raw_para_text, article_header, p_num_str)
                    if cleaned_p_text in ("삭제", "삭제.") or cleaned_p_text.startswith("삭제 "):
                        stats["skipped"]["deleted"] += 1
                        continue

                    if len(ho_items) >= 5:
                        # 1 Paragraph chunk + 1 Chunk for each item
                        p_id_str = str(p_no) if p_no is not None else "0"
                        chunk_id_p = f"{law_id}:{article_no}:{p_id_str}:0"
                        if chunk_id_p in seen_chunk_ids:
                            raise ValueError(f"Duplicate chunk_id found: {chunk_id_p}")
                        seen_chunk_ids.add(chunk_id_p)

                        p_tag = format_article_title_tag(law_name, article_no, title, paragraph_no=p_no, item_no=None)
                        text_p = f"{p_tag} {cleaned_p_text}"

                        chunk_p = {
                            "chunk_id": chunk_id_p,
                            "law_id": law_id,
                            "law_name": law_name,
                            "mst": mst,
                            "article_no": article_no,
                            "paragraph_no": p_no,
                            "item_no": None,
                            "title": title,
                            "effective_date": effective_date,
                            "promulgation_date": promulgation_date,
                            "text": text_p,
                            "raw_text": raw_para_text,
                            "amend_note": p_note,
                            "content_hash": hashlib.sha256(text_p.encode("utf-8")).hexdigest(),
                            "kb_version": kb_version,
                        }
                        all_chunks.append(chunk_p)
                        stats["counts_by_type"]["hang"] += 1
                        law_chunk_count += 1
                        if p_no is None:
                            null_para_count += 1

                        for m_idx, ho in enumerate(ho_items, 1):
                            m_no_str = parse_item_no_str(ho, m_idx)
                            raw_ho_num_str = str(ho.get("호번호", "")).strip()
                            raw_ho_text = _extract_item_raw_text(ho)
                            cleaned_ho_text, ho_note = clean_text(raw_ho_text, exact_prefix=raw_ho_num_str)
                            if cleaned_ho_text in ("삭제", "삭제.") or cleaned_ho_text.startswith("삭제 "):
                                stats["skipped"]["deleted"] += 1
                                continue

                            m_id_str = m_no_str if m_no_str is not None else "0"
                            chunk_id_ho = f"{law_id}:{article_no}:{p_id_str}:{m_id_str}"
                            if chunk_id_ho in seen_chunk_ids:
                                raise ValueError(f"Duplicate chunk_id found: {chunk_id_ho}")
                            seen_chunk_ids.add(chunk_id_ho)

                            ho_tag = format_article_title_tag(law_name, article_no, title, paragraph_no=p_no, item_no=m_no_str)
                            text_ho = f"{ho_tag} {cleaned_p_text} {cleaned_ho_text}"
                            combined_note = f"{p_note} {ho_note}".strip()

                            chunk_ho = {
                                "chunk_id": chunk_id_ho,
                                "law_id": law_id,
                                "law_name": law_name,
                                "mst": mst,
                                "article_no": article_no,
                                "paragraph_no": p_no,
                                "item_no": m_no_str,
                                "title": title,
                                "effective_date": effective_date,
                                "promulgation_date": promulgation_date,
                                "text": text_ho,
                                "raw_text": f"{raw_para_text}\n{raw_ho_text}",
                                "amend_note": combined_note,
                                "content_hash": hashlib.sha256(text_ho.encode("utf-8")).hexdigest(),
                                "kb_version": kb_version,
                            }
                            all_chunks.append(chunk_ho)
                            stats["counts_by_type"]["ho"] += 1
                            law_chunk_count += 1
                            if p_no is None:
                                null_para_count += 1

                    else:
                        # len(ho_items) <= 4: Single paragraph chunk with items appended
                        ho_raw_parts = []
                        ho_clean_parts = []
                        notes_list = [p_note] if p_note else []

                        for m_idx, ho in enumerate(ho_items, 1):
                            r_ho = _extract_item_raw_text(ho)
                            c_ho, n_ho = clean_text(r_ho)
                            if c_ho not in ("삭제", "삭제.") and not c_ho.startswith("삭제 "):
                                ho_raw_parts.append(r_ho)
                                ho_clean_parts.append(c_ho)
                                if n_ho:
                                    notes_list.append(n_ho)

                        if ho_clean_parts:
                            combined_clean = cleaned_p_text + "\n" + "\n".join(ho_clean_parts)
                            combined_raw = raw_para_text + "\n" + "\n".join(ho_raw_parts)
                        else:
                            combined_clean = cleaned_p_text
                            combined_raw = raw_para_text

                        p_id_str = str(p_no) if p_no is not None else "0"
                        chunk_id_p = f"{law_id}:{article_no}:{p_id_str}:0"
                        if chunk_id_p in seen_chunk_ids:
                            raise ValueError(f"Duplicate chunk_id found: {chunk_id_p}")
                        seen_chunk_ids.add(chunk_id_p)

                        p_tag = format_article_title_tag(law_name, article_no, title, paragraph_no=p_no, item_no=None)
                        text_p = f"{p_tag} {combined_clean}"

                        chunk_p = {
                            "chunk_id": chunk_id_p,
                            "law_id": law_id,
                            "law_name": law_name,
                            "mst": mst,
                            "article_no": article_no,
                            "paragraph_no": p_no,
                            "item_no": None,
                            "title": title,
                            "effective_date": effective_date,
                            "promulgation_date": promulgation_date,
                            "text": text_p,
                            "raw_text": combined_raw,
                            "amend_note": " ".join(notes_list).strip(),
                            "content_hash": hashlib.sha256(text_p.encode("utf-8")).hexdigest(),
                            "kb_version": kb_version,
                        }
                        all_chunks.append(chunk_p)
                        stats["counts_by_type"]["hang"] += 1
                        law_chunk_count += 1
                        if p_no is None:
                            null_para_count += 1

            else:
                # Article without paragraph (paragraph_no = None)
                p_no = None

                # Extract ho_items from raw_paras if single dict, or from unit['호']
                if raw_paras and isinstance(raw_paras[0], dict) and "호" in raw_paras[0]:
                    ho_items = _normalize_list(raw_paras[0].get("호"))
                else:
                    ho_items = _normalize_list(unit.get("호"))

                cleaned_a_text, a_note = clean_text(raw_article_content, article_header)

                if cleaned_a_text in ("삭제", "삭제.") or cleaned_a_text.startswith("삭제 "):
                    stats["skipped"]["deleted"] += 1
                    continue

                if len(ho_items) >= 5:
                    chunk_id_a = f"{law_id}:{article_no}:0:0"
                    if chunk_id_a in seen_chunk_ids:
                        raise ValueError(f"Duplicate chunk_id found: {chunk_id_a}")
                    seen_chunk_ids.add(chunk_id_a)

                    a_tag = format_article_title_tag(law_name, article_no, title, paragraph_no=None, item_no=None)
                    text_a = f"{a_tag} {cleaned_a_text}"

                    chunk_a = {
                        "chunk_id": chunk_id_a,
                        "law_id": law_id,
                        "law_name": law_name,
                        "mst": mst,
                        "article_no": article_no,
                        "paragraph_no": None,
                        "item_no": None,
                        "title": title,
                        "effective_date": effective_date,
                        "promulgation_date": promulgation_date,
                        "text": text_a,
                        "raw_text": raw_article_content,
                        "amend_note": a_note,
                        "content_hash": hashlib.sha256(text_a.encode("utf-8")).hexdigest(),
                        "kb_version": kb_version,
                    }
                    all_chunks.append(chunk_a)
                    stats["counts_by_type"]["jo"] += 1
                    law_chunk_count += 1
                    null_para_count += 1

                    for m_idx, ho in enumerate(ho_items, 1):
                        m_no_str = parse_item_no_str(ho, m_idx)
                        raw_ho_num_str = str(ho.get("호번호", "")).strip()
                        raw_ho_text = _extract_item_raw_text(ho)
                        cleaned_ho_text, ho_note = clean_text(raw_ho_text, exact_prefix=raw_ho_num_str)
                        if cleaned_ho_text in ("삭제", "삭제.") or cleaned_ho_text.startswith("삭제 "):
                            stats["skipped"]["deleted"] += 1
                            continue

                        m_id_str = m_no_str if m_no_str is not None else "0"
                        chunk_id_ho = f"{law_id}:{article_no}:0:{m_id_str}"
                        if chunk_id_ho in seen_chunk_ids:
                            raise ValueError(f"Duplicate chunk_id found: {chunk_id_ho}")
                        seen_chunk_ids.add(chunk_id_ho)

                        ho_tag = format_article_title_tag(law_name, article_no, title, paragraph_no=None, item_no=m_no_str)
                        text_ho = f"{ho_tag} {cleaned_a_text} {cleaned_ho_text}"
                        combined_note = f"{a_note} {ho_note}".strip()

                        chunk_ho = {
                            "chunk_id": chunk_id_ho,
                            "law_id": law_id,
                            "law_name": law_name,
                            "mst": mst,
                            "article_no": article_no,
                            "paragraph_no": None,
                            "item_no": m_no_str,
                            "title": title,
                            "effective_date": effective_date,
                            "promulgation_date": promulgation_date,
                            "text": text_ho,
                            "raw_text": f"{raw_article_content}\n{raw_ho_text}",
                            "amend_note": combined_note,
                            "content_hash": hashlib.sha256(text_ho.encode("utf-8")).hexdigest(),
                            "kb_version": kb_version,
                        }
                        all_chunks.append(chunk_ho)
                        stats["counts_by_type"]["ho"] += 1
                        law_chunk_count += 1
                        null_para_count += 1

                else:
                    ho_raw_parts = []
                    ho_clean_parts = []
                    notes_list = [a_note] if a_note else []

                    for m_idx, ho in enumerate(ho_items, 1):
                        r_ho = _extract_item_raw_text(ho)
                        c_ho, n_ho = clean_text(r_ho)
                        if c_ho not in ("삭제", "삭제.") and not c_ho.startswith("삭제 "):
                            ho_raw_parts.append(r_ho)
                            ho_clean_parts.append(c_ho)
                            if n_ho:
                                notes_list.append(n_ho)

                    if ho_clean_parts:
                        combined_clean = cleaned_a_text + "\n" + "\n".join(ho_clean_parts)
                        combined_raw = raw_article_content + "\n" + "\n".join(ho_raw_parts)
                    else:
                        combined_clean = cleaned_a_text
                        combined_raw = raw_article_content

                    chunk_id_a = f"{law_id}:{article_no}:0:0"
                    if chunk_id_a in seen_chunk_ids:
                        raise ValueError(f"Duplicate chunk_id found: {chunk_id_a}")
                    seen_chunk_ids.add(chunk_id_a)

                    a_tag = format_article_title_tag(law_name, article_no, title, paragraph_no=None, item_no=None)
                    text_a = f"{a_tag} {combined_clean}"

                    chunk_a = {
                        "chunk_id": chunk_id_a,
                        "law_id": law_id,
                        "law_name": law_name,
                        "mst": mst,
                        "article_no": article_no,
                        "paragraph_no": None,
                        "item_no": None,
                        "title": title,
                        "effective_date": effective_date,
                        "promulgation_date": promulgation_date,
                        "text": text_a,
                        "raw_text": combined_raw,
                        "amend_note": " ".join(notes_list).strip(),
                        "content_hash": hashlib.sha256(text_a.encode("utf-8")).hexdigest(),
                        "kb_version": kb_version,
                    }
                    all_chunks.append(chunk_a)
                    stats["counts_by_type"]["jo"] += 1
                    law_chunk_count += 1
                    null_para_count += 1

        stats["counts_by_law"][law_id] = law_chunk_count
        stats["counts_null_paragraph"][law_id] = null_para_count

    # Also parse Annex 8 if enforcement_decree.json exists
    decree_file = raw_path / "enforcement_decree.json"
    if decree_file.exists():
        from app.rag.annex import parse_annex_8

        annex8_chunks, annex8_stats = parse_annex_8(
            decree_file=decree_file,
            decree_meta=manifest_map.get("enforcement_decree", {}),
            kb_version=kb_version,
        )
        for c in annex8_chunks:
            if c["chunk_id"] in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id found in annex: {c['chunk_id']}")
            seen_chunk_ids.add(c["chunk_id"])
        all_chunks.extend(annex8_chunks)
        stats["counts_by_law"]["enforcement_decree_annex8"] = len(annex8_chunks)

    # Write out JSONL file
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


    stats["total_chunks"] = len(all_chunks)
    logger.info(f"Successfully chunked laws to {out_path}. Total chunks: {len(all_chunks)}")
    return stats
