import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)

ITEM_START_RE = re.compile(r"^(\d+(?:의\d+)?)\.\s*(.*)")


def format_amounts(c2_lines: list[str]) -> str:
    """Formats multiple raw amount lines into a clean comma-separated string."""
    entries: list[str] = []
    curr = ""

    for line in c2_lines:
        line = line.strip()
        if not line:
            continue

        # If line starts a numbered vehicle category e.g. '1)', '2)', '3)', '4)'
        if re.match(r"^\d+\)", line):
            if curr:
                entries.append(curr)
            curr = line
        elif not curr:
            curr = line
        elif curr.endswith(":"):
            curr = f"{curr} {line}"
        else:
            # Check for other markers e.g. '가.', '나.'
            if any(line.startswith(p) for p in ("1)", "2)", "3)", "4)", "가.", "나.")):
                entries.append(curr)
                curr = line
            else:
                # Continuation of text or amount
                if curr.endswith("만원") or curr.endswith("원"):
                    entries.append(curr)
                    curr = line
                else:
                    curr = f"{curr} {line}"

    if curr:
        entries.append(curr)

    return ", ".join(entries)


def parse_annex_8(
    decree_file: str | Path = "data/law/raw/enforcement_decree.json",
    decree_meta: dict[str, Any] | None = None,
    kb_version: str = "kb_20261008",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parses Enforcement Decree Annex 8 (별표 8) into chunk dictionaries.

    Returns:
        (chunks, parse_stats)
    """
    f_path = Path(decree_file).resolve()
    if not f_path.exists():
        f_path = ROOT_DIR / decree_file
    if not f_path.exists():
        raise FileNotFoundError(f"Enforcement decree file not found: {decree_file}")

    decree_data = json.loads(f_path.read_text(encoding="utf-8"))
    byulpyo_list = decree_data.get("법령", {}).get("별표", {}).get("별표단위", [])

    target_annex = None
    for item in byulpyo_list:
        if isinstance(item, dict) and item.get("별표번호") == "0008":
            target_annex = item
            break

    if target_annex is None:
        raise ValueError("Annex 0008 (별표 8) not found in enforcement_decree.json")

    content_list = target_annex.get("별표내용", [])
    if not content_list or not isinstance(content_list[0], list):
        raise ValueError("Annex 0008 content format is invalid")

    lines = content_list[0]

    # Split table lines into row groups separated by ┠
    groups: list[list[str]] = []
    curr_group: list[str] = []
    in_table = False
    table_end_idx = len(lines)

    for i, line in enumerate(lines):
        if "┏" in line:
            continue
        if "┠" in line:
            if curr_group:
                groups.append(curr_group)
                curr_group = []
            in_table = True
            continue
        if "┗" in line:
            if curr_group:
                groups.append(curr_group)
                curr_group = []
            in_table = False
            table_end_idx = i
            break
        if in_table:
            curr_group.append(line)

    meta = decree_meta or {}
    law_id = "enforcement_decree"
    law_name = meta.get("law_name", "도로교통법 시행령")
    mst = meta.get("mst", "269411")
    effective_date = meta.get("effective_date", "20250603")
    promulgation_date = meta.get("promulgation_date", "20250602")
    title = "범칙행위 및 범칙금액(운전자)"
    article_no = "별표8"

    chunks: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    items_without_basis: list[str] = []
    total_parsed_items = 0

    for grp in groups:
        rows: list[tuple[list[str], str]] = []
        for line in grp:
            if line.startswith("┃") and line.endswith("┃"):
                cols = [c.strip() for c in line[1:-1].split("│")]
                rows.append((cols, line))

        item_starts: list[tuple[int, str, str]] = []
        for r_idx, (cols, _) in enumerate(rows):
            m = ITEM_START_RE.match(cols[0])
            if m:
                item_starts.append((r_idx, m.group(1), m.group(2)))

        grp_c2 = [rows[r][0][2] for r in range(len(rows)) if len(rows[r][0]) >= 3 and rows[r][0][2]]

        for i, (r_st, it_no, _) in enumerate(item_starts):
            total_parsed_items += 1
            r_end = item_starts[i + 1][0] if i + 1 < len(item_starts) else len(rows)

            raw_item_lines = [rows[r][1] for r in range(r_st, r_end)]
            c0_parts = [rows[r][0][0] for r in range(r_st, r_end) if len(rows[r][0]) >= 1 and rows[r][0][0]]
            c1_parts = [rows[r][0][1] for r in range(r_st, r_end) if len(rows[r][0]) >= 2 and rows[r][0][1]]
            c2_parts = [rows[r][0][2] for r in range(r_st, r_end) if len(rows[r][0]) >= 3 and rows[r][0][2]]

            c0 = "".join(c0_parts)
            c1 = "".join(c1_parts)
            chosen_c2_parts = grp_c2
            c2_formatted = format_amounts(chosen_c2_parts)

            if not c1:
                items_without_basis.append(it_no)

            chunk_id = f"{law_id}:annex8:{it_no}"
            if chunk_id in seen_chunk_ids:
                raise ValueError(f"Duplicate annex8 chunk_id: {chunk_id}")
            seen_chunk_ids.add(chunk_id)

            text = (
                f"[도로교통법 시행령 별표 8] 범칙행위: {c0} / "
                f"근거 법조문: 도로교통법 {c1} / "
                f"범칙금액: {c2_formatted}"
            )

            chunk = {
                "chunk_id": chunk_id,
                "law_id": law_id,
                "law_name": law_name,
                "mst": mst,
                "article_no": article_no,
                "paragraph_no": None,
                "item_no": it_no,
                "title": title,
                "effective_date": effective_date,
                "promulgation_date": promulgation_date,
                "text": text,
                "raw_text": "\n".join(raw_item_lines),
                "amend_note": "",
                "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "kb_version": kb_version,
            }
            chunks.append(chunk)

    # Parse 비고 (remarks) chunk from lines after table
    remarks_raw_lines = [l for l in lines[table_end_idx + 1 :] if l.strip()]
    remarks_items = []
    # Lines 295..302 contain remarks items 1 to 5
    curr_rem = ""
    for l in remarks_raw_lines:
        s = l.strip()
        if s == "비고":
            continue
        if re.match(r"^\d+\.", s):
            if curr_rem:
                remarks_items.append(curr_rem)
            curr_rem = s
        elif curr_rem:
            curr_rem = f"{curr_rem} {s}"
    if curr_rem:
        remarks_items.append(curr_rem)

    remarks_text = f"[도로교통법 시행령 별표 8] 비고\n" + "\n".join(remarks_items)
    remarks_chunk_id = f"{law_id}:annex8:비고"
    if remarks_chunk_id in seen_chunk_ids:
        raise ValueError(f"Duplicate chunk_id: {remarks_chunk_id}")
    seen_chunk_ids.add(remarks_chunk_id)

    remarks_chunk = {
        "chunk_id": remarks_chunk_id,
        "law_id": law_id,
        "law_name": law_name,
        "mst": mst,
        "article_no": article_no,
        "paragraph_no": None,
        "item_no": "비고",
        "title": title,
        "effective_date": effective_date,
        "promulgation_date": promulgation_date,
        "text": remarks_text,
        "raw_text": "\n".join(remarks_raw_lines),
        "amend_note": "",
        "content_hash": hashlib.sha256(remarks_text.encode("utf-8")).hexdigest(),
        "kb_version": kb_version,
    }
    chunks.append(remarks_chunk)

    parse_stats = {
        "total_parsed_items": total_parsed_items,
        "total_chunks": len(chunks),
        "items_without_basis": items_without_basis,
    }

    return chunks, parse_stats
