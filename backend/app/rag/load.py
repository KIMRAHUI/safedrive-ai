import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psycopg

from app.config import settings
from app.rag.scope import KB_SCOPE_NOTE, filter_scoped_chunks

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)
KST = timezone(timedelta(hours=9))


def parse_yyyymmdd_date(val: str | None) -> date | None:
    """Parses YYYYMMDD string into datetime.date object or returns None."""
    if not val or not isinstance(val, str):
        return None
    s = val.strip()
    if len(s) == 8 and s.isdigit():
        try:
            return datetime.strptime(s, "%Y%m%d").date()
        except ValueError:
            return None
    return None


def format_vector_str(vec: list[float]) -> str:
    """Formats float list to PostgreSQL vector string format '[0.1,0.2,...]'."""
    return "[" + ",".join(str(x) for x in vec) + "]"


def load_kb_to_db(
    chunks_file: str | Path = "data/law/chunks/law_chunks.jsonl",
    embeddings_file: str | Path | None = None,
    manifest_file: str | Path = "data/law/raw/manifest.json",
    db_url: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Loads scoped law chunks and embeddings with automatic KB versioning and diff detection."""
    c_path = Path(chunks_file).resolve()
    if not c_path.exists():
        c_path = ROOT_DIR / chunks_file
    if not c_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_file}")

    m_path = Path(manifest_file).resolve()
    if not m_path.exists():
        m_path = ROOT_DIR / manifest_file

    model_clean = settings.require_gemini_embed_model().replace("models/", "")
    dim = settings.EMBED_DIM

    if embeddings_file is None:
        e_path = ROOT_DIR / "data" / "law" / "embeddings" / f"embeddings_{model_clean}_{dim}.jsonl"
    else:
        e_path = Path(embeddings_file).resolve()
        if not e_path.exists():
            e_path = ROOT_DIR / embeddings_file

    if not e_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {e_path}")

    # 1. Read manifest for source_msts
    source_msts = {}
    if m_path.exists():
        manifest_data = json.loads(m_path.read_text(encoding="utf-8"))
        for item in manifest_data:
            if isinstance(item, dict) and "law_id" in item and "mst" in item:
                source_msts[item["law_id"]] = item["mst"]

    # 2. Read embeddings map
    embeddings_map: dict[str, list[float]] = {}
    for line in e_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if "content_hash" in rec and "embedding" in rec:
                embeddings_map[rec["content_hash"]] = rec["embedding"]

    # 3. Read chunks and filter to in-scope chunks
    all_chunks = [json.loads(line) for line in c_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scoped_chunks = filter_scoped_chunks(all_chunks)
    scoped_map: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in scoped_chunks}

    # 4. Pre-flight check across all scoped chunks
    missing_chunks = [c for c in scoped_chunks if c["content_hash"] not in embeddings_map]
    if missing_chunks:
        raise RuntimeError(
            f"Pre-flight check failed: {len(missing_chunks)} of {len(scoped_chunks)} scoped chunks are missing embeddings in {e_path}. DB load aborted!"
        )

    logger.info(f"Pre-flight check passed! All {len(scoped_chunks)} scoped chunks have embeddings.")

    target_db_url = db_url if db_url is not None else settings.DATABASE_URL

    # 5. Connect to DB with timeout=10 and gssencmode=disable
    logger.info("Connecting to PostgreSQL database...")
    try:
        conn = psycopg.connect(target_db_url, connect_timeout=10, gssencmode="disable")
    except Exception as exc:
        logger.error(f"Database connection failed: {exc}")
        raise RuntimeError(f"Database connection failed: {exc}") from exc

    try:
        with conn.cursor() as cur:
            # Query max version from kb_versions
            cur.execute("SELECT COALESCE(MAX(version), 0) FROM safedrive.kb_versions;")
            max_ver_row = cur.fetchone()
            current_version = max_ver_row[0] if max_ver_row else 0

            # Query current active rows from law_chunks
            cur.execute("""
                SELECT chunk_id, content_hash
                FROM safedrive.law_chunks
                WHERE is_current = true;
            """)
            db_current_rows = cur.fetchall()
            db_current_map: dict[str, str] = {row[0]: row[1] for row in db_current_rows}

        # 6. Diff calculation
        added_cids = sorted([cid for cid in scoped_map if cid not in db_current_map])
        modified_cids = sorted([
            cid for cid in scoped_map
            if cid in db_current_map and db_current_map[cid] != scoped_map[cid]["content_hash"]
        ])
        removed_cids = sorted([cid for cid in db_current_map if cid not in scoped_map])

        # If no changes, exit early
        if not added_cids and not modified_cids and not removed_cids:
            msg = f"변경 없음, 현재 버전 {current_version}"
            print(msg)
            logger.info(msg)
            return {
                "status": "no_change",
                "current_version": current_version,
                "added": 0,
                "modified": 0,
                "removed": 0,
                "dry_run": dry_run,
            }

        new_version = current_version + 1
        label = datetime.now(KST).strftime("kb_%Y%m%d")
        note = KB_SCOPE_NOTE

        if dry_run:
            msg = (
                f"[DRY-RUN] 변경 감지: 새 버전 {new_version} ({label}) - "
                f"added: {len(added_cids)}, modified: {len(modified_cids)}, removed: {len(removed_cids)}"
            )
            print(msg)
            logger.info(msg)
            return {
                "status": "dry_run",
                "new_version": new_version,
                "label": label,
                "added": len(added_cids),
                "modified": len(modified_cids),
                "removed": len(removed_cids),
                "added_cids": added_cids,
                "modified_cids": modified_cids,
                "removed_cids": removed_cids,
                "dry_run": True,
            }

        # 7. Apply changes inside a single transaction
        with conn:
            with conn.cursor() as cur:
                # Insert new version record into kb_versions (must precede law_chunks due to FK)
                kb_sql = """
                INSERT INTO safedrive.kb_versions (version, label, source_msts, added, modified, removed, note)
                VALUES (%s, %s, %s, %s, %s, %s, %s);
                """
                cur.execute(
                    kb_sql,
                    (
                        new_version,
                        label,
                        json.dumps(source_msts, ensure_ascii=False),
                        len(added_cids),
                        len(modified_cids),
                        len(removed_cids),
                        note,
                    ),
                )

                # Deactivate modified and removed rows
                to_deactivate = sorted(modified_cids + removed_cids)
                if to_deactivate:
                    cur.execute(
                        """
                        UPDATE safedrive.law_chunks
                        SET is_current = false
                        WHERE is_current = true AND chunk_id = ANY(%s);
                        """,
                        (to_deactivate,),
                    )

                # Insert added and modified chunks with id = "{chunk_id}:v{new_version}"
                to_insert_cids = sorted(added_cids + modified_cids)
                rows_to_insert = []
                for cid in to_insert_cids:
                    c = scoped_map[cid]
                    row_id = f"{cid}:v{new_version}"
                    vec = embeddings_map[c["content_hash"]]
                    vec_str = format_vector_str(vec)
                    eff_date = parse_yyyymmdd_date(c.get("effective_date"))
                    prom_date = parse_yyyymmdd_date(c.get("promulgation_date"))

                    row = (
                        row_id,
                        cid,
                        c["law_id"],
                        c["law_name"],
                        c["mst"],
                        c["article_no"],
                        c.get("paragraph_no"),
                        c.get("item_no"),
                        c.get("title"),
                        c["text"],  # content
                        eff_date,
                        prom_date,
                        c["content_hash"],
                        new_version,
                        True,  # is_current
                        vec_str,
                    )
                    rows_to_insert.append(row)

                if rows_to_insert:
                    chunks_sql = """
                    INSERT INTO safedrive.law_chunks (
                        id, chunk_id, law_id, law_name, mst, article_no, paragraph_no, item_no, title,
                        content, effective_date, promulgation_date, content_hash, kb_version, is_current, embedding
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s
                    );
                    """
                    cur.executemany(chunks_sql, rows_to_insert)

        msg = (
            f"새 버전 {new_version} ({label}) 적재 완료 - "
            f"added: {len(added_cids)}, modified: {len(modified_cids)}, removed: {len(removed_cids)}"
        )
        print(msg)
        logger.info(msg)

        return {
            "status": "success",
            "kb_version": new_version,
            "label": label,
            "added": len(added_cids),
            "modified": len(modified_cids),
            "removed": len(removed_cids),
            "added_cids": added_cids,
            "modified_cids": modified_cids,
            "removed_cids": removed_cids,
            "note": note,
        }
    finally:
        conn.close()
