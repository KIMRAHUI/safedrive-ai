import json
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import psycopg
from app.config import settings


def print_status_queries(cur, title: str) -> None:
    print(f"\n=== {title} ===")
    print("\n--- safedrive.kb_versions ---")
    cur.execute("select version, label, added, modified, removed, note from safedrive.kb_versions order by version;")
    rows_kb = cur.fetchall()
    for r in rows_kb:
        print(f"version: {r[0]} | label: {r[1]} | added: {r[2]} | modified: {r[3]} | removed: {r[4]} | note: {r[5]}")

    print("\n--- safedrive.law_chunks counts ---")
    cur.execute("select kb_version, is_current, count(*) from safedrive.law_chunks group by 1,2 order by 1,2;")
    rows_chunks = cur.fetchall()
    for r in rows_chunks:
        print(f"kb_version: {r[0]} | is_current: {r[1]} | count: {r[2]}")


def run_kb_fix() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    db_url = settings.DATABASE_URL
    conn = psycopg.connect(db_url, connect_timeout=10, gssencmode="disable")

    try:
        with conn:
            with conn.cursor() as cur:
                # 1. Print status before migration
                print_status_queries(cur, "실행 전 상태")

                # Fetch source_msts from version 1
                cur.execute("SELECT source_msts FROM safedrive.kb_versions WHERE version = 1;")
                row = cur.fetchone()
                if not row or not row[0]:
                    raise RuntimeError("Version 1 not found in safedrive.kb_versions")
                source_msts = row[0]

                # 2. Update version 1 in kb_versions to original values
                print("[INFO] Restoring safedrive.kb_versions version 1...")
                cur.execute("""
                    UPDATE safedrive.kb_versions
                    SET label = 'kb_20261008',
                        added = 909,
                        modified = 0,
                        removed = 5,
                        note = '도로교통법 전체 + 시행령 제93조 + 시행규칙 제16조'
                    WHERE version = 1;
                """)

                # 3. Insert version 2 into kb_versions (must precede law_chunks update due to FK)
                print("[INFO] Inserting safedrive.kb_versions version 2...")
                source_msts_str = json.dumps(source_msts, ensure_ascii=False) if isinstance(source_msts, (dict, list)) else source_msts
                cur.execute("""
                    INSERT INTO safedrive.kb_versions (version, label, source_msts, added, modified, removed, note)
                    VALUES (2, 'kb_20261012', %s, 92, 0, 0, '시행령 별표 8(범칙행위 및 범칙금액) 추가');
                """, (source_msts_str,))

                # 4. Update law_chunks for 별표 8 to kb_version 2 and id = chunk_id || ':v2'
                print("\n[INFO] Updating safedrive.law_chunks for article_no = '별표8' to kb_version = 2, id = chunk_id || ':v2'...")
                cur.execute("""
                    UPDATE safedrive.law_chunks
                    SET id = chunk_id || ':v2', kb_version = 2
                    WHERE article_no = '별표8';
                """)
                updated_count = cur.rowcount
                print(f"[INFO] Rows updated: {updated_count}")
                if updated_count != 92:
                    raise RuntimeError(f"Expected 92 rows to be updated, but got {updated_count}! Rolling back transaction.")

                # 5. Print status after migration
                print_status_queries(cur, "실행 후 상태")

        print("\n[SUCCESS] Migration committed successfully!")
    finally:
        conn.close()


if __name__ == "__main__":
    run_kb_fix()
