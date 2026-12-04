import logging
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings

logger = logging.getLogger(__name__)

_POOL: ConnectionPool | None = None


def get_postgres_pool() -> ConnectionPool:
    """Safedrive search_path가 강제 적용된 psycopg ConnectionPool을 반환합니다."""
    global _POOL
    if _POOL is None or _POOL.closed:
        def _configure(conn: psycopg.Connection) -> None:
            conn.execute("SET search_path = safedrive;")

        _POOL = ConnectionPool(
            conninfo=settings.DATABASE_URL,
            max_size=10,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                "options": "-c search_path=safedrive",
                "connect_timeout": 10,
                "gssencmode": "disable",
            },
            configure=_configure,
            open=True,
        )
    return _POOL


_MEMORY_CHECKPOINTER: Any | None = None


def get_memory_checkpointer() -> Any:
    """MemorySaver 인스턴스를 반환합니다 (메모리 모드 시 인스턴스 공유)."""
    global _MEMORY_CHECKPOINTER
    if _MEMORY_CHECKPOINTER is None:
        from langgraph.checkpoint.memory import MemorySaver

        _MEMORY_CHECKPOINTER = MemorySaver()
    return _MEMORY_CHECKPOINTER


def reset_memory_checkpointer() -> None:
    """테스트 격리를 위해 메모리 체크포인터를 초기화합니다."""
    global _MEMORY_CHECKPOINTER
    _MEMORY_CHECKPOINTER = None


def get_postgres_checkpointer() -> Any:
    """PostgresSaver 인스턴스를 반환합니다."""
    from langgraph.checkpoint.postgres import PostgresSaver

    pool = get_postgres_pool()
    return PostgresSaver(pool)


def get_checkpointer(checkpointer_type: str | None = None) -> Any:
    """설정 또는 지정된 타입에 따라 체크포인터를 반환합니다."""
    chosen = checkpointer_type or settings.CHECKPOINTER
    if chosen == "postgres":
        return get_postgres_checkpointer()
    return get_memory_checkpointer()


def delete_thread_checkpoints(thread_id: str, checkpointer: Any | None = None) -> None:
    """완료된 스레드의 체크포인트를 삭제합니다 (개인정보 보호, SPEC 6-3)."""
    if checkpointer is not None and hasattr(checkpointer, "delete_thread"):
        checkpointer.delete_thread(thread_id)
    else:
        cp = get_checkpointer()
        if hasattr(cp, "delete_thread"):
            cp.delete_thread(thread_id)


def get_thread_checkpoint_counts(thread_id: str) -> dict[str, int]:
    """해당 thread_id의 safedrive 체크포인트 행 수를 조회합니다."""
    pool = get_postgres_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT 
                    (SELECT COUNT(*) FROM safedrive.checkpoints WHERE thread_id = %s) AS checkpoints,
                    (SELECT COUNT(*) FROM safedrive.checkpoint_blobs WHERE thread_id = %s) AS checkpoint_blobs,
                    (SELECT COUNT(*) FROM safedrive.checkpoint_writes WHERE thread_id = %s) AS checkpoint_writes;
            """, (thread_id, thread_id, thread_id))
            row = cur.fetchone()
            c1 = int(row["checkpoints"])
            c2 = int(row["checkpoint_blobs"])
            c3 = int(row["checkpoint_writes"])
            return {
                "checkpoints": c1,
                "checkpoint_blobs": c2,
                "checkpoint_writes": c3,
                "total": c1 + c2 + c3,
            }


def query_checkpoint_tables() -> list[dict[str, str]]:
    """모든 스키마에서 이름이 checkpoint로 시작하는 테이블 목록을 조회합니다."""
    pool = get_postgres_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT table_schema, table_name 
                FROM information_schema.tables 
                WHERE table_name LIKE 'checkpoint%' 
                ORDER BY table_schema, table_name;
            """)
            return [{"schema": r["table_schema"], "table": r["table_name"]} for r in cur.fetchall()]


def setup_checkpoint_tables() -> dict[str, Any]:
    """safedrive 스키마에 LangGraph 체크포인트 테이블 생성 및 RLS 활성화 (T09-B)."""
    from langgraph.checkpoint.postgres import PostgresSaver

    # 1. 사전 확인: 기존 테이블 목록 및 search_path
    pre_tables = query_checkpoint_tables()
    safedrive_existing = [t for t in pre_tables if t["schema"] == "safedrive"]
    if safedrive_existing:
        raise RuntimeError(
            f"사전 확인 중단: safedrive 스키마에 이미 checkpoint 테이블이 존재합니다: {safedrive_existing}"
        )

    # 2. search_path 및 PostgresSaver setup 실행
    pool = get_postgres_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW search_path;")
            current_search_path = cur.fetchone()["search_path"]

        # setup 실행
        saver = PostgresSaver(conn)
        saver.setup()

    # 3. 사후 확인: safedrive 및 public 테이블 목록 확인
    post_tables = query_checkpoint_tables()
    public_created = [t for t in post_tables if t["schema"] == "public"]
    if public_created:
        raise RuntimeError(
            f"심각한 오류: public 스키마에 checkpoint 테이블이 생성되었습니다! 즉시 중단: {public_created}"
        )

    safedrive_created = [t for t in post_tables if t["schema"] == "safedrive"]

    # 4. 4개 테이블에 RLS 활성화
    target_tables = [
        "checkpoint_migrations",
        "checkpoints",
        "checkpoint_blobs",
        "checkpoint_writes",
    ]
    rls_results = []
    with pool.connection() as conn:
        with conn.cursor() as cur:
            for tbl in target_tables:
                cur.execute(f"ALTER TABLE safedrive.{tbl} ENABLE ROW LEVEL SECURITY;")

            cur.execute("""
                SELECT schemaname, tablename, rowsecurity 
                FROM pg_tables 
                WHERE schemaname = 'safedrive' AND tablename LIKE 'checkpoint%' 
                ORDER BY tablename;
            """)
            for r in cur.fetchall():
                rls_results.append({
                    "schema": r["schemaname"],
                    "table": r["tablename"],
                    "rowsecurity": bool(r["rowsecurity"]),
                })

    return {
        "pre_tables": pre_tables,
        "search_path": current_search_path,
        "safedrive_created": safedrive_created,
        "rls_results": rls_results,
    }
