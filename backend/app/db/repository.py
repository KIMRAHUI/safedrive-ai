import logging
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Protocol

from app.config import settings

logger = logging.getLogger(__name__)

IN_PROGRESS_STATUSES: tuple[str, ...] = (
    "queued",
    "running",
    "awaiting_inputs",
    "drafting",
    "awaiting_review",
)
TERMINAL_STATUSES: tuple[str, ...] = (
    "completed",
    "aborted",
    "failed",
    "expired",
)

ANALYSES_COLUMNS: frozenset[str] = frozenset({
    "id",
    "user_id",
    "violation_type",
    "status",
    "occurred_at",
    "address_road",
    "address_jibun",
    "place_name",
    "location_lat",
    "location_lng",
    "video_meta",
    "video_model_used",
    "ai_candidate",
    "regenerate_count",
    "error_code",
    "created_at",
    "updated_at",
})

_CURRENT_NOW_FN: Callable[[], datetime] = lambda: datetime.now(timezone.utc)


def set_current_now_fn(now_fn: Callable[[], datetime] | None) -> None:
    """테스트에서 현재 시각(UTC) 함수를 주입하거나 초기화합니다."""
    global _CURRENT_NOW_FN
    _CURRENT_NOW_FN = now_fn or (lambda: datetime.now(timezone.utc))


def get_current_utc_now(now: datetime | None = None) -> datetime:
    """현재 시각(또는 주입된 시각)을 UTC timezone-aware datetime으로 반환합니다."""
    curr = now if now is not None else _CURRENT_NOW_FN()
    if curr.tzinfo is None:
        return curr.replace(tzinfo=timezone.utc)
    return curr.astimezone(timezone.utc)


def get_daily_boundary_utc(now: datetime | None = None) -> datetime:
    """하루 한도 집계를 위한 일일 경계 시각(UTC 자정 = 한국 시간 09:00)을 계산합니다."""
    curr = get_current_utc_now(now)
    return curr.replace(hour=0, minute=0, second=0, microsecond=0)


def parse_datetime_utc(val: Any) -> datetime:
    """ISO 8601 문자열 또는 datetime 객체를 UTC timezone-aware datetime으로 변환합니다."""
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return datetime.fromtimestamp(0, tz=timezone.utc)


class DuplicateNicknameError(Exception):
    """닉네임 중복 시 발생하는 예외."""


def serialize_db_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """DB 딕셔너리 행의 UUID 및 Datetime을 직렬화 가능한 형태로 변환합니다."""
    if not row:
        return None
    res: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, uuid.UUID):
            res[k] = str(v)
        elif hasattr(v, "isoformat"):
            res[k] = v.isoformat()
        else:
            res[k] = v
    return res


class AnalysisRepository(Protocol):
    """safedrive.drive_users, analyses, reports, feedback 저장을 위한 추상 인터페이스."""

    def find_or_create_user(self, provider: str, provider_user_id: str) -> dict[str, Any]: ...
    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None: ...
    def is_nickname_taken(self, nickname: str) -> bool: ...
    def set_user_nickname(self, user_id: str, nickname: str) -> dict[str, Any] | None: ...
    def list_user_analysis_ids(self, user_id: str) -> list[str]: ...
    def delete_user(self, user_id: str) -> bool: ...
    def create_analysis(self, data: dict[str, Any]) -> dict[str, Any]: ...
    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None: ...
    def update_analysis(self, analysis_id: str, updates: dict[str, Any]) -> dict[str, Any] | None: ...
    def delete_analysis(self, analysis_id: str) -> bool: ...
    def count_user_daily_analyses(self, user_id: str, since: datetime | None = None) -> int: ...
    def count_global_daily_analyses(self, since: datetime | None = None) -> int: ...
    def count_user_in_progress_analyses(self, user_id: str) -> int: ...
    def get_user_in_progress_analysis(self, user_id: str) -> dict[str, Any] | None: ...
    def list_expired_in_progress_analyses(self, cutoff: datetime) -> list[dict[str, Any]]: ...
    def create_report(self, data: dict[str, Any]) -> dict[str, Any]: ...
    def get_report(self, report_id: str) -> dict[str, Any] | None: ...
    def get_report_by_analysis(self, analysis_id: str) -> dict[str, Any] | None: ...
    def list_reports(self, user_id: str, limit: int = 10, offset: int = 0) -> tuple[list[dict[str, Any]], int]: ...
    def delete_report_or_analysis(self, id_val: str, user_id: str) -> bool: ...



class PostgresAnalysisRepository:
    """Supabase Postgres safedrive 스키마를 사용하는 저장소 구현체."""

    def __init__(self, pool: Any | None = None) -> None:
        from app.graph.checkpointer import get_postgres_pool

        self._pool = pool or get_postgres_pool()

    def find_or_create_user(self, provider: str, provider_user_id: str) -> dict[str, Any]:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO safedrive.drive_users (
                        provider, provider_user_id, last_login_at
                    ) VALUES (
                        %(provider)s, %(provider_user_id)s, now()
                    )
                    ON CONFLICT (provider, provider_user_id)
                    DO UPDATE SET last_login_at = now()
                    RETURNING *;
                    """,
                    {"provider": provider, "provider_user_id": provider_user_id},
                )
                row = cur.fetchone()
                return serialize_db_row(dict(row)) or {}

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        try:
            uuid.UUID(str(user_id))
        except ValueError:
            return None
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM safedrive.drive_users WHERE id = %s;", (user_id,))
                row = cur.fetchone()
                return serialize_db_row(dict(row)) if row else None

    def is_nickname_taken(self, nickname: str) -> bool:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM safedrive.drive_users WHERE nickname = %s LIMIT 1;",
                    (nickname,),
                )
                return cur.fetchone() is not None

    def set_user_nickname(self, user_id: str, nickname: str) -> dict[str, Any] | None:
        import psycopg.errors

        if self.is_nickname_taken(nickname):
            raise DuplicateNicknameError("이미 사용 중인 닉네임입니다.")
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE safedrive.drive_users
                        SET nickname = %s
                        WHERE id = %s
                        RETURNING *;
                        """,
                        (nickname, user_id),
                    )
                    row = cur.fetchone()
                    return serialize_db_row(dict(row)) if row else None
        except psycopg.errors.UniqueViolation as exc:
            raise DuplicateNicknameError("이미 사용 중인 닉네임입니다.") from exc

    def list_user_analysis_ids(self, user_id: str) -> list[str]:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM safedrive.analyses WHERE user_id = %s;", (user_id,))
                rows = cur.fetchall()
                return [str(r["id"]) for r in rows]

    def delete_user(self, user_id: str) -> bool:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM safedrive.drive_users WHERE id = %s RETURNING id;",
                    (user_id,),
                )
                return cur.fetchone() is not None

    def create_analysis(self, data: dict[str, Any]) -> dict[str, Any]:
        invalid_keys = set(data.keys()) - ANALYSES_COLUMNS
        if invalid_keys:
            raise KeyError(f"Invalid columns for safedrive.analyses: {sorted(invalid_keys)}")
        from psycopg.types.json import Jsonb

        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO safedrive.analyses (
                        id, user_id, violation_type, status, video_meta
                    ) VALUES (
                        %(id)s, %(user_id)s, %(violation_type)s, %(status)s, %(video_meta)s
                    ) RETURNING *;
                    """,
                    {
                        "id": data["id"],
                        "user_id": data["user_id"],
                        "violation_type": data["violation_type"],
                        "status": data.get("status", "queued"),
                        "video_meta": Jsonb(data.get("video_meta")) if data.get("video_meta") else None,
                    },
                )
                row = cur.fetchone()
                return serialize_db_row(dict(row)) or {}

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        try:
            uuid.UUID(str(analysis_id))
        except ValueError:
            return None
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM safedrive.analyses WHERE id = %s;", (analysis_id,))
                row = cur.fetchone()
                return serialize_db_row(dict(row)) if row else None

    def update_analysis(self, analysis_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        if not updates:
            return self.get_analysis(analysis_id)

        invalid_keys = set(updates.keys()) - ANALYSES_COLUMNS
        if invalid_keys:
            raise KeyError(f"Invalid columns for safedrive.analyses: {sorted(invalid_keys)}")

        from psycopg.types.json import Jsonb

        set_clauses = []
        params: dict[str, Any] = {"id": analysis_id}
        for k, v in updates.items():
            if k in ("video_meta", "ai_candidate"):
                set_clauses.append(f"{k} = %({k})s")
                params[k] = Jsonb(v) if v is not None else None
            else:
                set_clauses.append(f"{k} = %({k})s")
                params[k] = v
        set_clauses.append("updated_at = NOW()")

        query = f"UPDATE safedrive.analyses SET {', '.join(set_clauses)} WHERE id = %(id)s RETURNING *;"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                row = cur.fetchone()
                return serialize_db_row(dict(row)) if row else None

    def delete_analysis(self, analysis_id: str) -> bool:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM safedrive.analyses WHERE id = %s RETURNING id;", (analysis_id,))
                row = cur.fetchone()
                return row is not None

    def count_user_daily_analyses(self, user_id: str, since: datetime | None = None) -> int:
        boundary = since if since is not None else get_daily_boundary_utc()
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM safedrive.analyses
                    WHERE user_id = %s AND created_at >= %s;
                    """,
                    (user_id, boundary),
                )
                row = cur.fetchone()
                return int(row["cnt"]) if row else 0

    def count_global_daily_analyses(self, since: datetime | None = None) -> int:
        boundary = since if since is not None else get_daily_boundary_utc()
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM safedrive.analyses
                    WHERE created_at >= %s;
                    """,
                    (boundary,),
                )
                row = cur.fetchone()
                return int(row["cnt"]) if row else 0

    def count_user_in_progress_analyses(self, user_id: str) -> int:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM safedrive.analyses
                    WHERE user_id = %s
                      AND status IN ('queued', 'running', 'awaiting_inputs', 'drafting', 'awaiting_review');
                    """,
                    (user_id,),
                )
                row = cur.fetchone()
                return int(row["cnt"]) if row else 0

    def get_user_in_progress_analysis(self, user_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT *
                    FROM safedrive.analyses
                    WHERE user_id = %s
                      AND status IN ('queued', 'running', 'awaiting_inputs', 'drafting', 'awaiting_review')
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    (user_id,),
                )
                row = cur.fetchone()
                return serialize_db_row(dict(row)) if row else None

    def list_expired_in_progress_analyses(self, cutoff: datetime) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT *
                    FROM safedrive.analyses
                    WHERE status IN ('queued', 'running', 'awaiting_inputs', 'drafting', 'awaiting_review')
                      AND updated_at <= %s;
                    """,
                    (cutoff,),
                )
                return [serialize_db_row(dict(r)) or {} for r in cur.fetchall()]

    def create_report(self, data: dict[str, Any]) -> dict[str, Any]:
        from psycopg.types.json import Jsonb

        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO safedrive.reports (
                        id, analysis_id, user_id, draft, final, edited, kb_version
                    ) VALUES (
                        %(id)s, %(analysis_id)s, %(user_id)s, %(draft)s, %(final)s, %(edited)s, %(kb_version)s
                    ) RETURNING *;
                    """,
                    {
                        "id": data["id"],
                        "analysis_id": data["analysis_id"],
                        "user_id": data["user_id"],
                        "draft": Jsonb(data["draft"]),
                        "final": Jsonb(data["final"]),
                        "edited": data.get("edited", False),
                        "kb_version": data.get("kb_version"),
                    },
                )
                row = cur.fetchone()
                return serialize_db_row(dict(row)) or {}

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT r.*, a.violation_type, a.occurred_at, a.address_road, a.address_jibun, a.place_name
                    FROM safedrive.reports r
                    JOIN safedrive.analyses a ON r.analysis_id = a.id
                    WHERE r.id = %s;
                    """,
                    (report_id,),
                )
                row = cur.fetchone()
                return serialize_db_row(dict(row)) if row else None

    def get_report_by_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT r.*, a.violation_type, a.occurred_at, a.address_road, a.address_jibun, a.place_name
                    FROM safedrive.reports r
                    JOIN safedrive.analyses a ON r.analysis_id = a.id
                    WHERE r.analysis_id = %s;
                    """,
                    (analysis_id,),
                )
                row = cur.fetchone()
                return serialize_db_row(dict(row)) if row else None

    def list_reports(self, user_id: str, limit: int = 10, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS total FROM safedrive.reports WHERE user_id = %s;", (user_id,))
                total = int(cur.fetchone()["total"])

                cur.execute(
                    """
                    SELECT r.*, a.violation_type, a.occurred_at, a.address_road, a.address_jibun, a.place_name
                    FROM safedrive.reports r
                    JOIN safedrive.analyses a ON r.analysis_id = a.id
                    WHERE r.user_id = %s
                    ORDER BY r.created_at DESC
                    LIMIT %s OFFSET %s;
                    """,
                    (user_id, limit, offset),
                )
                rows = [serialize_db_row(dict(r)) or {} for r in cur.fetchall()]
                return rows, total

    def delete_report_or_analysis(self, id_val: str, user_id: str) -> bool:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.id AS analysis_id FROM safedrive.analyses a
                    LEFT JOIN safedrive.reports r ON r.analysis_id = a.id
                    WHERE (a.id = %s OR r.id = %s) AND a.user_id = %s
                    LIMIT 1;
                    """,
                    (id_val, id_val, user_id),
                )
                row = cur.fetchone()
                if not row:
                    return False
                target_analysis_id = row["analysis_id"]
                cur.execute("DELETE FROM safedrive.analyses WHERE id = %s RETURNING id;", (target_analysis_id,))
                return cur.fetchone() is not None


class InMemoryAnalysisRepository:

    """테스트 및 로컬 메모리 모드를 위한 인메모리 저장소 구현체."""

    def __init__(self, now_fn: Any | None = None) -> None:
        self.users: dict[str, dict[str, Any]] = {}
        self.analyses: dict[str, dict[str, Any]] = {}
        self.reports: dict[str, dict[str, Any]] = {}
        self.feedback: dict[str, dict[str, Any]] = {}
        self._now_fn = now_fn or get_current_utc_now
        if now_fn is not None:
            set_current_now_fn(now_fn)

    def set_now_fn(self, now_fn: Any) -> None:
        self._now_fn = now_fn or get_current_utc_now
        set_current_now_fn(now_fn)

    def _now_iso(self) -> str:
        now_val = self._now_fn()
        return now_val.isoformat() if hasattr(now_val, "isoformat") else str(now_val)

    def find_or_create_user(self, provider: str, provider_user_id: str) -> dict[str, Any]:
        ts = self._now_iso()
        for u in self.users.values():
            if u.get("provider") == provider and u.get("provider_user_id") == provider_user_id:
                u["last_login_at"] = ts
                return dict(u)
        uid = str(uuid.uuid4())
        new_user = {
            "id": uid,
            "provider": provider,
            "provider_user_id": provider_user_id,
            "nickname": None,
            "created_at": ts,
            "last_login_at": ts,
        }
        self.users[uid] = new_user
        return dict(new_user)

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        try:
            uuid.UUID(str(user_id))
        except ValueError:
            return None
        u = self.users.get(str(user_id))
        return dict(u) if u else None

    def is_nickname_taken(self, nickname: str) -> bool:
        return any(u.get("nickname") == nickname for u in self.users.values())

    def set_user_nickname(self, user_id: str, nickname: str) -> dict[str, Any] | None:
        if self.is_nickname_taken(nickname):
            raise DuplicateNicknameError("이미 사용 중인 닉네임입니다.")
        u = self.users.get(str(user_id))
        if not u:
            return None
        u["nickname"] = nickname
        return dict(u)

    def list_user_analysis_ids(self, user_id: str) -> list[str]:
        return [
            a_id
            for a_id, a in self.analyses.items()
            if a.get("user_id") == str(user_id)
        ]

    def delete_user(self, user_id: str) -> bool:
        uid = str(user_id)
        if uid not in self.users:
            return False
        del self.users[uid]
        # Cascade delete analyses, reports, feedback for this user
        user_analysis_ids = [
            a_id for a_id, a in list(self.analyses.items()) if a.get("user_id") == uid
        ]
        for a_id in user_analysis_ids:
            self.delete_analysis(a_id)
        orphan_report_ids = [
            r_id for r_id, r in list(self.reports.items()) if r.get("user_id") == uid
        ]
        for r_id in orphan_report_ids:
            del self.reports[r_id]
            fb_to_del = [
                f_id for f_id, f in list(self.feedback.items()) if f.get("report_id") == r_id
            ]
            for f_id in fb_to_del:
                del self.feedback[f_id]
        return True

    def create_analysis(self, data: dict[str, Any]) -> dict[str, Any]:
        invalid_keys = set(data.keys()) - (ANALYSES_COLUMNS | {"draft"})
        if invalid_keys:
            raise KeyError(f"Invalid columns for safedrive.analyses: {sorted(invalid_keys)}")
        ts = self._now_iso()
        item = dict(data)
        item.setdefault("status", "queued")
        item.setdefault("created_at", ts)
        item.setdefault("updated_at", item.get("created_at", ts))
        item.setdefault("regenerate_count", 0)
        self.analyses[item["id"]] = item
        return dict(item)

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        item = self.analyses.get(analysis_id)
        return dict(item) if item else None

    def update_analysis(self, analysis_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        invalid_keys = set(updates.keys()) - ANALYSES_COLUMNS
        if invalid_keys:
            raise KeyError(f"Invalid columns for safedrive.analyses: {sorted(invalid_keys)}")
        item = self.analyses.get(analysis_id)
        if not item:
            return None
        item.update(updates)
        if "updated_at" not in updates:
            item["updated_at"] = self._now_iso()
        return dict(item)

    def delete_analysis(self, analysis_id: str) -> bool:
        if analysis_id in self.analyses:
            del self.analyses[analysis_id]
            rep_ids_to_del = [r_id for r_id, r in self.reports.items() if r.get("analysis_id") == analysis_id]
            for r_id in rep_ids_to_del:
                del self.reports[r_id]
                fb_to_del = [f_id for f_id, f in self.feedback.items() if f.get("report_id") == r_id]
                for f_id in fb_to_del:
                    del self.feedback[f_id]
            return True
        return False

    def count_user_daily_analyses(self, user_id: str, since: datetime | None = None) -> int:
        boundary = since if since is not None else get_daily_boundary_utc()
        uid = str(user_id)
        return sum(
            1
            for a in self.analyses.values()
            if str(a.get("user_id")) == uid and parse_datetime_utc(a.get("created_at")) >= boundary
        )

    def count_global_daily_analyses(self, since: datetime | None = None) -> int:
        boundary = since if since is not None else get_daily_boundary_utc()
        return sum(
            1
            for a in self.analyses.values()
            if parse_datetime_utc(a.get("created_at")) >= boundary
        )

    def count_user_in_progress_analyses(self, user_id: str) -> int:
        uid = str(user_id)
        return sum(
            1
            for a in self.analyses.values()
            if str(a.get("user_id")) == uid and a.get("status") in IN_PROGRESS_STATUSES
        )

    def get_user_in_progress_analysis(self, user_id: str) -> dict[str, Any] | None:
        uid = str(user_id)
        candidates = [
            dict(a)
            for a in self.analyses.values()
            if str(a.get("user_id")) == uid and a.get("status") in IN_PROGRESS_STATUSES
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda x: str(x.get("created_at")), reverse=True)
        return candidates[0]

    def list_expired_in_progress_analyses(self, cutoff: datetime) -> list[dict[str, Any]]:
        cutoff_utc = get_current_utc_now(cutoff)
        return [
            dict(a)
            for a in self.analyses.values()
            if a.get("status") in IN_PROGRESS_STATUSES
            and parse_datetime_utc(a.get("updated_at")) <= cutoff_utc
        ]

    def create_report(self, data: dict[str, Any]) -> dict[str, Any]:
        ts = self._now_iso()
        item = dict(data)
        item.setdefault("created_at", ts)
        item.setdefault("edited", False)
        self.reports[item["id"]] = item
        return dict(item)

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        item = self.reports.get(report_id)
        if not item:
            return None
        res = dict(item)
        analysis = self.analyses.get(item["analysis_id"], {})
        occ = analysis.get("occurred_at")
        if hasattr(occ, "isoformat"):
            occ = occ.isoformat()
        res.update({
            "violation_type": analysis.get("violation_type"),
            "occurred_at": occ,
            "address_road": analysis.get("address_road"),
            "address_jibun": analysis.get("address_jibun"),
            "place_name": analysis.get("place_name"),
        })
        return res

    def get_report_by_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        for item in self.reports.values():
            if item.get("analysis_id") == analysis_id:
                return self.get_report(item["id"])
        return None

    def list_reports(self, user_id: str, limit: int = 10, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        user_reps = [r for r in self.reports.values() if r.get("user_id") == user_id]
        user_reps.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
        total = len(user_reps)
        sliced = user_reps[offset : offset + limit]
        enriched = [self.get_report(r["id"]) or {} for r in sliced]
        return enriched, total

    def delete_report_or_analysis(self, id_val: str, user_id: str) -> bool:
        target_analysis_id = None
        if id_val in self.analyses and self.analyses[id_val].get("user_id") == user_id:
            target_analysis_id = id_val
        elif id_val in self.reports and self.reports[id_val].get("user_id") == user_id:
            target_analysis_id = self.reports[id_val].get("analysis_id")

        if target_analysis_id:
            return self.delete_analysis(target_analysis_id)
        return False



_REPO_INSTANCE: AnalysisRepository | None = None


def get_repository_instance() -> AnalysisRepository:
    """현재 설정에 적합한 AnalysisRepository 인스턴스를 반환합니다."""
    global _REPO_INSTANCE
    if _REPO_INSTANCE is None:
        default_local_db = "postgresql://postgres:postgres@localhost:5432/postgres"
        if settings.CHECKPOINTER == "postgres" or (
            settings.APP_ENV != "test"
            and bool(settings.DATABASE_URL)
            and settings.DATABASE_URL != default_local_db
        ):
            _REPO_INSTANCE = PostgresAnalysisRepository()
        else:
            _REPO_INSTANCE = InMemoryAnalysisRepository()
    return _REPO_INSTANCE


def set_repository_instance(repo: AnalysisRepository | None) -> None:
    """테스트 또는 설정 변경 시 저장소 인스턴스를 교체합니다."""
    global _REPO_INSTANCE
    _REPO_INSTANCE = repo
    if repo is None:
        set_current_now_fn(None)

