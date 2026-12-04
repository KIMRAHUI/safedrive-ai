import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import settings
from app.db.repository import (
    TERMINAL_STATUSES,
    get_current_utc_now,
    get_repository_instance,
)
from app.graph.checkpointer import delete_thread_checkpoints
from app.graph.nodes import get_session_base_dir, get_session_dir, safe_delete
from app.services.event_manager import event_manager

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS: set[str] = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
CLEANUP_INTERVAL_SECONDS: float = 600.0  # 10분

_cleanup_lock = threading.Lock()
_last_cleanup_monotonic: float | None = None


def reset_cleanup_timer() -> None:
    """테스트에서 백그라운드 정리 타이머 상태를 초기화합니다."""
    global _last_cleanup_monotonic
    _last_cleanup_monotonic = None


def run_cleanup(
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """만료된 미완료 분석, 오래된 원본 영상, 고아·완료 세션 폴더를 정리합니다 (SPEC 13-1, T19-4 보완).

    1. 미완료 분석 중 updated_at이 24시간 지난 것 -> status='expired', 세션 폴더 safe_delete,
       체크포인트 삭제(postgres일 때), SSE 구독자가 있으면 expired 이벤트 전송.
    2. DB에 없는 analysis id의 세션 폴더(생성/수정 후 10분 경과) 또는
       completed·aborted·failed·expired 분석의 세션 폴더 -> safe_delete.
       (completed 분석은 updated_at + 30분 후 세션 폴더 전체 삭제).
    3. 진행 중인 분석 세션 폴더 내부 영상 파일:
       - evidence/ 아래의 영상은 확정 전 이탈 대비 상한으로 180분(3시간) 초과 시 safe_delete.
       - evidence/ 밖의 영상은 기존대로 30분 초과 시 safe_delete.
    """
    global _last_cleanup_monotonic

    curr_now = get_current_utc_now(now)
    repo = get_repository_instance()

    expired_analyses: list[str] = []
    expired_session_dirs: list[str] = []
    orphan_dirs: list[str] = []
    terminal_dirs: list[str] = []
    expired_video_files: list[str] = []

    # 1. 24시간 지난 미완료 분석 만료 처리
    expired_cutoff = curr_now - timedelta(hours=24)
    expired_rows = repo.list_expired_in_progress_analyses(expired_cutoff)
    for row in expired_rows:
        a_id = str(row["id"])
        expired_analyses.append(a_id)
        session_dir = get_session_dir(a_id)
        if session_dir.exists():
            expired_session_dirs.append(a_id)

        if not dry_run:
            repo.update_analysis(a_id, {"status": "expired"})
            if session_dir.exists():
                safe_delete(session_dir, session_dir=session_dir, is_dir=True)
            if settings.CHECKPOINTER == "postgres":
                try:
                    delete_thread_checkpoints(a_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "만료 분석 체크포인트 삭제 실패 (analysis_id=%s, error=%s)",
                        a_id,
                        type(exc).__name__,
                    )
            if event_manager.has_subscribers(a_id):
                event_manager.publish(
                    a_id,
                    "expired",
                    {"analysis_id": a_id, "status": "expired"},
                )

    # 2. 세션 폴더 점검 (DB에 없는 폴더, 완료/중단/실패/만료 분석 폴더, 30분 지난 원본 영상 파일)
    session_base = get_session_base_dir()
    if session_base.exists():
        for entry in sorted(session_base.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            folder_id = entry.name
            if folder_id in expired_analyses:
                continue

            analysis = repo.get_analysis(folder_id)
            folder_mtime = datetime.fromtimestamp(entry.stat().st_mtime, tz=timezone.utc)
            folder_age = curr_now - folder_mtime

            if analysis is None:
                # 만든 지 10분 안 된 폴더는 업로드 직후 DB 저장 전 경쟁 방지를 위해 건너뜀
                if folder_age < timedelta(minutes=10):
                    continue
                orphan_dirs.append(folder_id)
                if not dry_run:
                    safe_delete(entry, session_dir=entry, is_dir=True)
                continue

            status_val = analysis.get("status")
            if status_val == "completed":
                # 확정 후 증거 사진은 30분 동안 보존 (30분 초과 시 삭제)
                upd_at = analysis.get("updated_at")
                ref_time = None
                if upd_at:
                    try:
                        from app.db.repository import parse_datetime_utc
                        ref_time = parse_datetime_utc(upd_at)
                    except Exception:
                        ref_time = None
                effective_time = ref_time if ref_time is not None else folder_mtime
                effective_age = curr_now - effective_time
                if effective_age < timedelta(minutes=30):
                    continue
                terminal_dirs.append(folder_id)
                if not dry_run:
                    safe_delete(entry, session_dir=entry, is_dir=True)
                continue

            if status_val in ("aborted", "failed", "expired"):
                terminal_dirs.append(folder_id)
                if not dry_run:
                    safe_delete(entry, session_dir=entry, is_dir=True)
                continue


            # 3. 진행 중인 분석의 세션 폴더 내부 원본 영상 파일 정리:
            #    - evidence/ 아래의 영상은 확정 전 이탈 대비 상한으로 180분(3시간) 기준 삭제.
            #    - evidence/ 밖의 영상(업로드 직후 임시 영상 등)은 기존대로 30분 초과 시 삭제.
            #    - 확정(completed) 후는 2번에서 updated_at + 30분에 폴더 전체를 삭제.
            for file_path in sorted(entry.rglob("*")):
                if not file_path.is_file():
                    continue
                if file_path.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                file_mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
                rel_parts = file_path.relative_to(entry).parts
                is_in_evidence = len(rel_parts) > 1 and rel_parts[0] == "evidence"
                cutoff_minutes = 180 if is_in_evidence else 30
                if (curr_now - file_mtime) > timedelta(minutes=cutoff_minutes):
                    rel_path = f"{folder_id}/{file_path.relative_to(entry).as_posix()}"
                    expired_video_files.append(rel_path)
                    if not dry_run:
                        safe_delete(file_path, session_dir=entry, is_dir=False)

    if not dry_run:
        _last_cleanup_monotonic = time.monotonic()

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "expired_analyses_count": len(expired_analyses),
        "expired_video_files_count": len(expired_video_files),
        "deleted_orphan_dirs_count": len(orphan_dirs),
        "deleted_terminal_dirs_count": len(terminal_dirs),
        "deleted_session_dirs_count": (
            len(expired_session_dirs) + len(orphan_dirs) + len(terminal_dirs)
        ),
        "targets": {
            "expired_analyses": expired_analyses,
            "expired_session_dirs": expired_session_dirs,
            "orphan_dirs": orphan_dirs,
            "terminal_dirs": terminal_dirs,
            "expired_video_files": expired_video_files,
        },
    }

    logger.info(
        "cleanup finished (dry_run=%s): expired_analyses=%d, orphan_dirs=%d, terminal_dirs=%d, expired_videos=%d",
        dry_run,
        len(expired_analyses),
        len(orphan_dirs),
        len(terminal_dirs),
        len(expired_video_files),
    )
    return summary


def trigger_background_cleanup_if_needed() -> bool:
    """마지막 정리 실행 후 10분이 지났으면 동시 실행 방지 잠금 하에 백그라운드로 1회 실행합니다."""
    global _last_cleanup_monotonic

    now_mono = time.monotonic()
    if (
        _last_cleanup_monotonic is not None
        and (now_mono - _last_cleanup_monotonic) < CLEANUP_INTERVAL_SECONDS
    ):
        return False

    if not _cleanup_lock.acquire(blocking=False):
        return False

    _last_cleanup_monotonic = now_mono

    def _worker() -> None:
        try:
            run_cleanup(dry_run=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Background cleanup failed: %s", type(exc).__name__)
        finally:
            _cleanup_lock.release()

    threading.Thread(target=_worker, daemon=True).start()
    return True
