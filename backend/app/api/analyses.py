import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Literal
import urllib.parse
import uuid
import zipfile
from zoneinfo import ZoneInfo

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.db.repository import TERMINAL_STATUSES, AnalysisRepository
from app.deps import get_current_user_id, get_repository
from app.domain.violation_types import is_ai_supported, is_valid_violation_type
from app.graph.build import build_graph
from app.graph.nodes import get_session_dir, safe_delete
from app.rate_limit import get_user_or_ip_key, limiter
from app.services.cleanup import trigger_background_cleanup_if_needed
from app.services.event_manager import TERMINAL_EVENTS, event_manager
from app.services.evidence import format_candidate_frames, get_video_meta
from app.services.workflow import (
    abort_workflow,
    finalize_review,
    start_phase1_async,
    start_phase2_async,
    start_regenerate_async,
)

logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")


def parse_and_validate_occurred_at(raw: str | None) -> datetime | None:
    """발생 일시 문자열을 파싱하고 미래 일시 여부를 검증합니다."""
    if not raw or not str(raw).strip():
        return None
    val = str(raw).strip()
    try:
        dt = datetime.fromisoformat(val)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INVALID_OCCURRED_AT",
                "message": "발생 일시 형식이 올바르지 않습니다. 날짜와 시각을 다시 선택해 주세요.",
            },
        )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KST)
    else:
        dt = dt.astimezone(KST)

    now_kst = datetime.now(KST)
    if dt > now_kst + timedelta(minutes=5):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "FUTURE_OCCURRED_AT",
                "message": "발생 일시는 현재보다 이후일 수 없습니다.",
            },
        )
    if dt < now_kst - timedelta(days=365):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "PAST_OCCURRED_AT",
                "message": "올바른 일시를 입력해 주세요.",
            },
        )
    return dt


router = APIRouter()


class LocationModel(BaseModel):
    road_address: str | None = None
    jibun_address: str | None = None
    place_name: str | None = None
    lat: float | None = None
    lng: float | None = None


class IntakeModel(BaseModel):
    occurred_at: str | None = None
    location: LocationModel | None = None
    plate_number: str | None = None
    extra_note: str | None = None
    description: str | None = None


PLATE_REGEX = re.compile(r"^(\d{2,3}[가-힣]\d{4}|[가-힣]{2}\d{2}[가-힣]\d{4})$")


def validate_intake_inputs(intake: IntakeModel | None) -> None:
    """문진 입력값의 길이 및 형식을 검증합니다 (SPEC 13, 14-6-1)."""
    if not intake:
        return

    # 1. 발생 장소(road_address) 길이 검증: 최대 100자
    if intake.location and intake.location.road_address:
        if len(intake.location.road_address) > 100:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "LOCATION_TOO_LONG",
                    "message": "발생 장소는 100자 이하로 입력해 주세요.",
                },
            )

    # 2. 차량번호(plate_number) 형식 검증: 공백 제거 후 정규식 검사
    if intake.plate_number is not None:
        raw_plate = str(intake.plate_number).strip()
        if raw_plate:
            cleaned_plate = re.sub(r"\s+", "", raw_plate)
            if not PLATE_REGEX.match(cleaned_plate):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "code": "INVALID_PLATE_NUMBER",
                        "message": "차량번호 형식이 올바르지 않습니다 (예: 12가 3456 또는 서울12가 3456).",
                    },
                )

    # 3. 추가 설명(extra_note) 길이 검증: 최대 500자
    if intake.extra_note:
        if len(intake.extra_note) > 500:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "NOTE_TOO_LONG",
                    "message": "추가 설명은 500자 이하로 입력해 주세요.",
                },
            )


class InputsRequest(BaseModel):
    action: Literal["continue", "abort"]
    intake: IntakeModel | None = None
    times: list[float] | None = None
    evidence_mode: str | None = "photos4"
    report_mode: str | None = None


class ReviewDraftModel(BaseModel):
    title: str | None = None
    body: str | None = None


class ReviewRequest(BaseModel):
    action: Literal["approve", "edit", "regenerate", "abort"]
    draft: ReviewDraftModel | None = None


def resolve_report_mode(
    state: dict[str, Any] | None = None,
    report_dict: dict[str, Any] | None = None,
) -> str:
    """단일 직렬화 함수: state, repo report에서 report_mode를 일관되게 추출 (기본 'single', T19-5)."""
    if state and state.get("report_mode"):
        return state["report_mode"]
    if report_dict:
        final_dict = report_dict.get("final") or {}
        draft_dict = report_dict.get("draft") or {}
        rm = final_dict.get("report_mode") or draft_dict.get("report_mode")
        if rm:
            return rm
    return "single"


def _build_snapshot_data(analysis: dict[str, Any], repo: AnalysisRepository | None = None) -> dict[str, Any]:
    """DB 및 체크포인트 기준으로 SSE 첫 이벤트(snapshot) 데이터를 생성합니다 (SPEC 13-1, T19-5)."""
    status_val = analysis["status"]
    state: dict[str, Any] = {}
    if status_val not in TERMINAL_STATUSES:
        try:
            config = {"configurable": {"thread_id": analysis["id"]}}
            graph = build_graph()
            state_snap = graph.get_state(config)
            state = state_snap.values if state_snap else {}
        except Exception:
            state = {}

    ai_candidate = analysis.get("ai_candidate") or state.get("ai_candidate")
    recommended_times = state.get("recommended_times")
    if not recommended_times and isinstance(ai_candidate, dict):
        recommended_times = ai_candidate.get("recommended_times")
    if not recommended_times:
        recommended_times = []

    draft = None
    if status_val == "awaiting_review":
        cand_draft = state.get("draft") or analysis.get("draft")
        if cand_draft and isinstance(cand_draft, dict):
            draft = cand_draft

    if status_val in ("queued", "running"):
        ai_status = "running"
    elif not is_ai_supported(analysis.get("violation_type")):
        ai_status = "unavailable"
    else:
        ai_status = state.get("ai_status") or ("ok" if ai_candidate else "unavailable")

    rep = None
    if status_val == "completed" and repo:
        try:
            rep = repo.get_report_by_analysis(analysis["id"])
        except Exception:
            pass

    resolved_mode = resolve_report_mode(state, rep)

    return {
        "status": status_val,
        "ai_status": ai_status,
        "ai_candidate": ai_candidate,
        "recommended_times": list(recommended_times),
        "draft": draft,
        "regenerate_left": max(0, 1 - analysis.get("regenerate_count", 0)),
        "report_mode": resolved_mode,
    }


@router.post("", status_code=status.HTTP_202_ACCEPTED)
@limiter.limit("3/minute", key_func=get_user_or_ip_key)
async def create_analysis(
    request: Request,
    video: UploadFile = File(...),
    violation_type: str = Form(...),
    report_mode: str = Form("single"),
    analysis_cache: str | None = Form(None),
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """영상 업로드 및 분석 워크플로우 시작 (SPEC 13, 13-1, 14-6-1, T19-5)."""
    trigger_background_cleanup_if_needed()

    if not is_valid_violation_type(violation_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_VIOLATION_TYPE", "message": "유효하지 않은 위반 유형입니다."},
        )

    if report_mode not in ("single", "multi"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_REPORT_MODE", "message": "유효하지 않은 신고 모드입니다."},
        )

    # 1. 하루 한도 및 동시 진행 검사 (영상 저장·모델 호출 전, SPEC 13-1)
    user_daily_count = repo.count_user_daily_analyses(user_id)
    if user_daily_count >= settings.DAILY_ANALYSIS_LIMIT:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": "DAILY_LIMIT_EXCEEDED",
                "message": f"일일 분석 한도({settings.DAILY_ANALYSIS_LIMIT}회)를 초과했습니다. 한도는 매일 오전 9시에 초기화됩니다.",
            },
        )

    global_daily_count = repo.count_global_daily_analyses()
    if global_daily_count >= settings.GLOBAL_DAILY_ANALYSIS_LIMIT:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": "SERVICE_DAILY_LIMIT",
                "message": "서비스 전체 일일 분석 한도를 초과했습니다. 한도는 매일 오전 9시에 초기화됩니다.",
            },
        )

    in_progress_count = repo.count_user_in_progress_analyses(user_id)
    if in_progress_count > 0:
        in_progress = repo.get_user_in_progress_analysis(user_id)
        in_progress_id = in_progress.get("id") if in_progress else None
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "ANALYSIS_IN_PROGRESS",
                "message": "이미 진행 중인 분석이 있습니다. 이전 분석을 완료하거나 중단한 뒤 다시 시도해 주세요.",
                "analysis_id": in_progress_id,
            },
        )

    analysis_id = str(uuid.uuid4())
    session_dir = get_session_dir(analysis_id)
    session_dir.mkdir(parents=True, exist_ok=True)

    filename = video.filename or "video.mp4"
    dest_path = session_dir / filename

    content = await video.read()
    max_bytes = settings.MAX_VIDEO_MB * 1024 * 1024
    if len(content) > max_bytes:
        safe_delete(session_dir, session_dir=session_dir, is_dir=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "VIDEO_TOO_LARGE", "message": f"영상 파일 크기는 {settings.MAX_VIDEO_MB}MB 이하여야 합니다."},
        )

    dest_path.write_bytes(content)

    try:
        duration_sec, fps, width, height, n_frames = get_video_meta(dest_path)
    except Exception as exc:
        logger.warning("Failed to read video metadata: %s", exc)
        safe_delete(session_dir, session_dir=session_dir, is_dir=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INVALID_VIDEO_FILE",
                "message": "영상 파일을 읽을 수 없습니다. 손상되었거나 지원하지 않는 파일일 수 있습니다.",
            },
        )

    min_sec = float(settings.MIN_VIDEO_SECONDS)
    max_sec = float(settings.MAX_VIDEO_SECONDS)
    if duration_sec < min_sec or duration_sec > max_sec:
        safe_delete(session_dir, session_dir=session_dir, is_dir=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "VIDEO_INVALID_DURATION",
                "message": f"영상 길이는 {min_sec:.0f}초 이상 {max_sec:.0f}초 이하여야 합니다 (현재 {duration_sec:.1f}초).",
            },
        )

    video_meta = {
        "duration_sec": duration_sec,
        "fps": fps,
        "width": width,
        "height": height,
        "n_frames": n_frames,
    }

    repo.create_analysis({
        "id": analysis_id,
        "user_id": user_id,
        "violation_type": violation_type,
        "status": "queued",
        "video_meta": video_meta,
    })

    # 백그라운드 그래프 시작 (스레드 풀)
    start_phase1_async(
        analysis_id=analysis_id,
        user_id=user_id,
        video_path=str(dest_path),
        violation_type=violation_type,
        analysis_cache=analysis_cache,
        report_mode=report_mode,
    )

    return {"analysis_id": analysis_id}


@router.get("/in-progress")
async def get_in_progress_analysis(
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """현재 사용자의 진행 중인 분석을 조회합니다."""
    in_progress = repo.get_user_in_progress_analysis(user_id)
    if not in_progress:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NO_IN_PROGRESS_ANALYSIS", "message": "진행 중인 분석이 없습니다."},
        )
    return {"analysis_id": in_progress["id"], "status": in_progress["status"]}


@router.post("/abort-in-progress")
async def abort_in_progress_analysis(
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """현재 사용자의 진행 중인 분석을 중단(aborted) 처리합니다."""
    in_progress = repo.get_user_in_progress_analysis(user_id)
    if not in_progress:
        return {"status": "aborted", "message": "진행 중인 분석이 없습니다."}

    analysis_id = in_progress["id"]
    try:
        return abort_workflow(analysis_id, user_id)
    except Exception as exc:
        logger.warning("abort_workflow failed, falling back to direct status update: %s", exc)
        repo.update_analysis(analysis_id, {"status": "aborted"})
        return {"status": "aborted"}


@router.get("/{analysis_id}/events")
async def get_analysis_events(
    analysis_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
):
    """Server-Sent Events (SSE) 실시간 진행 이벤트 스트리밍 (SPEC 13, 13-1)."""
    analysis = repo.get_analysis(analysis_id)
    if not analysis or analysis.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "ANALYSIS_NOT_FOUND", "message": "분석을 찾을 수 없습니다."},
        )

    async def sse_generator():
        entry = event_manager.register_queue(analysis_id)
        _, q = entry
        try:
            current_analysis = repo.get_analysis(analysis_id) or analysis
            snapshot_data = _build_snapshot_data(current_analysis, repo=repo)
            yield f"event: snapshot\ndata: {json.dumps(snapshot_data, ensure_ascii=False)}\n\n"

            if snapshot_data["status"] in TERMINAL_STATUSES:
                return

            while True:
                if await request.is_disconnected():
                    break
                item = await q.get()
                if await request.is_disconnected():
                    break
                ev_name = item["event"]
                ev_data = item["data"]
                yield f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                if ev_name in TERMINAL_EVENTS:
                    break
        finally:
            event_manager.unregister_queue(analysis_id, entry)

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{analysis_id}")
async def get_analysis_detail(
    analysis_id: str,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """분석 현재 상태 및 결과 조회 (SPEC 13)."""
    analysis = repo.get_analysis(analysis_id)
    if not analysis or analysis.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "ANALYSIS_NOT_FOUND", "message": "분석을 찾을 수 없습니다."},
        )

    # 그래프 상태 또는 DB 레포트 확인
    config = {"configurable": {"thread_id": analysis_id}}
    graph = build_graph()
    state_snap = graph.get_state(config)
    state = state_snap.values if state_snap else {}

    cand_frames = format_candidate_frames(state.get("candidate_frames", []))

    rep = repo.get_report_by_analysis(analysis_id)
    resolved_report_mode = resolve_report_mode(state, rep)

    draft = None
    if analysis.get("status") in ("awaiting_review", "completed"):
        cand_draft = state.get("draft")
        if cand_draft and isinstance(cand_draft, dict) and "title" in cand_draft and "body" in cand_draft and "legal_basis" in cand_draft:
            draft = cand_draft
        elif analysis.get("status") == "completed":
            if rep:
                draft = rep.get("final") or rep.get("draft")
    if draft and isinstance(draft, dict) and "report_mode" not in draft:
        draft["report_mode"] = resolved_report_mode

    # 증거 시각(evidence_times) 및 개수(evidence_count) 추출
    evidence_times: list[float] = []
    if state.get("evidence"):
        for ev in state["evidence"]:
            t_val = ev.get("time_sec") if isinstance(ev, dict) else getattr(ev, "time_sec", None)
            if t_val is None and isinstance(ev, dict):
                t_val = ev.get("t_sec")
            if t_val is not None:
                try:
                    evidence_times.append(round(float(t_val), 2))
                except (ValueError, TypeError):
                    pass

    if not evidence_times and analysis.get("status") == "completed":
        rep = repo.get_report_by_analysis(analysis_id)
        if rep:
            final_data = rep.get("final") or rep.get("draft") or {}
            ev_refs = final_data.get("evidence_refs", [])
            for ref in ev_refs:
                if isinstance(ref, dict):
                    t_val = ref.get("time_sec") or ref.get("t_sec")
                    if t_val is not None:
                        try:
                            evidence_times.append(round(float(t_val), 2))
                            continue
                        except (ValueError, TypeError):
                            pass
                import re
                m = re.search(r"\(([\d:.]+)\)", str(ref))
                if m:
                    from app.services.draft import parse_time_to_seconds
                    try:
                        evidence_times.append(round(parse_time_to_seconds(m.group(1)), 2))
                    except Exception:
                        pass

    evidence_count = len(evidence_times)
    if evidence_count == 0:
        ev_dir = get_session_dir(analysis_id) / "evidence"
        if ev_dir.exists():
            evidence_count = len(list(ev_dir.glob("*.jpg")))

    if analysis.get("status") in ("queued", "running"):
        ai_status = "running"
    elif not is_ai_supported(analysis.get("violation_type")):
        ai_status = "unavailable"
    else:
        ai_status = state.get("ai_status") or ("ok" if (analysis.get("ai_candidate") or state.get("ai_candidate")) else "unavailable")

    # evidence_mode (T19-4)
    evidence_mode = state.get("evidence_mode")
    if not evidence_mode:
        rep = repo.get_report_by_analysis(analysis_id)
        if rep:
            final_dict = rep.get("final") or {}
            draft_dict = rep.get("draft") or {}
            evidence_mode = final_dict.get("evidence_mode") or draft_dict.get("evidence_mode")
    if not evidence_mode:
        ev_dir = get_session_dir(analysis_id) / "evidence"
        if ev_dir.exists() and any(f.name.startswith("영상.") for f in ev_dir.iterdir()):
            evidence_mode = "video_photos3"
        else:
            evidence_mode = "photos4"

    # evidence_expires_at (T19-4: 확정 시각 + 30분)
    evidence_expires_at = None
    if analysis.get("status") == "completed":
        upd = analysis.get("updated_at")
        if upd:
            try:
                from app.db.repository import parse_datetime_utc
                dt_utc = parse_datetime_utc(upd)
                evidence_expires_at = (dt_utc + timedelta(minutes=30)).isoformat()
            except Exception:
                pass

    # evidence_video_available (T19-4 보완: 영상 모드에서 영상 파일이 실제로 존재하는지)
    evidence_video_available = False
    if evidence_mode == "video_photos3":
        ev_dir = get_session_dir(analysis_id) / "evidence"
        if ev_dir.exists():
            for f in ev_dir.iterdir():
                if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
                    evidence_video_available = True
                    break

    return {
        "id": analysis["id"],
        "violation_type": analysis["violation_type"],
        "report_mode": resolved_report_mode,
        "ai_supported": is_ai_supported(analysis.get("violation_type")),
        "status": analysis["status"],
        "ai_status": ai_status,
        "ai_candidate": analysis.get("ai_candidate") or state.get("ai_candidate"),
        "recommended_times": state.get("recommended_times") or [],
        "candidate_frames": cand_frames,
        "evidence_times": evidence_times,
        "evidence_count": evidence_count,
        "evidence_mode": evidence_mode,
        "evidence_expires_at": evidence_expires_at,
        "evidence_video_available": evidence_video_available,
        "draft": draft,
        "regenerate_left": max(0, 1 - analysis.get("regenerate_count", 0)),
        "occurred_at": analysis.get("occurred_at"),
        "address_road": analysis.get("address_road"),
        "address_jibun": analysis.get("address_jibun"),
        "place_name": analysis.get("place_name"),
        "location_lat": analysis.get("location_lat"),
        "location_lng": analysis.get("location_lng"),
        "error_code": analysis.get("error_code"),
        "created_at": analysis.get("created_at"),
        "updated_at": analysis.get("updated_at"),
    }



@router.get("/{analysis_id}/frames/{frame_no}")
async def get_candidate_frame(
    analysis_id: str,
    frame_no: int,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
):
    """후보 프레임 이미지 다운로드 (SPEC 13)."""
    analysis = repo.get_analysis(analysis_id)
    if not analysis or analysis.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "ANALYSIS_NOT_FOUND", "message": "분석을 찾을 수 없습니다."},
        )

    cand_dir = get_session_dir(analysis_id) / "candidates"
    target_file = cand_dir / f"cand_{frame_no:03d}.jpg"
    if not target_file.exists():
        # fallback search
        target_file = cand_dir / f"cand_{frame_no}.jpg"

    if not target_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "FRAME_NOT_FOUND", "message": "후보 프레임 이미지를 찾을 수 없습니다."},
        )

    return FileResponse(target_file, media_type="image/jpeg")


@router.post("/{analysis_id}/inputs", status_code=status.HTTP_202_ACCEPTED)
async def submit_inputs(
    analysis_id: str,
    req: InputsRequest,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """멈춤 1 재개: 문진 답 및 증거 장면 시각 전달 (SPEC 13, 14-6-1)."""
    analysis = repo.get_analysis(analysis_id)
    if not analysis or analysis.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "ANALYSIS_NOT_FOUND", "message": "분석을 찾을 수 없습니다."},
        )

    if analysis.get("status") in ("queued", "running"):
        for _ in range(15):
            await asyncio.sleep(1.0)
            analysis = repo.get_analysis(analysis_id)
            if not analysis or analysis.get("status") != "running":
                break

    if analysis.get("status") != "awaiting_inputs":
        if analysis.get("status") in ("queued", "running"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": "ANALYSIS_RUNNING", "message": "AI 영상 분석이 아직 진행 중입니다. 잠시 후 다시 시도해 주세요."},
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "INVALID_STATUS", "message": "문진 입력을 기다리는 상태가 아닙니다."},
        )

    if req.action == "abort":
        return abort_workflow(analysis_id, user_id)

    # intake 입력값 길이 및 형식 검증 (road_address 100자, plate_number 형식, extra_note 500자)
    validate_intake_inputs(req.intake)

    config = {"configurable": {"thread_id": analysis_id}}
    graph = build_graph()
    state_snap = graph.get_state(config)
    state = state_snap.values if state_snap else {}

    resolved_report_mode = req.report_mode or state.get("report_mode", "single") or "single"

    # 복합 위반(multi) 모드일 때 설명 필수 검증 (빈 문자열 거부, T19-5)
    if resolved_report_mode == "multi":
        desc = (req.intake.description if req.intake else None) or (req.intake.extra_note if req.intake else None)
        if not desc or not desc.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "DESCRIPTION_REQUIRED",
                    "message": "복합 위반 신고는 설명이 필수입니다.",
                },
            )
    elif analysis.get("violation_type") == "other":
        extra = req.intake.extra_note if req.intake else None
        if not extra or not extra.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "EXTRA_NOTE_REQUIRED",
                    "message": "그 밖의 위반(other) 유형은 추가 설명(extra_note)이 필수입니다.",
                },
            )

    # evidence_mode 검증 (T19-4)
    ev_mode = req.evidence_mode or "photos4"
    if ev_mode not in ("photos4", "video_photos3"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_EVIDENCE_MODE", "message": "받을 자료 유형이 올바르지 않습니다."},
        )

    # continue action: validate times per evidence_mode
    max_allowed_frames = 3 if ev_mode == "video_photos3" else settings.MAX_EVIDENCE_IMAGES
    if not req.times or len(req.times) < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_TIMES", "message": "증거 장면 시각은 1개 이상이어야 합니다."},
        )
    if len(req.times) > max_allowed_frames:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "TOO_MANY_FRAMES",
                "message": (
                    "영상 모드에서는 장면을 최대 3장까지 선택할 수 있습니다."
                    if ev_mode == "video_photos3"
                    else f"사진 모드에서는 장면을 최대 {settings.MAX_EVIDENCE_IMAGES}장까지 선택할 수 있습니다."
                ),
            },
        )

    # 150MB 총 첨부 크기 검증 (영상 모드)
    if ev_mode == "video_photos3":
        session_dir = get_session_dir(analysis_id)
        video_size = 0
        if session_dir.exists():
            for f in session_dir.iterdir():
                if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
                    video_size = os.path.getsize(f)
                    break
        # 영상 크기 + (선택 장면 수 * 2MB)가 150MB 초과 시
        if video_size > 140 * 1024 * 1024 or (video_size + len(req.times) * 2 * 1024 * 1024) > 150 * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "ATTACHMENT_TOO_LARGE",
                    "message": "첨부 자료(영상+사진)의 총 크기가 150MB를 초과하여 영상 모드를 사용할 수 없습니다.",
                },
            )

    config = {"configurable": {"thread_id": analysis_id}}
    graph = build_graph()
    state_snap = graph.get_state(config)
    state = state_snap.values if state_snap else {}

    allowed_times = [round(f.get("t_sec", 0.0), 2) for f in state.get("candidate_frames", [])]
    for rt in state.get("recommended_times", []):
        allowed_times.append(round(float(rt), 2))

    for t in req.times:
        if not any(abs(t - c) < 0.05 for c in allowed_times):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "INVALID_TIMES", "message": f"시각 {t}초는 후보 프레임 또는 추천 시각에 없는 시각입니다."},
            )

    # 발생 일시 검증 및 파싱 (DB update 호출 전 수행)
    parsed_occurred_at: datetime | None = None
    if req.intake and req.intake.occurred_at:
        parsed_occurred_at = parse_and_validate_occurred_at(req.intake.occurred_at)

    loc = req.intake.location if req.intake else None
    repo.update_analysis(
        analysis_id,
        {
            "status": "drafting",
            "occurred_at": parsed_occurred_at,
            "address_road": loc.road_address if loc else None,
            "address_jibun": loc.jibun_address if loc else None,
            "place_name": loc.place_name if loc else None,
            "location_lat": loc.lat if loc else None,
            "location_lng": loc.lng if loc else None,
        },
    )

    intake_dict = req.intake.model_dump() if req.intake else {}
    if parsed_occurred_at is not None:
        intake_dict["occurred_at"] = parsed_occurred_at.isoformat()
    if "violation_type" not in intake_dict or not intake_dict["violation_type"]:
        intake_dict["violation_type"] = analysis["violation_type"]
    intake_dict["report_mode"] = resolved_report_mode
    start_phase2_async(analysis_id, user_id, intake_dict, req.times, ev_mode, report_mode=resolved_report_mode)

    return {"status": "drafting"}


@router.get("/{analysis_id}/evidence/{n}")
async def get_evidence_image(
    analysis_id: str,
    n: int,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
):
    """증거 사진 내려받기 (SPEC 13)."""
    analysis = repo.get_analysis(analysis_id)
    if not analysis or analysis.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "ANALYSIS_NOT_FOUND", "message": "분석을 찾을 수 없습니다."},
        )

    ev_dir = get_session_dir(analysis_id) / "evidence"
    target_file = ev_dir / f"증거{n}.jpg"
    if not target_file.exists():
        target_file = ev_dir / f"evidence_{n}.jpg"

    if not target_file.exists() and ev_dir.exists():
        files = sorted(ev_dir.glob("*.jpg"))
        if 1 <= n <= len(files):
            target_file = files[n - 1]

    if not target_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "EVIDENCE_NOT_FOUND", "message": "증거 사진을 찾을 수 없습니다."},
        )

    return FileResponse(target_file, media_type="image/jpeg", filename=target_file.name)


@router.get("/{analysis_id}/evidence.zip")
async def get_evidence_zip(
    analysis_id: str,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
):
    """신고서 .txt와 증거 자료(사진/영상)를 ZIP으로 일괄 다운로드 (T19-4)."""
    analysis = repo.get_analysis(analysis_id)
    if not analysis or analysis.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "ANALYSIS_NOT_FOUND", "message": "분석을 찾을 수 없습니다."},
        )

    if analysis.get("status") != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "ANALYSIS_NOT_COMPLETED", "message": "확정된 분석만 다운로드할 수 있습니다."},
        )

    # 30분 보관 기간 만료 확인
    upd = analysis.get("updated_at")
    now_utc = datetime.now(timezone.utc)
    if upd:
        try:
            from app.db.repository import parse_datetime_utc
            dt_utc = parse_datetime_utc(upd)
            if (now_utc - dt_utc) > timedelta(minutes=30):
                raise HTTPException(
                    status_code=status.HTTP_410_GONE,
                    detail={"code": "EVIDENCE_EXPIRED", "message": "증거 자료 보관 기간(30분)이 만료되었습니다."},
                )
        except HTTPException:
            raise
        except Exception:
            pass

    session_dir = get_session_dir(analysis_id)
    ev_dir = session_dir / "evidence"
    if not ev_dir.exists():
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail={"code": "EVIDENCE_EXPIRED", "message": "증거 자료 보관 기간(30분)이 만료되었습니다."},
        )

    # 최종 확정본(final) 신고서 텍스트 생성 (UTF-8 BOM, CRLF)
    rep = repo.get_report_by_analysis(analysis_id)
    final_data = (rep.get("final") if rep else None) or (rep.get("draft") if rep else None) or {}
    title = final_data.get("title", "")
    body = final_data.get("body", "")
    txt_content = f"{title}\r\n\r\n{body}\r\n"
    bom_bytes = b"\xef\xbb\xbf" + txt_content.encode("utf-8")

    # evidence_mode 및 영상 파일 탐색
    ev_mode = final_data.get("evidence_mode")
    video_file = None
    for f in sorted(ev_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
            video_file = f
            break
    if not ev_mode:
        ev_mode = "video_photos3" if video_file is not None else "photos4"

    # SpooledTemporaryFile로 메모리 과점 없이 스트리밍 (10MB 초과 시 디스크 스풀링)
    spooled = tempfile.SpooledTemporaryFile(max_size=10 * 1024 * 1024)
    with zipfile.ZipFile(spooled, mode="w") as zf:
        # 1. 신고서.txt
        zinfo_txt = zipfile.ZipInfo("신고서.txt")
        zinfo_txt.flag_bits |= 0x800  # UTF-8 파일명 플래그
        zinfo_txt.compress_type = zipfile.ZIP_DEFLATED
        zinfo_txt.date_time = time.localtime(time.time())[:6]
        zf.writestr(zinfo_txt, bom_bytes)

        # 2. 선택한 증거 사진들 (증거1.jpg ...)
        for img_path in sorted(ev_dir.glob("증거*.jpg")):
            zinfo_img = zipfile.ZipInfo(img_path.name)
            zinfo_img.flag_bits |= 0x800
            zinfo_img.compress_type = zipfile.ZIP_DEFLATED
            zinfo_img.date_time = time.localtime(img_path.stat().st_mtime)[:6]
            with img_path.open("rb") as f_in, zf.open(zinfo_img, "w") as f_out:
                while chunk := f_in.read(1024 * 1024):
                    f_out.write(chunk)

        # 3. 영상 모드일 때 원본 영상 (ZIP_STORED, 무압축)
        if ev_mode == "video_photos3" and video_file and video_file.exists():
            v_name = f"영상{video_file.suffix}"
            zinfo_vid = zipfile.ZipInfo(v_name)
            zinfo_vid.flag_bits |= 0x800
            zinfo_vid.compress_type = zipfile.ZIP_STORED
            zinfo_vid.date_time = time.localtime(video_file.stat().st_mtime)[:6]
            with video_file.open("rb") as f_in, zf.open(zinfo_vid, "w") as f_out:
                while chunk := f_in.read(1024 * 1024):
                    f_out.write(chunk)

    spooled.seek(0)

    def file_iterator():
        try:
            while chunk := spooled.read(1024 * 1024):
                yield chunk
        finally:
            spooled.close()

    ascii_filename = "evidence.zip"
    utf8_filename = f"신고서_증거자료_{analysis_id[:8]}.zip"
    encoded_filename = urllib.parse.quote(utf8_filename)
    content_disposition = f'attachment; filename="{ascii_filename}"; filename*=UTF-8\'\'{encoded_filename}'

    return StreamingResponse(
        file_iterator(),
        media_type="application/zip",
        headers={
            "Content-Disposition": content_disposition,
            "Cache-Control": "no-cache",
        },
    )


@router.post("/{analysis_id}/review")
async def submit_review(
    analysis_id: str,
    req: ReviewRequest,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """멈춤 2 재개: 승인 / 수정 후 승인 / 다시 추천받기 / 중단 (SPEC 13)."""
    analysis = repo.get_analysis(analysis_id)
    if not analysis or analysis.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "ANALYSIS_NOT_FOUND", "message": "분석을 찾을 수 없습니다."},
        )

    if analysis.get("status") != "awaiting_review":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "INVALID_STATUS", "message": "검토를 기다리는 상태가 아닙니다."},
        )

    if req.action == "abort":
        return abort_workflow(analysis_id, user_id)

    if req.action == "regenerate":
        reg_count = analysis.get("regenerate_count", 0)
        if reg_count >= 1:
            return {
                "status": "awaiting_review",
                "regenerate_left": 0,
                "message": "다시 추천받기는 1회 제공됩니다",
            }
        repo.update_analysis(analysis_id, {"status": "drafting", "regenerate_count": 1})
        start_regenerate_async(analysis_id, user_id)
        return {"status": "drafting"}

    # approve or edit:
    req_draft_dict = req.draft.model_dump(exclude_none=True) if req.draft else None
    return finalize_review(analysis_id, user_id, req.action, req_draft_dict)
