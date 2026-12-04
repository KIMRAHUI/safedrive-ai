import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from langgraph.types import interrupt

from app.config import settings
from app.domain.violation_types import (
    VIOLATION_TYPES,
    get_basis_chunk_ids,
    is_ai_supported,
)
from app.graph.state import AnalysisState, Detection, EvidenceRef
from app.rag.retrieve import VIOLATION_BASIS_MAP, build_legal_context, get_chunk_by_id
from app.services.draft import (
    DraftInput,
    DraftLLMOutput,
    EvidenceScene,
    assemble_draft_report,
    build_candidates,
    build_draft_prompt,
    build_template_draft,
    call_draft_model,
    format_location_str,
    format_occurred_at_str,
    get_max_kb_version,
    select_observation,
    to_evidence_refs,
    validate_draft,
)
from app.services.evidence import (
    _save_image_bytes,
    extract_candidate_frames,
    extract_frame,
    format_candidate_frames,
    get_video_meta,
    recommended_times,
    render_evidence_image,
)
from app.services.event_manager import event_manager
from app.services.gemini import (
    analyze_video as service_analyze_video,
    parse_time_to_seconds,
)

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent


def get_session_base_dir() -> Path:
    base = Path(settings.SESSION_TMP_DIR)
    if not base.is_absolute():
        return (ROOT_DIR / base).resolve()
    return base.resolve()


def get_session_dir(analysis_id: str) -> Path:
    return get_session_base_dir() / analysis_id


def safe_delete(
    target_path: str | Path,
    session_dir: str | Path | None = None,
    is_dir: bool = False,
) -> tuple[bool, dict[str, Any] | None]:
    """SESSION_TMP_DIR 아래의 파일 또는 디렉토리만 안전하게 삭제합니다.

    - 심볼릭 링크 및 상대 경로 (..) 방지를 위해 resolve() 후 부모 관계 검사
    - 호출자가 넘긴 session_dir도 resolve해서 SESSION_TMP_DIR 아래인지 먼저 확인하고, 아니면 거절
    - 대상 경로는 항상 SESSION_TMP_DIR 아래여야 하고 SESSION_TMP_DIR 자체는 지우지 않음
    """
    target = Path(target_path).resolve()
    session_base = get_session_base_dir()

    # 1. 대상 경로는 SESSION_TMP_DIR 자체이거나 그 외부면 거절
    if target == session_base:
        warning_event = {
            "step": "safe_delete",
            "status": "warning",
            "message": f"삭제 거절: 세션 루트 디렉토리({session_base})는 삭제할 수 없습니다.",
        }
        logger.warning(warning_event["message"])
        return False, warning_event

    try:
        target.relative_to(session_base)
    except ValueError:
        warning_event = {
            "step": "safe_delete",
            "status": "warning",
            "message": f"삭제 거절: 대상 경로({target})가 세션 루트({session_base}) 외부입니다.",
        }
        logger.warning(warning_event["message"])
        return False, warning_event

    # 2. session_dir가 주어진 경우, session_dir도 resolve하여 session_base 하위인지 먼저 확인
    allowed_boundary = session_base
    if session_dir is not None:
        resolved_session_dir = Path(session_dir).resolve()
        try:
            rel = resolved_session_dir.relative_to(session_base)
            if rel == Path("."):
                warning_event = {
                    "step": "safe_delete",
                    "status": "warning",
                    "message": f"삭제 거절: 지정된 세션 디렉토리({resolved_session_dir})는 세션 루트({session_base}) 자체일 수 없습니다.",
                }
                logger.warning(warning_event["message"])
                return False, warning_event
        except ValueError:
            warning_event = {
                "step": "safe_delete",
                "status": "warning",
                "message": f"삭제 거절: 지정된 세션 디렉토리({resolved_session_dir})가 세션 루트({session_base}) 외부입니다.",
            }
            logger.warning(warning_event["message"])
            return False, warning_event

        allowed_boundary = resolved_session_dir

    # 3. target이 allowed_boundary 범위 안인지 확인
    try:
        if is_dir and target == allowed_boundary:
            # session_dir 자체를 삭제하는 경우 (finalize 등)
            pass
        else:
            target.relative_to(allowed_boundary)
    except ValueError:
        warning_event = {
            "step": "safe_delete",
            "status": "warning",
            "message": f"삭제 거절: 세션 임시 디렉토리({allowed_boundary}) 외부 경로는 삭제할 수 없습니다 ({target}).",
        }
        logger.warning(warning_event["message"])
        return False, warning_event

    if not target.exists():
        return True, None

    try:
        if is_dir or target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return True, None
    except Exception as exc:
        err_event = {
            "step": "safe_delete",
            "status": "warning",
            "message": f"파일 삭제 실패 ({target}): {exc}",
        }
        logger.warning(err_event["message"])
        return False, err_event


def preprocess(state: AnalysisState) -> dict[str, Any]:
    """ffprobe/OpenCV로 길이·해상도 확인. 3초 미만·15초 초과·100MB 초과면 거절 (SPEC 6-2)."""
    meta = state.get("video_meta")
    video_path = state.get("video_path")

    if not meta:
        if not video_path:
            err = "영상 파일 경로(video_path)가 지정되지 않았습니다."
            return {
                "error": err,
                "events": [{"step": "preprocess", "status": "error", "message": err}],
            }

        v_path = Path(video_path).resolve()
        if not v_path.exists():
            alt_path = ROOT_DIR / video_path
            if alt_path.exists():
                v_path = alt_path.resolve()
            else:
                err = f"영상 파일을 찾을 수 없습니다: {video_path}"
                return {
                    "error": err,
                    "events": [{"step": "preprocess", "status": "error", "message": err}],
                }

        try:
            duration_sec, fps, width, height, _ = get_video_meta(v_path)
            file_size_mb = v_path.stat().st_size / (1024 * 1024)
            meta = {
                "duration_sec": round(duration_sec, 2),
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "file_size_mb": round(file_size_mb, 2),
            }
        except Exception as exc:
            err = f"영상 메타데이터 추출 실패: {exc}"
            return {
                "error": err,
                "events": [{"step": "preprocess", "status": "error", "message": err}],
            }

    duration_sec = meta.get("duration_sec", 0.0)
    file_size_mb = meta.get("file_size_mb", 0.0)

    if duration_sec < settings.MIN_VIDEO_SECONDS:
        err = f"영상이 너무 짧습니다 ({duration_sec:.1f}초 < {settings.MIN_VIDEO_SECONDS}초). 3~15초 영상을 업로드해 주세요."
        return {
            "error": err,
            "video_meta": meta,
            "events": [{"step": "preprocess", "status": "error", "message": err}],
        }

    if duration_sec > settings.MAX_VIDEO_SECONDS:
        err = f"영상이 너무 깁니다 ({duration_sec:.1f}초 > {settings.MAX_VIDEO_SECONDS}초). 3~15초 영상을 업로드해 주세요."
        return {
            "error": err,
            "video_meta": meta,
            "events": [{"step": "preprocess", "status": "error", "message": err}],
        }

    if file_size_mb > settings.MAX_VIDEO_MB:
        err = f"파일 크기가 너무 큽니다 ({file_size_mb:.1f}MB > {settings.MAX_VIDEO_MB}MB). 100MB 이하 파일을 업로드해 주세요."
        return {
            "error": err,
            "video_meta": meta,
            "events": [{"step": "preprocess", "status": "error", "message": err}],
        }

    return {
        "video_meta": meta,
        "events": [{"step": "preprocess", "status": "done", "meta": meta}],
    }


def analyze_video(state: AnalysisState) -> dict[str, Any]:
    """영상 모델 호출(기본 모델 -> 폴백 모델 1회 -> 둘 다 실패 시 detections=[]).

    analysis_cache가 있으면 API 호출 없이 캐시 JSON을 직접 읽습니다 (SPEC 6-2).
    """
    cache_path = state.get("analysis_cache")
    if cache_path:
        c_path = Path(cache_path).resolve()
        if not c_path.exists():
            alt_path = ROOT_DIR / cache_path
            if alt_path.exists():
                c_path = alt_path.resolve()

        if c_path.exists():
            data = json.loads(c_path.read_text(encoding="utf-8"))
            analysis_dict = data.get("analysis") if "analysis" in data else data
            raw_dets = analysis_dict.get("detections", [])
            dets: list[Detection] = []
            for d in raw_dets:
                dets.append({
                    "violation_type": d.get("violation_type", "none"),
                    "start_time": d.get("start_time", "00:00.0"),
                    "end_time": d.get("end_time", "00:00.0"),
                    "confidence": float(d.get("confidence", 0.0)),
                    "vehicle_box": d.get("vehicle_box", [0, 0, 0, 0]),
                    "lane_marking": d.get("lane_marking", "unknown"),
                    "rationale": d.get("rationale", ""),
                })

            valid_dets = [d for d in dets if d["confidence"] >= 0.5 and d["violation_type"] != "none"]
            ai_cand = max(valid_dets, key=lambda x: x["confidence"]) if valid_dets else None
            model_used = data.get("model") or "gemini-3.8-flash"

            return {
                "detections": dets,
                "ai_candidate": ai_cand,
                "video_model_used": model_used,
                "ai_status": "ok",
                "events": [{
                    "step": "analyze_video",
                    "status": "done",
                    "source": "cache",
                    "model": model_used,
                    "detections_count": len(dets),
                }],
            }

    primary_model = settings.require_gemini_video_model()
    fallback_model = settings.GEMINI_VIDEO_FALLBACK_MODEL
    video_path = state.get("video_path", "")

    v_type = state.get("violation_type", "auto")
    fps_val = state.get("video_meta", {}).get("fps")

    raw_dets = []
    model_used = None

    import time
    primary_timeout = settings.VIDEO_PRIMARY_TIMEOUT_SEC
    primary_deadline = time.time() + primary_timeout

    try:
        res, _, _, _, _ = service_analyze_video(
            video_path=video_path,
            selected_type=v_type,
            fps=fps_val,
            model=primary_model,
            deadline=primary_deadline,
        )
        model_used = primary_model
        raw_dets = [d.model_dump() if hasattr(d, "model_dump") else d for d in res.detections]
    except Exception as exc:
        logger.warning(f"Primary video model ({primary_model}) failed: {exc}. Retrying with fallback ({fallback_model})...")
        fallback_timeout = getattr(settings, "VIDEO_FALLBACK_TIMEOUT_SEC", 40)
        fallback_deadline = time.time() + fallback_timeout
        try:
            res, _, _, _, _ = service_analyze_video(
                video_path=video_path,
                selected_type=v_type,
                fps=fps_val,
                model=fallback_model,
                deadline=fallback_deadline,
            )
            model_used = fallback_model
            raw_dets = [d.model_dump() if hasattr(d, "model_dump") else d for d in res.detections]
        except Exception as exc2:
            logger.error(f"Fallback video model ({fallback_model}) also failed: {exc2}. Proceeding with detections=[].")
            analysis_id = state.get("analysis_id")
            if analysis_id:
                event_manager.publish(
                    analysis_id,
                    "ai_result",
                    {
                        "ai_candidate": None,
                        "recommended_times": [],
                        "video_model_used": None,
                        "ai_status": "unavailable",
                    },
                )
            return {
                "detections": [],
                "ai_candidate": None,
                "video_model_used": None,
                "ai_status": "unavailable",
                "events": [{"step": "analyze_video", "status": "failed", "message": "AI 추천을 쓸 수 없음"}],
            }

    dets: list[Detection] = []
    for d in raw_dets:
        dets.append({
            "violation_type": d.get("violation_type", "none"),
            "start_time": d.get("start_time", "00:00.0"),
            "end_time": d.get("end_time", "00:00.0"),
            "confidence": float(d.get("confidence", 0.0)),
            "vehicle_box": d.get("vehicle_box", [0, 0, 0, 0]),
            "lane_marking": d.get("lane_marking", "unknown"),
            "rationale": d.get("rationale", ""),
        })

    valid_dets = [d for d in dets if d["confidence"] >= 0.5 and d["violation_type"] != "none"]
    ai_cand = max(valid_dets, key=lambda x: x["confidence"]) if valid_dets else None

    return {
        "detections": dets,
        "ai_candidate": ai_cand,
        "video_model_used": model_used,
        "ai_status": "ok",
        "events": [{
            "step": "analyze_video",
            "status": "done",
            "model": model_used,
            "detections_count": len(dets),
        }],
    }


def extract_frames(state: AnalysisState) -> dict[str, Any]:
    """preprocess 바로 뒤에 후보 프레임을 추출하여 사용자에게 장면 사진을 분석보다 먼저 제공합니다."""
    frames: list[dict[str, Any]] = state.get("candidate_frames") or []
    video_path = state.get("video_path")
    analysis_id = state.get("analysis_id", "temp")

    if not frames and video_path:
        v_p = Path(video_path).resolve()
        if not v_p.exists():
            alt = ROOT_DIR / video_path
            if alt.exists():
                v_p = alt.resolve()

        if v_p.exists():
            session_dir = get_session_dir(analysis_id)
            out_dir = session_dir / "candidates"
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                frames = extract_candidate_frames(v_p, out_dir=out_dir)
            except Exception as exc:
                logger.warning(f"extract_candidate_frames failed: {exc}")
                frames = []

    # 프레임 추출 완료 시 SSE 이벤트 발행 (frames_ready)
    cand_items = format_candidate_frames(frames)

    event_manager.publish(
        analysis_id,
        "frames_ready",
        {
            "step": "frames_ready",
            "status": "done",
            "frames_count": len(frames),
            "candidate_frames": cand_items,
        },
    )

    return {
        "candidate_frames": frames,
        "events": [{
            "step": "extract_frames",
            "status": "done",
            "frames_count": len(frames),
        }],
    }


def prepare_candidates(state: AnalysisState) -> dict[str, Any]:
    """타임라인 후보 프레임 및 AI 추천 시각(start, mid, end) 추출 (SPEC 6-2, 14-6-1)."""
    v_type = state.get("violation_type")
    is_unsupported = not is_ai_supported(v_type)

    events: list[dict[str, Any]] = []

    if is_unsupported:
        # AI 영상 분석 미지원 유형 (SPEC 14-6-1): AI 추천 없이 사용자 수동 선택 진행
        events.append({
            "step": "ai_skipped",
            "message": "이 유형은 AI가 장면을 찾지 않습니다",
            "code": "ai_skipped_unsupported_type",
        })
        ai_cand = None
        rec_times: list[float] = []
    else:
        ai_cand = state.get("ai_candidate")
        rec_times = []
        duration_sec = state.get("video_meta", {}).get("duration_sec", 15.0)
        fps_val = state.get("video_meta", {}).get("fps", 5.0)
        if ai_cand:
            s_sec = parse_time_to_seconds(ai_cand["start_time"])
            e_sec = parse_time_to_seconds(ai_cand["end_time"])
            rec_times = recommended_times(s_sec, e_sec, duration_sec, fps=fps_val)

    frames: list[dict[str, Any]] = state.get("candidate_frames") or []
    video_path = state.get("video_path")

    # 이미 extract_frames에서 추출된 프레임이 있으면 재사용, 비어 있는 경우에만 fallback
    if not frames and video_path:
        v_p = Path(video_path).resolve()
        if not v_p.exists():
            alt = ROOT_DIR / video_path
            if alt.exists():
                v_p = alt.resolve()

        if v_p.exists():
            analysis_id = state.get("analysis_id", "temp")
            session_dir = get_session_dir(analysis_id)
            out_dir = session_dir / "candidates"
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                frames = extract_candidate_frames(v_p, out_dir=out_dir)
            except Exception as exc:
                logger.warning(f"extract_candidate_frames fallback failed: {exc}")
                frames = []

    res: dict[str, Any] = {
        "candidate_frames": frames,
        "recommended_times": rec_times,
        "events": events + [{
            "step": "prepare_candidates",
            "status": "done",
            "frames_count": len(frames),
            "recommended_times": rec_times,
        }],
    }
    if is_unsupported:
        res["detections"] = []
        res["ai_candidate"] = None
        res["video_model_used"] = None
        res["ai_status"] = "unavailable"

    return res



def await_user_inputs(state: AnalysisState) -> dict[str, Any]:
    """멈춤 1 (interrupt): 사용자 문진 답과 선택 장면 시각을 받아 대기·재개 (SPEC 6-2)."""
    got = interrupt({
        "candidate_frames": state.get("candidate_frames", []),
        "recommended_times": state.get("recommended_times", []),
        "video_model_used": state.get("video_model_used"),
    })

    action = got.get("action", "continue")
    if action == "abort":
        return {
            "review_action": "abort",
            "events": [{"step": "await_user_inputs", "status": "aborted"}],
        }

    intake = got.get("intake")
    if isinstance(intake, dict) and "violation_type" not in intake:
        intake["violation_type"] = state.get("violation_type")
    times = got.get("times", [])
    rec_times = state.get("recommended_times", [])

    ev_refs = to_evidence_refs(times, rec_times)
    obs = select_observation(state.get("ai_candidate"), ev_refs)
    evidence_mode = got.get("evidence_mode", "photos4") or "photos4"
    report_mode = got.get("report_mode") or state.get("report_mode", "single") or "single"

    return {
        "intake": intake,
        "evidence": ev_refs,
        "observation": obs,
        "evidence_mode": evidence_mode,
        "report_mode": report_mode,
        "events": [{
            "step": "await_user_inputs",
            "status": "resumed",
            "selected_count": len(ev_refs),
            "evidence_mode": evidence_mode,
            "report_mode": report_mode,
        }],
    }


def build_evidence(state: AnalysisState) -> dict[str, Any]:
    """사용자가 고른 시각의 원본 프레임으로 증거 이미지 생성, 원본 영상 경로 정리 (SPEC 6-2)."""
    ev_list = state.get("evidence", [])
    video_path = state.get("video_path")

    analysis_id = state.get("analysis_id", "temp")
    session_dir = get_session_dir(analysis_id)
    out_dir = session_dir / "evidence"
    out_dir.mkdir(parents=True, exist_ok=True)

    v_p = None
    if video_path:
        cand_p = Path(video_path).resolve()
        if cand_p.exists():
            v_p = cand_p
        else:
            alt = ROOT_DIR / video_path
            if alt.exists():
                v_p = alt.resolve()

    intake = state.get("intake") or {}
    loc_str = format_location_str(intake.get("location") or {})
    occ_str = format_occurred_at_str(intake.get("occurred_at", ""))
    v_type = state.get("violation_type")
    if not v_type:
        raise ValueError("state에 violation_type이 없습니다.")

    updated_ev: list[EvidenceRef] = []
    for idx, ev in enumerate(ev_list):
        t_sec = ev["time_sec"]
        file_name = ev.get("file_name", f"증거{idx + 1}.jpg")
        dest_path = out_dir / file_name

        if v_p is not None:
            try:
                frame = extract_frame(v_p, t_sec)
                img_bytes = render_evidence_image(
                    frame=frame,
                    violation_type=v_type,
                    t_sec=t_sec,
                    vehicle_box=None,
                    occurred_at=occ_str,
                    location=loc_str,
                )
                _save_image_bytes(dest_path, img_bytes)
                saved_path = str(dest_path)
            except Exception as exc:
                logger.warning(f"Failed rendering evidence image at {t_sec}s: {exc}")
                saved_path = str(dest_path)
        else:
            saved_path = str(dest_path)

        updated_ev.append({
            "file_name": file_name,
            "time_sec": t_sec,
            "source": ev.get("source", "user"),
            "path": saved_path,
        })

    # build_evidence가 끝나면: 영상 모드는 evidence 폴더에 보관, 사진 모드는 원본 영상 삭제 (T19-4, SPEC 6-2)
    evidence_mode = state.get("evidence_mode", "photos4") or "photos4"
    delete_events = []
    evidence_video_path = None
    new_video_path = None

    if video_path:
        v_path = Path(video_path).resolve()
        if evidence_mode == "video_photos3":
            orig_ext = v_path.suffix if v_path.suffix else ".mp4"
            dest_video_path = out_dir / f"영상{orig_ext}"
            try:
                if v_path.exists() and v_path != dest_video_path:
                    import shutil
                    shutil.move(str(v_path), str(dest_video_path))
                    try:
                        os.utime(str(dest_video_path), None)
                    except Exception as utime_err:
                        logger.warning(f"Failed to update video mtime: {utime_err}")
                    evidence_video_path = str(dest_video_path)
                    new_video_path = str(dest_video_path)
                elif dest_video_path.exists():
                    try:
                        os.utime(str(dest_video_path), None)
                    except Exception as utime_err:
                        logger.warning(f"Failed to update video mtime: {utime_err}")
                    evidence_video_path = str(dest_video_path)
                    new_video_path = str(dest_video_path)
            except Exception as exc:
                logger.warning(f"Failed to move video to evidence dir: {exc}")
                evidence_video_path = str(v_path)
                new_video_path = str(v_path)
            delete_events.append({
                "step": "build_evidence",
                "status": "video_preserved",
                "path": evidence_video_path,
            })
        else:
            success, warn = safe_delete(v_path, session_dir=session_dir)
            if warn:
                delete_events.append(warn)
            else:
                delete_events.append({
                    "step": "build_evidence",
                    "status": "video_deleted",
                    "path": str(v_path),
                })
            new_video_path = None

    return {
        "evidence": updated_ev,
        "video_path": new_video_path,
        "evidence_video_path": evidence_video_path,
        "events": [{
            "step": "build_evidence",
            "status": "done",
            "evidence_count": len(updated_ev),
            "evidence_mode": evidence_mode,
        }] + delete_events,
    }


def retrieve_law(state: AnalysisState) -> dict[str, Any]:
    """유형 및 추가 설명 기반 법령 RAG 검색 (SPEC 6-2, T19-5)."""
    v_type = state.get("violation_type")
    if not v_type:
        raise ValueError("state에 violation_type이 없습니다.")
    report_mode = state.get("report_mode", "single") or "single"
    intake = state.get("intake") or {}

    if report_mode == "multi":
        desc = intake.get("description") or intake.get("extra_note") or ""
        desc = desc.strip()
        if not desc:
            raise ValueError("복합 위반 신고는 설명(description)이 필수입니다.")
        query = desc
    else:
        type_info = VIOLATION_TYPES.get(v_type)
        type_desc = type_info.display_name if type_info else v_type
        extra = intake.get("extra_note")
        query = f"{type_desc} {extra}" if extra else type_desc

    try:
        bundle = build_legal_context(query, violation_type=v_type, report_mode=report_mode)
        kb_ver = get_max_kb_version()
    except Exception as exc:
        if report_mode == "multi":
            logger.warning(f"retrieve_law for multi failed ({exc}). Proceeding with empty legal bundle.")
            bundle = {
                "basis": [],
                "penalties": [],
                "related": [],
                "chunk_ids": [],
                "total_chunks": 0,
            }
            kb_ver = 2
        else:
            logger.warning(f"retrieve_law failed ({exc}). Falling back to primary basis chunk.")
            basis_cids = get_basis_chunk_ids(v_type)
            basis_chunks = []
            for cid in basis_cids:
                c = get_chunk_by_id(cid)
                if c:
                    basis_chunks.append(c)
            bundle = {
                "chunks": basis_chunks,
                "basis": basis_chunks,
                "basis_chunk_ids": basis_cids,
            }
            kb_ver = 2

    # chunks 키 일관성 보장
    chunks_list = bundle.get("chunks")
    if chunks_list is None:
        chunks_list = bundle.get("related", []) + bundle.get("basis", [])
        bundle["chunks"] = chunks_list

    return {
        "legal_bundle": bundle,
        "kb_version": kb_ver,
        "events": [{
            "step": "retrieve_law",
            "status": "done",
            "chunks_count": len(chunks_list),
        }],
    }


def generate_draft(state: AnalysisState) -> dict[str, Any]:
    """초안 생성 1회 (재시도 사유가 있으면 retry_block 반영, SPEC 6-2)."""
    attempts = state.get("generation_attempts", 0) + 1
    v_type = state.get("violation_type")
    if not v_type:
        raise ValueError("state에 violation_type이 없습니다.")

    rep_mode = state.get("report_mode", "single") or "single"
    d_input = DraftInput(
        intake=state.get("intake"),
        violation_type=v_type,
        evidence=[EvidenceScene(**e) for e in state.get("evidence", [])],
        observation=state.get("observation"),
        evidence_mode=state.get("evidence_mode", "photos4") or "photos4",
        report_mode=rep_mode,
    )

    bundle = state.get("legal_bundle") or {}
    candidates = build_candidates(bundle, violation_type=v_type)

    prev_issues = None
    curr_draft = state.get("draft")
    if curr_draft and isinstance(curr_draft, dict):
        check = curr_draft.get("citation_check") or {}
        if not check.get("passed"):
            prev_issues = check.get("issues")

    prompt_text = build_draft_prompt(
        draft_input=d_input,
        candidates=candidates,
        prev_issues=prev_issues,
    )

    llm_out = None
    is_fallback = False
    for sub_attempt in range(1, 3):
        try:
            llm_out = call_draft_model(prompt_text=prompt_text)
            is_fallback = False
            break
        except Exception as exc:
            err_str = str(exc)
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            is_429 = code in (429, "429") or "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
            if is_429:
                logger.error("Gemini API 429 Quota Exceeded. Immediately applying template draft.")
                llm_out = build_template_draft(d_input, candidates)
                is_fallback = True
                break

            is_retryable = (
                isinstance(exc, (TimeoutError, httpx.TimeoutException))
                or code in (503, "503", 504, "504")
                or any(w in err_str for w in ["503", "UNAVAILABLE", "timeout", "Timeout"])
            )
            if sub_attempt == 1 and is_retryable:
                logger.warning(f"Draft model transient error ({err_str}). Retrying once...")
                continue
            else:
                logger.error(f"Draft model call failed: {exc}. Applying template draft.")
                llm_out = build_template_draft(d_input, candidates)
                is_fallback = True
                break

    prev_first_issues = []
    if curr_draft and isinstance(curr_draft, dict):
        check = curr_draft.get("citation_check") or {}
        prev_first_issues = check.get("first_attempt_issues") or check.get("issues") or []

    interim_draft = {
        "llm_output": llm_out.model_dump(),
        "candidates": candidates,
        "is_fallback": is_fallback,
        "first_attempt_issues": prev_first_issues,
    }

    return {
        "interim_draft": interim_draft,
        "generation_attempts": attempts,
        "events": [{
            "step": "generate_draft",
            "status": "generated",
            "attempt": attempts,
            "fallback_used": is_fallback,
        }],
    }


def verify_draft(state: AnalysisState) -> dict[str, Any]:
    """인용 및 규칙 검증 (SPEC 6-2, SPEC 9-3). 통과면 human_review, 1회 실패면 재시도, 2회 실패면 정해진 틀."""
    attempts = state.get("generation_attempts", 1)
    v_type = state.get("violation_type")
    if not v_type:
        raise ValueError("state에 violation_type이 없습니다.")

    draft_val = state.get("interim_draft") or state.get("draft") or {}

    rep_mode = state.get("report_mode", "single") or "single"
    d_input = DraftInput(
        intake=state.get("intake"),
        violation_type=v_type,
        evidence=[EvidenceScene(**e) for e in state.get("evidence", [])],
        observation=state.get("observation"),
        evidence_mode=state.get("evidence_mode", "photos4") or "photos4",
        report_mode=rep_mode,
    )

    candidates = draft_val.get("candidates") or build_candidates(
        state.get("legal_bundle") or {}, violation_type=v_type
    )

    is_fallback = draft_val.get("is_fallback", False)
    raw_llm_out = draft_val.get("llm_output")
    llm_out = DraftLLMOutput(**raw_llm_out) if raw_llm_out else build_template_draft(d_input, candidates)

    if is_fallback:
        report = assemble_draft_report(
            llm_out=llm_out,
            draft_input=d_input,
            candidates=candidates,
            attempts_num=attempts,
            passed_val=False,
            issues_list=["API 오류 또는 할당량 초과로 정해진 틀 대체"],
            fallback_val=True,
            kb_version=state.get("kb_version"),
        )
        return {
            "draft": report.model_dump(),
            "interim_draft": None,
            "events": [{
                "step": "verify_draft",
                "status": "fallback_template",
                "attempt": attempts,
            }],
        }

    issues = validate_draft(llm_out, d_input, candidates)

    if not issues:
        first_issues = (
            draft_val.get("first_attempt_issues")
            or (state.get("draft") or {}).get("citation_check", {}).get("first_attempt_issues")
        )
        report = assemble_draft_report(
            llm_out=llm_out,
            draft_input=d_input,
            candidates=candidates,
            attempts_num=attempts,
            passed_val=True,
            issues_list=[],
            fallback_val=False,
            first_issues=first_issues,
            kb_version=state.get("kb_version"),
        )
        return {
            "draft": report.model_dump(),
            "interim_draft": None,
            "events": [{
                "step": "verify_draft",
                "status": "passed",
                "attempt": attempts,
            }],
        }

    # If issues found:
    if attempts == 1:
        report = assemble_draft_report(
            llm_out=llm_out,
            draft_input=d_input,
            candidates=candidates,
            attempts_num=attempts,
            passed_val=False,
            issues_list=issues,
            fallback_val=False,
            first_issues=list(issues),
            kb_version=state.get("kb_version"),
        )
        return {
            "draft": report.model_dump(),
            "interim_draft": None,
            "events": [{
                "step": "verify_draft",
                "status": "failed",
                "attempt": 1,
                "issues": issues,
                "action": "retry",
            }],
        }
    else:
        template_out = build_template_draft(d_input, candidates)
        first_issues = (
            draft_val.get("first_attempt_issues")
            or (state.get("draft") or {}).get("citation_check", {}).get("first_attempt_issues")
            or issues
        )
        report = assemble_draft_report(
            llm_out=template_out,
            draft_input=d_input,
            candidates=candidates,
            attempts_num=attempts,
            passed_val=False,
            issues_list=issues,
            fallback_val=True,
            first_issues=first_issues,
            kb_version=state.get("kb_version"),
        )
        return {
            "draft": report.model_dump(),
            "interim_draft": None,
            "events": [{
                "step": "verify_draft",
                "status": "fallback_template",
                "attempt": attempts,
                "issues": issues,
            }],
        }


def human_review(state: AnalysisState) -> dict[str, Any]:
    """멈춤 2 (interrupt): 최종 검토 및 확정 / 다시 추천받기(1회 무료) / 중단 (SPEC 6-2)."""
    curr_draft = state.get("draft")
    reg_count = state.get("regenerate_count", 0)

    msg = None
    while True:
        payload: dict[str, Any] = {
            "draft": curr_draft,
            "regenerate_left": max(0, 1 - reg_count),
        }
        if msg:
            payload["message"] = msg

        got = interrupt(payload)
        action = got.get("action", "approve")

        if action == "regenerate":
            if reg_count < 1:
                return {
                    "review_action": "regenerate",
                    "regenerate_count": reg_count + 1,
                    "generation_attempts": 0,
                    "events": [{"step": "human_review", "status": "regenerate", "remaining": 0}],
                }
            else:
                # 1회 무료 규칙 초과: 확정하지 않고 멈춤 유지, review_action은 approve가 아니어야 함
                msg = "다시 추천받기는 1회 제공됩니다"
                continue

        final_d = got.get("draft") or curr_draft
        return {
            "review_action": action,
            "final_draft": final_d,
            "events": [{"step": "human_review", "status": action}],
        }


def finalize(state: AnalysisState) -> dict[str, Any]:
    """결과 저장 및 세션 임시 파일 정리 (SPEC 6-2)."""
    action = state.get("review_action")
    analysis_id = state.get("analysis_id", "temp")
    session_dir = get_session_dir(analysis_id)

    cleanup_events = []
    if session_dir.exists():
        if action == "abort":
            # abort 시에는 세션 폴더 전체를 즉시 삭제
            success, warn = safe_delete(session_dir, session_dir=session_dir, is_dir=True)
            if warn:
                cleanup_events.append(warn)
            else:
                cleanup_events.append({
                    "step": "finalize",
                    "status": "session_dir_deleted",
                    "session_dir": str(session_dir),
                })
        else:
            # 확정 시: evidence 폴더는 30분 동안 보존하고 영상 파일 및 candidates 등 나머지만 삭제
            ev_dir = (session_dir / "evidence").resolve()
            for child in list(session_dir.iterdir()):
                if child.resolve() == ev_dir:
                    continue
                safe_delete(child, session_dir=session_dir, is_dir=child.is_dir())
            cleanup_events.append({
                "step": "finalize",
                "status": "session_cleaned_evidence_preserved",
                "session_dir": str(session_dir),
            })

            # 영상 모드 확정 시점에 보관된 영상 파일이 이미 없으면 경고 로그 (파일명·경로 없이)
            ev_mode = state.get("evidence_mode", "photos4")
            if ev_mode == "video_photos3":
                has_video = False
                if ev_dir.exists():
                    for f in ev_dir.iterdir():
                        if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
                            has_video = True
                            break
                if not has_video:
                    logger.warning("영상 모드 확정 시점에 보관된 영상 파일이 존재하지 않습니다.")

    if action == "abort":
        return {
            "events": cleanup_events + [{"step": "finalize", "status": "aborted"}],
        }

    final_draft = state.get("final_draft") or state.get("draft")
    out_dir_path = state.get("out_dir")
    saved_dir_str = None
    if out_dir_path:
        out_dir = Path(out_dir_path).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        if final_draft:
            draft_file = out_dir / "draft.json"
            draft_file.write_text(json.dumps(final_draft, ensure_ascii=False, indent=2), encoding="utf-8")

        evidence = state.get("evidence", [])
        if evidence:
            manifest_file = out_dir / "evidence_manifest.json"
            manifest_file.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        saved_dir_str = str(out_dir)

    return {
        "events": cleanup_events + [{
            "step": "finalize",
            "status": "completed",
            "saved_dir": saved_dir_str,
        }],
    }


NODES = {
    "preprocess": preprocess,
    "extract_frames": extract_frames,
    "analyze_video": analyze_video,
    "prepare_candidates": prepare_candidates,
    "await_user_inputs": await_user_inputs,
    "build_evidence": build_evidence,
    "retrieve_law": retrieve_law,
    "generate_draft": generate_draft,
    "verify_draft": verify_draft,
    "human_review": human_review,
    "finalize": finalize,
}

