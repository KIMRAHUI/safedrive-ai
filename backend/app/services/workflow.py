import logging
import threading
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from app.db.repository import get_repository_instance
from app.graph.build import build_graph
from app.graph.checkpointer import delete_thread_checkpoints
from app.graph.nodes import get_session_dir, safe_delete
from app.observability import build_langgraph_config, record_report_trace_summary
from app.services.event_manager import event_manager
from app.services.evidence import format_candidate_frames

logger = logging.getLogger(__name__)


def run_graph_phase1(
    analysis_id: str,
    user_id: str,
    video_path: str,
    violation_type: str,
    analysis_cache: str | None = None,
    report_mode: str = "single",
) -> None:
    """Phase 1: preprocess -> analyze_video -> prepare_candidates -> pause at await_user_inputs."""
    repo = get_repository_instance()
    repo.update_analysis(analysis_id, {"status": "running"})
    event_manager.publish(analysis_id, "node", {"step": "preprocess", "status": "start"})

    config = build_langgraph_config(analysis_id)
    graph = build_graph()

    initial_state = {
        "analysis_id": analysis_id,
        "user_id": user_id,
        "video_path": video_path,
        "video_meta": {},
        "violation_type": violation_type,
        "report_mode": report_mode,
        "detections": [],
        "ai_candidate": None,
        "video_model_used": None,
        "candidate_frames": [],
        "recommended_times": [],
        "intake": None,
        "evidence": [],
        "observation": None,
        "legal_bundle": None,
        "kb_version": None,
        "draft": None,
        "generation_attempts": 0,
        "regenerate_count": 0,
        "review_action": None,
        "final_draft": None,
        "events": [],
        "error": None,
        "analysis_cache": analysis_cache,
    }

    try:
        interrupted = False
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            for node_name, updates in chunk.items():
                if node_name == "__interrupt__":
                    state = graph.get_state(config).values
                    ai_status = state.get("ai_status")
                    if not ai_status:
                        ai_status = "ok" if state.get("ai_candidate") else "unavailable"
                    repo.update_analysis(
                        analysis_id,
                        {
                            "status": "awaiting_inputs",
                            "video_model_used": state.get("video_model_used"),
                            "ai_candidate": state.get("ai_candidate"),
                        },
                    )
                    event_manager.publish(
                        analysis_id,
                        "ai_result",
                        {
                            "ai_candidate": state.get("ai_candidate"),
                            "recommended_times": state.get("recommended_times", []),
                            "video_model_used": state.get("video_model_used"),
                            "ai_status": ai_status,
                        },
                    )
                    event_manager.publish(
                        analysis_id,
                        "awaiting_inputs",
                        {
                            "candidate_frames": format_candidate_frames(state.get("candidate_frames", [])),
                            "recommended_times": state.get("recommended_times", []),
                            "video_model_used": state.get("video_model_used"),
                            "report_mode": state.get("report_mode", "single") or "single",
                        },
                    )
                    interrupted = True
                elif isinstance(updates, dict) and "events" in updates:
                    for ev in updates["events"]:
                        event_manager.publish(analysis_id, "node", ev)

                if isinstance(updates, dict) and updates.get("error"):
                    err = updates.get("error")
                    repo.update_analysis(analysis_id, {"status": "failed", "error_code": err})
                    s_dir = get_session_dir(analysis_id)
                    if s_dir.exists():
                        safe_delete(s_dir, session_dir=s_dir, is_dir=True)
                    event_manager.publish(analysis_id, "failed", {"error": err})
                    return
        if interrupted:
            return
    except Exception as exc:
        logger.exception(f"Error in run_graph_phase1 for {analysis_id}: {exc}")
        repo.update_analysis(analysis_id, {"status": "failed", "error_code": str(exc)})
        s_dir = get_session_dir(analysis_id)
        if s_dir.exists():
            safe_delete(s_dir, session_dir=s_dir, is_dir=True)
        event_manager.publish(analysis_id, "failed", {"error": str(exc)})


def run_graph_phase2(
    analysis_id: str,
    user_id: str,
    intake: dict[str, Any],
    times: list[float],
    evidence_mode: str = "photos4",
    report_mode: str = "single",
) -> None:
    """Phase 2: await_user_inputs -> build_evidence -> retrieve_law -> generate_draft -> verify_draft -> pause at human_review."""
    repo = get_repository_instance()
    config = build_langgraph_config(analysis_id)
    graph = build_graph()

    resume_payload = {
        "action": "continue",
        "intake": intake,
        "times": times,
        "evidence_mode": evidence_mode,
        "report_mode": report_mode,
    }

    try:
        interrupted = False
        for chunk in graph.stream(Command(resume=resume_payload), config=config, stream_mode="updates"):
            for node_name, updates in chunk.items():
                if node_name == "__interrupt__":
                    state = graph.get_state(config).values
                    repo.update_analysis(analysis_id, {"status": "awaiting_review"})
                    event_manager.publish(
                        analysis_id,
                        "awaiting_review",
                        {
                            "draft": state.get("draft"),
                            "regenerate_left": max(0, 1 - state.get("regenerate_count", 0)),
                            "report_mode": state.get("report_mode", "single") or "single",
                        },
                    )
                    interrupted = True
                elif isinstance(updates, dict) and "events" in updates:
                    for ev in updates["events"]:
                        event_manager.publish(analysis_id, "node", ev)

                if isinstance(updates, dict) and updates.get("error"):
                    err = updates.get("error")
                    repo.update_analysis(analysis_id, {"status": "failed", "error_code": err})
                    s_dir = get_session_dir(analysis_id)
                    if s_dir.exists():
                        safe_delete(s_dir, session_dir=s_dir, is_dir=True)
                    event_manager.publish(analysis_id, "failed", {"error": err})
                    return
        if interrupted:
            return
    except Exception as exc:
        logger.exception(f"Error in run_graph_phase2 for {analysis_id}: {exc}")
        repo.update_analysis(analysis_id, {"status": "failed", "error_code": str(exc)})
        s_dir = get_session_dir(analysis_id)
        if s_dir.exists():
            safe_delete(s_dir, session_dir=s_dir, is_dir=True)
        event_manager.publish(analysis_id, "failed", {"error": str(exc)})


def run_graph_regenerate(analysis_id: str, user_id: str) -> None:
    """다시 추천받기 실행 (1회차): human_review -> generate_draft -> verify_draft -> pause at human_review."""
    repo = get_repository_instance()
    config = build_langgraph_config(analysis_id)
    graph = build_graph()

    resume_payload = {"action": "regenerate"}
    try:
        interrupted = False
        for chunk in graph.stream(Command(resume=resume_payload), config=config, stream_mode="updates"):
            for node_name, updates in chunk.items():
                if node_name == "__interrupt__":
                    state = graph.get_state(config).values
                    repo.update_analysis(
                        analysis_id,
                        {
                            "status": "awaiting_review",
                            "regenerate_count": state.get("regenerate_count", 1),
                        },
                    )
                    event_manager.publish(
                        analysis_id,
                        "awaiting_review",
                        {
                            "draft": state.get("draft"),
                            "regenerate_left": max(0, 1 - state.get("regenerate_count", 1)),
                            "report_mode": state.get("report_mode", "single") or "single",
                        },
                    )
                    interrupted = True
                elif isinstance(updates, dict) and "events" in updates:
                    for ev in updates["events"]:
                        event_manager.publish(analysis_id, "node", ev)

                if isinstance(updates, dict) and updates.get("error"):
                    err = updates.get("error")
                    repo.update_analysis(analysis_id, {"status": "failed", "error_code": err})
                    event_manager.publish(analysis_id, "failed", {"error": err})
                    return
        if interrupted:
            return
    except Exception as exc:
        logger.exception(f"Error in run_graph_regenerate for {analysis_id}: {exc}")
        repo.update_analysis(analysis_id, {"status": "failed", "error_code": str(exc)})
        event_manager.publish(analysis_id, "failed", {"error": str(exc)})


def finalize_review(
    analysis_id: str,
    user_id: str,
    action: str,
    req_draft: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """human_review -> finalize -> END 실행 및 reports 저장, 세션 폴더/체크포인트 삭제."""
    repo = get_repository_instance()
    config = build_langgraph_config(analysis_id)
    graph = build_graph()
    state = graph.get_state(config).values

    draft_val = state.get("draft")
    if action == "edit" and req_draft:
        edited_draft = dict(draft_val or {})
        if req_draft.get("title"):
            edited_draft["title"] = req_draft["title"]
        if req_draft.get("body"):
            edited_draft["body"] = req_draft["body"]
        final_val = edited_draft
        edited = True
        resume_payload = {"action": "edit", "draft": final_val}
    else:
        final_val = draft_val
        edited = False
        resume_payload = {"action": "approve"}

    for chunk in graph.stream(Command(resume=resume_payload), config=config, stream_mode="updates"):
        for node_name, updates in chunk.items():
            if isinstance(updates, dict) and "events" in updates:
                for ev in updates["events"]:
                    event_manager.publish(analysis_id, "node", ev)

    ev_mode = state.get("evidence_mode", "photos4")
    if ev_mode == "video_photos3":
        ev_dir = get_session_dir(analysis_id) / "evidence"
        has_video = False
        if ev_dir.exists():
            for f in ev_dir.iterdir():
                if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
                    has_video = True
                    break
        if not has_video:
            logger.warning("영상 모드 확정 시점에 보관된 영상 파일이 존재하지 않습니다.")

    if isinstance(final_val, dict):
        final_val["evidence_mode"] = ev_mode
    if isinstance(draft_val, dict):
        draft_val["evidence_mode"] = ev_mode

    # 1. reports 저장
    report_id = str(uuid.uuid4())
    repo.create_report({
        "id": report_id,
        "analysis_id": analysis_id,
        "user_id": user_id,
        "draft": draft_val or {},
        "final": final_val or {},
        "edited": edited,
        "kb_version": state.get("kb_version"),
    })
    record_report_trace_summary(analysis_id=analysis_id, report_id=report_id)

    # 2. analyses 상태 completed 갱신
    repo.update_analysis(analysis_id, {"status": "completed"})

    # 3. 체크포인트 thread 삭제
    delete_thread_checkpoints(analysis_id)

    # 4. SSE 완료 이벤트 발행
    event_manager.publish(analysis_id, "completed", {"report_id": report_id})

    return {"status": "completed", "report_id": report_id}


def abort_workflow(analysis_id: str, user_id: str) -> dict[str, Any]:
    """워크플로우 중단: finalize 호출로 세션 폴더 삭제 후 체크포인트 정리 및 aborted 상태 갱신."""
    repo = get_repository_instance()
    config = build_langgraph_config(analysis_id)
    graph = build_graph()

    for chunk in graph.stream(Command(resume={"action": "abort"}), config=config, stream_mode="updates"):
        for node_name, updates in chunk.items():
            if isinstance(updates, dict) and "events" in updates:
                for ev in updates["events"]:
                    event_manager.publish(analysis_id, "node", ev)

    repo.update_analysis(analysis_id, {"status": "aborted"})
    delete_thread_checkpoints(analysis_id)
    event_manager.publish(analysis_id, "aborted", {})

    return {"status": "aborted"}


def start_phase1_async(
    analysis_id: str,
    user_id: str,
    video_path: str,
    violation_type: str,
    analysis_cache: str | None = None,
    report_mode: str = "single",
) -> None:
    threading.Thread(
        target=run_graph_phase1,
        args=(analysis_id, user_id, video_path, violation_type, analysis_cache, report_mode),
        daemon=True,
    ).start()


def start_phase2_async(
    analysis_id: str,
    user_id: str,
    intake: dict[str, Any],
    times: list[float],
    evidence_mode: str = "photos4",
    report_mode: str = "single",
) -> None:
    threading.Thread(
        target=run_graph_phase2,
        args=(analysis_id, user_id, intake, times, evidence_mode, report_mode),
        daemon=True,
    ).start()


def start_regenerate_async(analysis_id: str, user_id: str) -> None:
    threading.Thread(
        target=run_graph_regenerate,
        args=(analysis_id, user_id),
        daemon=True,
    ).start()
