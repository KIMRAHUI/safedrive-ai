from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.domain.violation_types import is_ai_supported
from app.graph.nodes import NODES
from app.graph.state import AnalysisState


def route_after_preprocess(state: AnalysisState) -> Literal["ok", "skip_ai", "end"]:
    """preprocess 후 라우팅 결정 (SPEC 6-3, 14-6-1)."""
    if state.get("error"):
        return "end"
    v_type = state.get("violation_type")
    if not is_ai_supported(v_type):
        return "skip_ai"
    return "ok"


def route_after_extract_frames(state: AnalysisState) -> Literal["ok", "skip_ai", "end"]:
    """extract_frames 후 라우팅 결정 (SPEC 6-3, 14-6-1).

    - 에러 발생 시: "end" (END)
    - AI 영상 분석 미지원 위반 유형: "skip_ai" (prepare_candidates)
    - AI 영상 분석 지원 위반 유형: "ok" (analyze_video)
    """
    if state.get("error"):
        return "end"
    v_type = state.get("violation_type")
    if not is_ai_supported(v_type):
        return "skip_ai"
    return "ok"


def route_after_verify(state: AnalysisState) -> Literal["ok", "retry", "template"]:
    """verify_draft 후 라우팅 결정 (SPEC 6-3).

    - 검증 통과(passed=True) -> "ok" (human_review)
    - 대체 초안 사용(fallback_used=True) -> "template" (human_review)
    - 1회차 실패 -> "retry" (generate_draft)
    - 그 외 -> "template" (human_review)
    """
    draft = state.get("draft") or {}
    check = draft.get("citation_check") or {}

    if check.get("passed"):
        return "ok"
    if check.get("fallback_used"):
        return "template"
    if state.get("generation_attempts", 0) < 2:
        return "retry"
    return "template"


def route_after_review(state: AnalysisState) -> Literal["done", "regenerate"]:
    """human_review 후 라우팅 결정 (SPEC 6-3).

    - 다시 추천받기 -> "regenerate" (generate_draft)
    - 확정 / 수정 / 중단 -> "done" (finalize)
    """
    if state.get("review_action") == "regenerate":
        return "regenerate"
    return "done"


def build_graph(checkpointer: Any | None = None) -> Any:
    """SPEC 6-3 LangGraph StateGraph 그래프 빌더 (기본 MemorySaver, 설정/인자에 따라 PostgresSaver)."""
    if checkpointer is None:
        from app.graph.checkpointer import get_checkpointer
        checkpointer = get_checkpointer()
    elif isinstance(checkpointer, str):
        from app.graph.checkpointer import get_checkpointer
        checkpointer = get_checkpointer(checkpointer)

    g = StateGraph(AnalysisState)

    for name, fn in NODES.items():
        g.add_node(name, fn)

    g.add_edge(START, "preprocess")
    g.add_edge("preprocess", "extract_frames")
    g.add_conditional_edges(
        "extract_frames",
        route_after_extract_frames,
        {"ok": "analyze_video", "skip_ai": "prepare_candidates", "end": END},
    )
    g.add_edge("analyze_video", "prepare_candidates")
    g.add_edge("prepare_candidates", "await_user_inputs")

    g.add_conditional_edges(
        "await_user_inputs",
        lambda s: "abort" if s.get("review_action") == "abort" else "go",
        {"go": "build_evidence", "abort": "finalize"},
    )
    g.add_edge("build_evidence", "retrieve_law")
    g.add_edge("retrieve_law", "generate_draft")
    g.add_edge("generate_draft", "verify_draft")
    g.add_conditional_edges(
        "verify_draft",
        route_after_verify,
        {"ok": "human_review", "retry": "generate_draft", "template": "human_review"},
    )
    g.add_conditional_edges(
        "human_review",
        route_after_review,
        {"done": "finalize", "regenerate": "generate_draft"},
    )
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer)
