"""LangGraph RAG pipeline for Stage 2 evaluation.

Graph topology:
  retrieve -> generate -> verify_citations -> [conditional R3 1-time retry -> generate] -> judge_faithfulness -> route
Reuses app.observability.mask_sensitive_data and app.observability.build_langgraph_config.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.observability import build_langgraph_config, mask_sensitive_data
from eval.rag_lab.rag_metrics import (
    evaluate_single_rag_output,
    parse_rag_json_response,
    verify_citations_and_references,
)


class RAGGraphState(TypedDict, total=False):
    """Explicit TypedDict state for the Stage 2 LangGraph RAG pipeline."""

    run_id: str
    condition: Literal["R0", "R1", "R2", "R3"]
    retrieval_method: Literal["hybrid", "vector", "none"]
    model_key: str
    dataset: str
    qid: str
    category: str
    style: str
    query: str
    masked_query: str
    gold_ids: list[str]
    top_k: int

    # Populated by `retrieve`
    retrieved_chunks: list[dict[str, Any]]

    # Populated by `generate`
    raw_response: str
    parsed_response: dict[str, Any] | None
    parse_error: str | None
    parse_retries: int
    initial_parse_failed: bool
    llm_calls: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    ratelimit_headers: dict[str, str]
    error: str | None

    # Populated by `verify_citations` and R3 retry
    verification: dict[str, Any]
    r3_retried: bool
    r3_initial_parsed: dict[str, Any] | None
    r3_initial_verification: dict[str, Any] | None

    # Populated by `judge_faithfulness` (in experiment mode when judge_fn is active)
    judge_enabled: bool
    judge_result: dict[str, Any]

    # Populated by `route`
    metrics: dict[str, Any]


def format_extractive_r1_answer(retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Builds the R1 extractive baseline output (Top-3 chunks concatenated verbatim, 0 LLM calls)."""
    top3 = retrieved_chunks[:3]
    if not top3:
        return {
            "answer": "",
            "citations": [],
            "abstain": True,
        }
    answer_text = "\n\n".join(str(ch.get("content", "")).strip() for ch in top3 if ch.get("content"))
    citations = [str(ch["chunk_id"]) for ch in top3 if ch.get("chunk_id")]
    return {
        "answer": answer_text,
        "citations": citations,
        "abstain": False,
    }


def build_rag_langgraph(
    *,
    retriever_fn: Callable[[str, str, int], list[dict[str, Any]]],
    generator_fn: Callable[[RAGGraphState, bool], dict[str, Any]],
    judge_fn: Callable[[RAGGraphState], dict[str, Any]] | None = None,
    gold_spans_by_id: dict[str, dict[str, Any]] | None = None,
    chunk_lookup: dict[str, dict[str, Any]] | None = None,
) -> Any:
    """Constructs and compiles the Stage 2 LangGraph StateGraph.

    Nodes:
      1. retrieve
      2. generate
      3. verify_citations
      4. judge_faithfulness
      5. route
    Conditional edges:
      - After verify_citations:
        If condition == "R3" and not verification["passed"] and not r3_retried and error is None:
          route back to `generate` (1-time retry with failure feedback).
        Else:
          proceed to `judge_faithfulness`.
    """
    gold_spans_map = gold_spans_by_id or {}
    chunks_map = chunk_lookup or {}

    def retrieve_node(state: RAGGraphState) -> dict[str, Any]:
        raw_q = state.get("query", "")
        masked_q = str(mask_sensitive_data(raw_q))
        cond = state.get("condition", "R2")
        method = state.get("retrieval_method", "hybrid")
        qid = state.get("qid", "")

        if cond == "R0" or method == "none":
            return {
                "masked_query": masked_q,
                "top_k": 0,
                "retrieved_chunks": [],
            }
        top_k = 3 if cond == "R1" else int(state.get("top_k", 5))
        chunks = retriever_fn(qid, method, top_k)
        return {
            "masked_query": masked_q,
            "top_k": top_k,
            "retrieved_chunks": chunks[:top_k],
        }

    def generate_node(state: RAGGraphState) -> dict[str, Any]:
        cond = state.get("condition", "R2")
        retrieved_chunks = state.get("retrieved_chunks", [])

        # R1 extractive baseline: no LLM call
        if cond == "R1":
            extractive_parsed = format_extractive_r1_answer(retrieved_chunks)
            return {
                "raw_response": json.dumps(extractive_parsed, ensure_ascii=False),
                "parsed_response": extractive_parsed,
                "parse_error": None,
                "parse_retries": 0,
                "initial_parse_failed": False,
                "llm_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "latency_ms": 0.0,
                "cost_usd": 0.0,
                "ratelimit_headers": {},
                "error": None,
            }

        is_r3_retry = bool(state.get("verification") and not state["verification"].get("passed", True))
        gen_out = generator_fn(state, is_r3_retry)

        prev_calls = int(state.get("llm_calls", 0))
        prev_in = int(state.get("input_tokens", 0))
        prev_out = int(state.get("output_tokens", 0))
        prev_reas = int(state.get("reasoning_tokens", 0))
        prev_tot = int(state.get("total_tokens", 0))
        prev_lat = float(state.get("latency_ms", 0.0))
        prev_cost = float(state.get("cost_usd", 0.0))

        update_dict: dict[str, Any] = {
            "raw_response": gen_out.get("raw_response", ""),
            "parsed_response": gen_out.get("parsed_response"),
            "parse_error": gen_out.get("parse_error"),
            "parse_retries": int(state.get("parse_retries", 0)) + int(gen_out.get("parse_retries", 0)),
            "initial_parse_failed": bool(state.get("initial_parse_failed", False) or gen_out.get("initial_parse_failed", False)),
            "llm_calls": prev_calls + int(gen_out.get("llm_calls", 0)),
            "input_tokens": prev_in + int(gen_out.get("input_tokens", 0)),
            "output_tokens": prev_out + int(gen_out.get("output_tokens", 0)),
            "reasoning_tokens": prev_reas + int(gen_out.get("reasoning_tokens", 0)),
            "total_tokens": prev_tot + int(gen_out.get("total_tokens", 0)),
            "latency_ms": round(prev_lat + float(gen_out.get("latency_ms", 0.0)), 2),
            "cost_usd": prev_cost + float(gen_out.get("cost_usd", 0.0)),
            "ratelimit_headers": gen_out.get("ratelimit_headers", state.get("ratelimit_headers", {})),
            "error": gen_out.get("error"),
        }
        if is_r3_retry:
            update_dict["r3_retried"] = True
            update_dict["r3_initial_parsed"] = state.get("parsed_response")
            update_dict["r3_initial_verification"] = state.get("verification")
        else:
            update_dict["r3_retried"] = False

        return update_dict

    def verify_citations_node(state: RAGGraphState) -> dict[str, Any]:
        parsed = state.get("parsed_response")
        retrieved_chunks = state.get("retrieved_chunks", [])
        ver = verify_citations_and_references(
            parsed=parsed,
            retrieved_chunks=retrieved_chunks,
        )
        return {"verification": ver}

    def should_retry_r3(state: RAGGraphState) -> Literal["generate", "judge_faithfulness"]:
        cond = state.get("condition", "R2")
        ver = state.get("verification", {})
        already_retried = bool(state.get("r3_retried", False))
        has_error = bool(state.get("error"))
        if cond == "R3" and not ver.get("passed", False) and not already_retried and not has_error:
            return "generate"
        return "judge_faithfulness"

    def judge_faithfulness_node(state: RAGGraphState) -> dict[str, Any]:
        if not state.get("judge_enabled", False) or judge_fn is None:
            return {
                "judge_result": {
                    "verdict": "미판정",
                    "reason": "judge_disabled_in_stage",
                    "latency_ms": 0.0,
                    "cost_usd": 0.0,
                }
            }
        j_res = judge_fn(state)
        return {"judge_result": j_res}

    def route_node(state: RAGGraphState) -> dict[str, Any]:
        parsed = state.get("parsed_response")
        retrieved_chunks = state.get("retrieved_chunks", [])
        gold_ids = state.get("gold_ids", [])
        gold_chunks = [chunks_map[gid] for gid in gold_ids if gid in chunks_map]

        metrics = evaluate_single_rag_output(
            parsed=parsed,
            retrieved_chunks=retrieved_chunks,
            gold_ids=gold_ids,
            gold_spans=gold_spans_map,  # type: ignore[arg-type]
            gold_chunks=gold_chunks,
            chunk_lookup=chunks_map,
        )
        return {"metrics": metrics}

    builder = StateGraph(RAGGraphState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("verify_citations", verify_citations_node)
    builder.add_node("judge_faithfulness", judge_faithfulness_node)
    builder.add_node("route", route_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "verify_citations")
    builder.add_conditional_edges(
        "verify_citations",
        should_retry_r3,
        {
            "generate": "generate",
            "judge_faithfulness": "judge_faithfulness",
        },
    )
    builder.add_edge("judge_faithfulness", "route")
    builder.add_edge("route", END)

    return builder.compile()


def make_experiment_langgraph_config(run_id: str, qid: str, enable_langfuse_callback: bool = False) -> dict[str, Any]:
    """Reuses app.observability.build_langgraph_config with session_id = run_id."""
    session_id = f"{run_id}"
    if enable_langfuse_callback:
        cfg = build_langgraph_config(analysis_id=session_id)
    else:
        cfg = {"configurable": {"thread_id": f"{session_id}:{qid}"}}
    cfg.setdefault("metadata", {})["langfuse_session_id"] = session_id
    cfg["metadata"]["qid"] = qid
    return cfg
