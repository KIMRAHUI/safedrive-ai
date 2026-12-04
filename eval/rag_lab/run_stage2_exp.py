"""Stage 2 Experiment Runner: executes Stage 2-A, Stage 2-B, and Stage 2-C sequentially."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.rag_lab.rag_graph import (
    RAGGraphState,
    build_rag_langgraph,
    make_experiment_langgraph_config,
)
from eval.rag_lab.rag_metrics import compute_paired_win_loss_tie
from eval.rag_lab.stage2_runner import (
    CACHE_DIR,
    DATA_DIR,
    CorpusAndRetrievalStore,
    QuotaOrModelStopError,
    Stage2ModelManager,
    load_env_safely,
    run_condition_experiment,
    save_per_query_csv,
    save_summary_csv,
    summarize_experiment_rows,
)


def run_stage_2a(store: CorpusAndRetrievalStore, manager: Stage2ModelManager) -> dict[str, Any]:
    print("=== [Stage 2-A] Retrieval Combination Choice (v2 40 queries, R2, Gemini Draft Model) ===")
    res_hybrid = run_condition_experiment(
        store=store,
        manager=manager,
        condition="R2",
        retrieval_method="hybrid",
        model_key="gemini_draft",
        queries=store.queries_v2,
        run_id="stage2_R2_hybrid_gemini_draft_v2_20261114",
        cache_name="stage2_gen_R2_hybrid_gemini_draft_v2",
    )
    save_per_query_csv(
        res_hybrid["rows"],
        DATA_DIR / "stage2a_per_query_R2_hybrid_gemini_draft.csv",
    )

    res_vector = run_condition_experiment(
        store=store,
        manager=manager,
        condition="R2",
        retrieval_method="vector",
        model_key="gemini_draft",
        queries=store.queries_v2,
        run_id="stage2_R2_vector_gemini_draft_v2_20261114",
        cache_name="stage2_gen_R2_vector_gemini_draft_v2",
    )
    save_per_query_csv(
        res_vector["rows"],
        DATA_DIR / "stage2a_per_query_R2_vector_gemini_draft.csv",
    )

    s_hyb = res_hybrid["summary"]
    s_vec = res_vector["summary"]

    # Decision rule (Section 4: 2-A):
    # Compare decision metrics: citation_validity, citation_recall, article_match_rate, abstain_rate.
    # Better one is fixed for Stage 2-B/2-C; if tied, use current service default (hybrid).
    tuple_hyb = (
        round(float(s_hyb.get("citation_recall", 0.0)), 4),
        round(float(s_hyb.get("citation_validity", 0.0)), 4),
        round(float(s_hyb.get("article_match_rate", 0.0)), 4),
    )
    tuple_vec = (
        round(float(s_vec.get("citation_recall", 0.0)), 4),
        round(float(s_vec.get("citation_validity", 0.0)), 4),
        round(float(s_vec.get("article_match_rate", 0.0)), 4),
    )
    if tuple_vec > tuple_hyb:
        selected_method = "vector"
        selection_reason = (
            f"C0+E0 vector가 결정 지표(citation_recall={s_vec['citation_recall']:.4f} vs {s_hyb['citation_recall']:.4f}, "
            f"citation_validity={s_vec['citation_validity']:.4f} vs {s_hyb['citation_validity']:.4f}, "
            f"article_match_rate={s_vec['article_match_rate']:.4f} vs {s_hyb['article_match_rate']:.4f})에서 우위여서 vector로 고정."
        )
    elif tuple_hyb > tuple_vec:
        selected_method = "hybrid"
        selection_reason = (
            f"C0+E0 hybrid가 결정 지표(citation_recall={s_hyb['citation_recall']:.4f} vs {s_vec['citation_recall']:.4f}, "
            f"citation_validity={s_hyb['citation_validity']:.4f} vs {s_vec['citation_validity']:.4f}, "
            f"article_match_rate={s_hyb['article_match_rate']:.4f} vs {s_vec['article_match_rate']:.4f})에서 우위여서 hybrid로 고정."
        )
    else:
        selected_method = "hybrid"
        selection_reason = "두 조합의 결정 지표가 동률이므로 규칙에 따라 현행 서비스 조합(hybrid)으로 고정."

    paired_recall = compute_paired_win_loss_tie(
        res_hybrid["rows"], res_vector["rows"], metric_key="citation_recall"
    )
    paired_validity = compute_paired_win_loss_tie(
        res_hybrid["rows"], res_vector["rows"], metric_key="citation_validity"
    )
    paired_article = compute_paired_win_loss_tie(
        res_hybrid["rows"], res_vector["rows"], metric_key="article_match_rate"
    )

    save_summary_csv([s_hyb, s_vec], DATA_DIR / "stage2a_summary_metrics.csv")

    details = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "new_embedding_calls": store.new_embedding_calls,
        "gemini_calls_used_total": manager.gemini_calls_used,
        "selected_retrieval_method": selected_method,
        "selection_reason": selection_reason,
        "summaries": {"hybrid": s_hyb, "vector": s_vec},
        "paired_comparisons_hybrid_vs_vector": {
            "citation_recall": paired_recall,
            "citation_validity": paired_validity,
            "article_match_rate": paired_article,
        },
    }
    (DATA_DIR / "stage2a_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))
    return details


def run_stage_2b(store: CorpusAndRetrievalStore, manager: Stage2ModelManager) -> dict[str, Any]:
    stage2a_path = DATA_DIR / "stage2a_details.json"
    if not stage2a_path.exists():
        raise RuntimeError("Stage 2-A must be completed before Stage 2-B.")
    stage2a = json.loads(stage2a_path.read_text(encoding="utf-8"))
    method = stage2a["selected_retrieval_method"]

    print(f"=== [Stage 2-B] Generation Model Comparison (v2 40 queries, R2, method={method}) ===")
    model_order = [
        "gemini_draft",
        "groq_gpt_oss_120b",
        "groq_llama_3_3_70b",
        "exaone_k_v2_5",
        "ollama_qwen3_4b",
    ]
    summaries: list[dict[str, Any]] = []
    rows_by_model: dict[str, list[dict[str, Any]]] = {}

    for mk in model_order:
        print(f"\n--- [Stage 2-B] Running model: {mk} (method={method}) ---")
        res = run_condition_experiment(
            store=store,
            manager=manager,
            condition="R2",
            retrieval_method=method,
            model_key=mk,
            queries=store.queries_v2,
            run_id=f"stage2_R2_{method}_{mk}_v2_20261114",
            cache_name=f"stage2_gen_R2_{method}_{mk}_v2",
        )
        summaries.append(res["summary"])
        rows_by_model[mk] = res["rows"]
        if res["rows"]:
            save_per_query_csv(
                res["rows"],
                DATA_DIR / f"stage2b_per_query_R2_{method}_{mk}.csv",
            )
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))

    # Select top 2 completed models (completed_n == 40) by (citation_validity, citation_recall, article_match_rate)
    completed_summaries = [s for s in summaries if int(s.get("completed_n", 0)) == len(store.queries_v2)]
    completed_summaries.sort(
        key=lambda s: (
            round(float(s.get("citation_validity", 0.0)), 4),
            round(float(s.get("citation_recall", 0.0)), 4),
            round(float(s.get("article_match_rate", 0.0)), 4),
        ),
        reverse=True,
    )
    top2_models = [s["model_key"] for s in completed_summaries[:2]]
    top1_model = top2_models[0] if top2_models else None

    paired_vs_top1: dict[str, Any] = {}
    if top1_model and top1_model in rows_by_model:
        for mk, m_rows in rows_by_model.items():
            if mk != top1_model and len(m_rows) == len(store.queries_v2):
                paired_vs_top1[f"{top1_model}_vs_{mk}"] = {
                    "citation_recall": compute_paired_win_loss_tie(
                        rows_by_model[top1_model], m_rows, metric_key="citation_recall"
                    ),
                    "citation_validity": compute_paired_win_loss_tie(
                        rows_by_model[top1_model], m_rows, metric_key="citation_validity"
                    ),
                    "article_match_rate": compute_paired_win_loss_tie(
                        rows_by_model[top1_model], m_rows, metric_key="article_match_rate"
                    ),
                }

    save_summary_csv(summaries, DATA_DIR / "stage2b_summary_metrics.csv")

    details = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "selected_retrieval_method": method,
        "new_embedding_calls": store.new_embedding_calls,
        "gemini_calls_used_total": manager.gemini_calls_used,
        "top2_models": top2_models,
        "top1_model": top1_model,
        "summaries": summaries,
        "paired_comparisons": paired_vs_top1,
        "groq_ratelimit_logs_count": len(manager.groq_ratelimit_logs),
        "groq_ratelimit_sample": manager.groq_ratelimit_logs[-5:] if manager.groq_ratelimit_logs else [],
        "exaone_probe_logs": manager.exaone_probe_logs,
    }
    (DATA_DIR / "stage2b_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "stage2_groq_ratelimit_logs.json").write_text(
        json.dumps(manager.groq_ratelimit_logs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== [Stage 2-B] Summary ===")
    print(json.dumps({k: v for k, v in details.items() if k != "summaries"}, ensure_ascii=False, indent=2))
    return details


def run_r3_with_turn1_reuse(
    *,
    store: CorpusAndRetrievalStore,
    manager: Stage2ModelManager,
    retrieval_method: str,
    model_key: str,
    queries: list[dict[str, Any]],
    run_id: str,
    r2_cache_name: str,
    r3_cache_name: str,
) -> dict[str, Any]:
    """Runs R3 (RAG + 1-time citation verification retry) via LangGraph, reusing R2 turn-1 output on matching qids."""
    r2_cache_path = CACHE_DIR / f"{r2_cache_name}.jsonl"
    r2_turn1_by_qid: dict[str, dict[str, Any]] = {}
    if r2_cache_path.exists():
        for line in r2_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("qid"):
                    r2_turn1_by_qid[str(obj["qid"])] = obj

    r3_cache_path = CACHE_DIR / f"{r3_cache_name}.jsonl"
    cached_r3_by_qid: dict[str, dict[str, Any]] = {}
    if r3_cache_path.exists():
        for line in r3_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("qid") and not obj.get("stopped_error"):
                    cached_r3_by_qid[str(obj["qid"])] = obj

    base_gen_fn = manager.make_generator_fn(model_key)

    def r3_generator_fn(state: RAGGraphState, is_r3_retry: bool) -> dict[str, Any]:
        qid = str(state.get("qid", ""))
        if not is_r3_retry and qid in r2_turn1_by_qid:
            r2_row = r2_turn1_by_qid[qid]
            raw_resp = r2_row.get("raw_response", "")
            if r2_row.get("parse_error") is None:
                parsed = {
                    "answer": r2_row.get("answer", ""),
                    "citations": r2_row.get("citations", []),
                    "abstain": bool(r2_row.get("abstain", False)),
                }
                parse_err = None
            else:
                parsed = None
                parse_err = r2_row.get("parse_error")
            return {
                "raw_response": raw_resp,
                "parsed_response": parsed,
                "parse_error": parse_err,
                "parse_retries": int(r2_row.get("parse_retries", 0)),
                "initial_parse_failed": bool(r2_row.get("initial_parse_failed", False)),
                "llm_calls": int(r2_row.get("llm_calls", 1)),
                "input_tokens": int(r2_row.get("input_tokens", 0)),
                "output_tokens": int(r2_row.get("output_tokens", 0)),
                "reasoning_tokens": int(r2_row.get("reasoning_tokens", 0)),
                "total_tokens": int(r2_row.get("total_tokens", 0)),
                "latency_ms": float(r2_row.get("latency_ms", 0.0)),
                "cost_usd": float(r2_row.get("cost_usd", 0.0)),
                "ratelimit_headers": r2_row.get("ratelimit_headers", {}),
                "error": None,
            }
        return base_gen_fn(state, is_r3_retry)

    graph = build_rag_langgraph(
        retriever_fn=store.retrieve,
        generator_fn=r3_generator_fn,
        judge_fn=None,
        gold_spans_by_id=store.gold_spans_by_id,
        chunk_lookup=store.chunk_lookup,
    )

    rows: list[dict[str, Any]] = []
    stopped_error: str | None = None
    start_ts = datetime.now(timezone.utc).isoformat()

    with r3_cache_path.open("a", encoding="utf-8") as cache_f:
        for q_row in queries:
            qid = str(q_row["qid"])
            if qid in cached_r3_by_qid:
                rows.append(cached_r3_by_qid[qid])
                continue

            init_state: RAGGraphState = {
                "run_id": run_id,
                "condition": "R3",
                "retrieval_method": retrieval_method,  # type: ignore[typeddict-item]
                "model_key": model_key,
                "dataset": str(q_row.get("dataset", "v2")),
                "qid": qid,
                "category": str(q_row.get("category", "")),
                "style": str(q_row.get("style", "")),
                "query": str(q_row["query"]),
                "gold_ids": list(q_row.get("gold_ids", [])),
                "top_k": 5,
                "judge_enabled": False,
            }
            lg_cfg = make_experiment_langgraph_config(run_id=run_id, qid=qid, enable_langfuse_callback=False)
            try:
                final_state = graph.invoke(init_state, config=lg_cfg)
            except QuotaOrModelStopError as stop_exc:
                stopped_error = str(stop_exc)
                break
            except Exception as exc:
                stopped_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                break

            parsed = final_state.get("parsed_response") or {}
            metrics = final_state.get("metrics") or {}
            ver = final_state.get("verification") or {}

            record = {
                "run_id": run_id,
                "condition": "R3",
                "retrieval_method": retrieval_method,
                "model_key": model_key,
                "dataset": init_state["dataset"],
                "qid": qid,
                "category": init_state["category"],
                "style": init_state["style"],
                "query": init_state["query"],
                "masked_query": final_state.get("masked_query", init_state["query"]),
                "gold_ids": init_state["gold_ids"],
                "retrieved_chunk_ids": [
                    str(ch.get("chunk_id")) for ch in final_state.get("retrieved_chunks", [])
                ],
                "retrieved_chunks": [
                    {
                        "chunk_id": str(ch.get("chunk_id")),
                        "content": str(ch.get("content", "")),
                    }
                    for ch in final_state.get("retrieved_chunks", [])
                ],
                "raw_response": final_state.get("raw_response", ""),
                "answer": parsed.get("answer", ""),
                "citations": parsed.get("citations", []),
                "abstain": bool(parsed.get("abstain", False)),
                "parse_error": final_state.get("parse_error"),
                "initial_parse_failed": bool(final_state.get("initial_parse_failed", False)),
                "parse_retries": int(final_state.get("parse_retries", 0)),
                "r3_retried": bool(final_state.get("r3_retried", False)),
                "r3_initial_parsed": final_state.get("r3_initial_parsed"),
                "r3_initial_verification": final_state.get("r3_initial_verification"),
                "verification_passed": bool(ver.get("passed", False)),
                "verification_failure_reasons": ver.get("failure_reasons", []),
                "llm_calls": int(final_state.get("llm_calls", 0)),
                "input_tokens": int(final_state.get("input_tokens", 0)),
                "output_tokens": int(final_state.get("output_tokens", 0)),
                "reasoning_tokens": int(final_state.get("reasoning_tokens", 0)),
                "total_tokens": int(final_state.get("total_tokens", 0)),
                "latency_ms": float(final_state.get("latency_ms", 0.0)),
                "cost_usd": float(final_state.get("cost_usd", 0.0)),
                "ratelimit_headers": final_state.get("ratelimit_headers", {}),
                "judge_verdict": "미판정",
                "judge_confidence": None,
                "judge_probabilities": {},
                "judge_reason": "pending_jev",
                **metrics,
            }
            cache_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache_f.flush()
            rows.append(record)

    summary = summarize_experiment_rows(
        rows=rows,
        condition="R3",
        retrieval_method=retrieval_method,
        model_meta=manager.get_model_metadata(model_key),
        target_n=len(queries),
        stopped_error=stopped_error,
        timestamp=start_ts,
    )
    return {
        "summary": summary,
        "rows": rows,
        "cache_path": str(r3_cache_path),
    }


def run_stage_2c(store: CorpusAndRetrievalStore, manager: Stage2ModelManager) -> dict[str, Any]:
    stage2b_path = DATA_DIR / "stage2b_details.json"
    if not stage2b_path.exists():
        raise RuntimeError("Stage 2-B must be completed before Stage 2-C.")
    stage2b = json.loads(stage2b_path.read_text(encoding="utf-8"))
    method = stage2b["selected_retrieval_method"]
    top2_models: list[str] = stage2b["top2_models"]
    top1_model: str = stage2b["top1_model"]

    print(f"=== [Stage 2-C] Expansion (top2={top2_models}, top1={top1_model}, method={method}) ===")
    summaries: list[dict[str, Any]] = []

    # 1. R1 Extractive Top-3 on v2 (40 queries, 0 LLM calls)
    print("\n--- [Stage 2-C] Running R1 Extractive Top-3 on v2 (40 queries, 0 LLM calls) ---")
    res_r1 = run_condition_experiment(
        store=store,
        manager=manager,
        condition="R1",
        retrieval_method=method,
        model_key="extractive_r1",
        queries=store.queries_v2,
        run_id=f"stage2_R1_{method}_extractive_v2_20261114",
        cache_name=f"stage2_gen_R1_{method}_extractive_v2",
    )
    summaries.append(res_r1["summary"])
    save_per_query_csv(res_r1["rows"], DATA_DIR / f"stage2c_per_query_R1_{method}_extractive_v2.csv")
    print(json.dumps(res_r1["summary"], ensure_ascii=False, indent=2))

    # 2. For Top-2 models: R0 (v2 40 queries) and R2 on v3 (100 queries) + combined 140 queries
    for mk in top2_models:
        print(f"\n--- [Stage 2-C] Running R0 Closed-Book on v2 (40 queries) for {mk} ---")
        res_r0 = run_condition_experiment(
            store=store,
            manager=manager,
            condition="R0",
            retrieval_method="none",
            model_key=mk,
            queries=store.queries_v2,
            run_id=f"stage2_R0_none_{mk}_v2_20261114",
            cache_name=f"stage2_gen_R0_none_{mk}_v2",
        )
        summaries.append(res_r0["summary"])
        if res_r0["rows"]:
            save_per_query_csv(res_r0["rows"], DATA_DIR / f"stage2c_per_query_R0_none_{mk}_v2.csv")
        print(json.dumps(res_r0["summary"], ensure_ascii=False, indent=2))

        print(f"\n--- [Stage 2-C] Running R2 on v3 (100 queries) & combining 140 queries for {mk} ---")
        res_v3 = run_condition_experiment(
            store=store,
            manager=manager,
            condition="R2",
            retrieval_method=method,
            model_key=mk,
            queries=store.queries_v3,
            run_id=f"stage2_R2_{method}_{mk}_v3_20261114",
            cache_name=f"stage2_gen_R2_{method}_{mk}_v3",
        )
        summaries.append(res_v3["summary"])
        if res_v3["rows"]:
            save_per_query_csv(res_v3["rows"], DATA_DIR / f"stage2c_per_query_R2_{method}_{mk}_v3.csv")

        # Load v2 rows from cache to form the full 140-query dataset
        v2_cache_path = CACHE_DIR / f"stage2_gen_R2_{method}_{mk}_v2.jsonl"
        v2_rows = [
            json.loads(line)
            for line in v2_cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        all_140_rows = v2_rows + res_v3["rows"]
        s_140 = summarize_experiment_rows(
            rows=all_140_rows,
            condition="R2",
            retrieval_method=method,
            model_meta=manager.get_model_metadata(mk),
            target_n=140,
            stopped_error=res_v3["summary"].get("stopped_error"),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        summaries.append(s_140)
        save_per_query_csv(all_140_rows, DATA_DIR / f"stage2c_per_query_R2_{method}_{mk}_all140.csv")
        print(json.dumps(s_140, ensure_ascii=False, indent=2))

    # 3. For Top-1 model: R3 (RAG + 1-time citation verification retry) on v2 (40 queries)
    if top1_model:
        print(f"\n--- [Stage 2-C] Running R3 (RAG + Verification Retry) on v2 (40 queries) for {top1_model} ---")
        res_r3 = run_r3_with_turn1_reuse(
            store=store,
            manager=manager,
            retrieval_method=method,
            model_key=top1_model,
            queries=store.queries_v2,
            run_id=f"stage2_R3_{method}_{top1_model}_v2_20261114",
            r2_cache_name=f"stage2_gen_R2_{method}_{top1_model}_v2",
            r3_cache_name=f"stage2_gen_R3_{method}_{top1_model}_v2",
        )
        summaries.append(res_r3["summary"])
        save_per_query_csv(res_r3["rows"], DATA_DIR / f"stage2c_per_query_R3_{method}_{top1_model}_v2.csv")
        print(json.dumps(res_r3["summary"], ensure_ascii=False, indent=2))

    save_summary_csv(summaries, DATA_DIR / "stage2c_summary_metrics.csv")
    details = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "selected_retrieval_method": method,
        "top2_models": top2_models,
        "top1_model": top1_model,
        "new_embedding_calls": store.new_embedding_calls,
        "gemini_calls_used_total": manager.gemini_calls_used,
        "summaries": summaries,
    }
    (DATA_DIR / "stage2c_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if manager.groq_ratelimit_logs:
        existing_logs: list[dict[str, Any]] = []
        rl_path = DATA_DIR / "stage2_groq_ratelimit_logs.json"
        if rl_path.exists():
            try:
                existing_logs = json.loads(rl_path.read_text(encoding="utf-8"))
            except Exception:
                existing_logs = []
        rl_path.write_text(
            json.dumps(existing_logs + manager.groq_ratelimit_logs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return details


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["2a", "2b", "2c", "all"], default="2a")
    args = parser.parse_args()

    env_map = load_env_safely()
    store = CorpusAndRetrievalStore.load()
    manager = Stage2ModelManager(env_map=env_map)

    if args.stage in ("2a", "all"):
        run_stage_2a(store, manager)
    if args.stage in ("2b", "all"):
        run_stage_2b(store, manager)
    if args.stage in ("2c", "all"):
        run_stage_2c(store, manager)


if __name__ == "__main__":
    main()
