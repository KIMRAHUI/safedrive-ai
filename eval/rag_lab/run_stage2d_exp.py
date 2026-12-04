"""Stage 2-D experiment runner:
1. Measurement A: Abstention accuracy on `law_queries_v3_abstain.jsonl` (20 queries, C0+E0 hybrid Top-5, R2, temp=0)
   for `gemini_draft` and `groq_gpt_oss_120b`, plus over-abstention rate from Stage 2-C 140-query CSVs.
2. Measurement B: Groq alternative models (`openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) on `v2` (40 queries, C0+E0 hybrid Top-5, R2, temp=0)
   plus paired win/loss/tie on `citation_recall` against 2-B `gemini_draft` and `groq_gpt_oss_120b`.
3. JEV faithfulness judge on `qwen/qwen3.8-27b` (up to remaining 40 calls of `BudgetGuard` 200-call cap).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.rag_lab.budget_guard import BudgetExceededError, BudgetGuard
from eval.rag_lab.rag_metrics import (
    compute_abstention_metrics,
    compute_paired_win_loss_tie,
    evaluate_single_rag_output,
    extract_text_from_lc_content,
    parse_rag_json_response,
)
from eval.rag_lab.run_jev_judge import JEV_CACHE_PATH, build_jev_payload, validate_jev_response_schema
from eval.rag_lab.stage2_runner import (
    CACHE_DIR,
    DATA_DIR,
    CorpusAndRetrievalStore,
    QuotaOrModelStopError,
    Stage2ModelManager,
    extract_lc_usage,
    format_context_chunks,
    load_env_safely,
    make_header_capturing_client,
)

ABSTAIN_CACHE_PATH = CACHE_DIR / "stage2d_abstain_responses.jsonl"
ALT_CACHE_PATH = CACHE_DIR / "stage2d_groq_alt_responses.jsonl"


def load_jsonl_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = f"{rec.get('model_key')}::{rec.get('qid')}"
        cache[key] = rec
    return cache


def append_jsonl_cache(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_dict_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def summarize_stage2d_rows(
    *,
    model_key: str,
    model_id: str,
    rows: list[dict[str, Any]],
    status: str,
    stop_reason: str,
    new_llm_calls: int,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "model_key": model_key,
            "model_id": model_id,
            "completed_n": 0,
            "status": status,
            "stop_reason": stop_reason,
            "citation_validity": 0.0,
            "citation_validity_strict_active": 0.0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "grounded_citation_recall": 0.0,
            "article_match_rate": 0.0,
            "article_gold_match_rate": 0.0,
            "abstain_rate": 0.0,
            "initial_parse_fail_rate": 0.0,
            "final_parse_fail_rate": 0.0,
            "hallucinated_citation_total": 0,
            "hallucinated_article_total": 0,
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "new_llm_calls": new_llm_calls,
        }

    def _mean(k: str) -> float:
        return round(sum(float(r.get(k, 0.0)) for r in rows) / n, 4)

    lats = sorted(float(r.get("latency_ms", 0.0)) for r in rows)
    p95_idx = min(len(lats) - 1, int(0.95 * len(lats)))
    return {
        "model_key": model_key,
        "model_id": model_id,
        "completed_n": n,
        "status": status,
        "stop_reason": stop_reason,
        "citation_validity": _mean("citation_validity"),
        "citation_validity_strict_active": _mean("citation_validity_strict_active"),
        "citation_precision": _mean("citation_precision"),
        "citation_recall": _mean("citation_recall"),
        "grounded_citation_recall": _mean("grounded_citation_recall"),
        "article_match_rate": _mean("article_match_rate"),
        "article_gold_match_rate": _mean("article_gold_match_rate"),
        "abstain_rate": _mean("abstain"),
        "initial_parse_fail_rate": _mean("initial_parse_fail"),
        "final_parse_fail_rate": _mean("final_parse_fail"),
        "hallucinated_citation_total": sum(int(r.get("hallucinated_citation_count", 0)) for r in rows),
        "hallucinated_article_total": sum(int(r.get("hallucinated_article_count", 0)) for r in rows),
        "mean_latency_ms": round(sum(lats) / n, 2),
        "p95_latency_ms": round(lats[p95_idx], 2),
        "llm_calls": sum(int(r.get("llm_calls", 0)) for r in rows),
        "input_tokens": sum(int(r.get("input_tokens", 0)) for r in rows),
        "output_tokens": sum(int(r.get("output_tokens", 0)) for r in rows),
        "reasoning_tokens": sum(int(r.get("reasoning_tokens", 0)) for r in rows),
        "total_tokens": sum(int(r.get("total_tokens", 0)) for r in rows),
        "new_llm_calls": new_llm_calls,
    }


def invoke_groq_model(
    *,
    env_map: dict[str, str],
    groq_model: str,
    max_tokens: int,
    extra_kwargs: dict[str, Any],
    messages: list[Any],
    qid: str,
    ratelimit_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(4):
        headers_captured: list[dict[str, str]] = []
        t_call = time.perf_counter()
        try:
            with make_header_capturing_client(headers_captured) as hclient:
                llm = ChatGroq(
                    model=groq_model,
                    api_key=env_map.get("GROQ_API_KEY"),
                    temperature=0.0,
                    max_tokens=max_tokens,
                    max_retries=0,
                    http_client=hclient,
                    **extra_kwargs,
                )
                resp = llm.invoke(messages)
            lat_ms = round((time.perf_counter() - t_call) * 1000.0, 2)
            hdr = headers_captured[-1] if headers_captured else {}
            ratelimit_logs.append({"model": groq_model, "qid": qid, "attempt": attempt + 1, "headers": hdr})
            raw_text = extract_text_from_lc_content(resp.content)
            usage = extract_lc_usage(resp)
            rem_tok_str = hdr.get("x-ratelimit-remaining-tokens")
            if rem_tok_str is not None:
                try:
                    if int(rem_tok_str) < 2200:
                        time.sleep(9.0)
                except ValueError:
                    pass
            return {
                "raw_text": raw_text,
                "latency_ms": lat_ms,
                "usage": usage,
                "headers": hdr,
            }
        except Exception as exc:
            hdr = headers_captured[-1] if headers_captured else {}
            ratelimit_logs.append(
                {
                    "model": groq_model,
                    "qid": qid,
                    "attempt": attempt + 1,
                    "headers": hdr,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                }
            )
            err_str = str(exc)
            if hdr.get("status_code") == "404" or "Error code: 404" in err_str or "model_not_found" in err_str:
                raise QuotaOrModelStopError(f"Groq {groq_model} returned 404: {err_str[:250]}") from exc
            if "429" in err_str or hdr.get("status_code") == "429":
                last_exc = exc
                if attempt < 3:
                    backoff_sec = 10.0 * (2**attempt)
                    print(f"[Groq 429] {groq_model} {qid} attempt={attempt+1}; sleeping {backoff_sec:.0f}s...", flush=True)
                    time.sleep(backoff_sec)
                    continue
                raise QuotaOrModelStopError(f"Groq {groq_model} 429 exceeded after 3 retries: {err_str[:250]}") from exc
            raise
    raise QuotaOrModelStopError(f"Groq {groq_model} failed: {last_exc}")


def run_single_r2_query(
    *,
    model_key: str,
    query_obj: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
    sys_prompt: str,
    model_mgr: Stage2ModelManager,
    env_map: dict[str, str],
    ratelimit_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    qid = str(query_obj["qid"])
    ctx_str = format_context_chunks(retrieved_chunks, k=len(retrieved_chunks))
    base_user_msg = f"[질의]\n{query_obj['query']}\n\n[검색된 법령 컨텍스트 (Top-{len(retrieved_chunks)})]\n{ctx_str}"

    def _call(msgs: list[Any]) -> dict[str, Any]:
        if model_key in ("gemini_draft", "groq_gpt_oss_120b"):
            return model_mgr._invoke_once(model_key, msgs, qid=qid)
        if model_key == "groq_gpt_oss_20b":
            return invoke_groq_model(
                env_map=env_map,
                groq_model="openai/gpt-oss-20b",
                max_tokens=1024,
                extra_kwargs={"reasoning_effort": "low"},
                messages=msgs,
                qid=qid,
                ratelimit_logs=ratelimit_logs,
            )
        if model_key == "groq_qwen3_8_27b":
            return invoke_groq_model(
                env_map=env_map,
                groq_model="qwen/qwen3.8-27b",
                max_tokens=512,
                extra_kwargs={},
                messages=msgs,
                qid=qid,
                ratelimit_logs=ratelimit_logs,
            )
        raise ValueError(f"Unknown model_key: {model_key}")

    msgs = [SystemMessage(content=sys_prompt), HumanMessage(content=base_user_msg)]
    res1 = _call(msgs)
    parsed1, err1 = parse_rag_json_response(res1["raw_text"])

    total_lat = res1["latency_ms"]
    in_tok = res1["usage"]["input_tokens"]
    out_tok = res1["usage"]["output_tokens"]
    reas_tok = res1["usage"]["reasoning_tokens"]
    tot_tok = res1["usage"]["total_tokens"]
    llm_calls = 1
    final_raw = res1["raw_text"]
    final_parsed = parsed1
    final_err = err1

    if err1 is not None:
        retry_user_msg = (
            f"{base_user_msg}\n\n[JSON 파싱 오류 재시도 안내]\n"
            f"직전 응답에서 JSON 파싱 오류({err1})가 발생했습니다. "
            f'마크다운 코드블록이나 설명 없이 오직 {{"answer": "...", "citations": [...], "abstain": false}} 형식의 순수 JSON만 출력하십시오.'
        )
        res2 = _call([SystemMessage(content=sys_prompt), HumanMessage(content=retry_user_msg)])
        llm_calls += 1
        total_lat = round(total_lat + res2["latency_ms"], 2)
        in_tok += res2["usage"]["input_tokens"]
        out_tok += res2["usage"]["output_tokens"]
        reas_tok += res2["usage"]["reasoning_tokens"]
        tot_tok += res2["usage"]["total_tokens"]
        final_raw = res2["raw_text"]
        final_parsed, final_err = parse_rag_json_response(final_raw)

    return {
        "model_key": model_key,
        "qid": qid,
        "query": query_obj["query"],
        "category": query_obj.get("category", ""),
        "raw_text": final_raw,
        "parsed": final_parsed,
        "initial_parse_err": err1,
        "final_parse_err": final_err,
        "llm_calls": llm_calls,
        "latency_ms": total_lat,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reas_tok,
        "total_tokens": tot_tok,
    }


def load_stage2c_over_abstention(model_key: str) -> dict[str, Any]:
    csv_path = DATA_DIR / f"stage2c_per_query_R2_hybrid_{model_key}_all140.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    abs_cnt = sum(
        1
        for r in rows
        if str(r.get("abstain", "")).strip().lower() in ("true", "1", "1.0")
    )
    return {
        "n_140": n,
        "over_abstain_count": abs_cnt,
        "over_abstain_rate": round(abs_cnt / n, 4) if n else 0.0,
    }


def run_measurement_a(
    *,
    store: CorpusAndRetrievalStore,
    model_mgr: Stage2ModelManager,
    env_map: dict[str, str],
    sys_prompt: str,
    ratelimit_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    print("\n=== Measurement A: Abstention Accuracy (20 queries, v3_abstain) ===", flush=True)
    ret_path = DATA_DIR / "retrieved_E0_hybrid_v3_abstain.jsonl"
    abstain_queries = [json.loads(l) for l in ret_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cache = load_jsonl_cache(ABSTAIN_CACHE_PATH)

    summary_rows: list[dict[str, Any]] = []
    non_abstain_cases: list[dict[str, Any]] = []

    for model_key in ("gemini_draft", "groq_gpt_oss_120b"):
        eval_rows: list[dict[str, Any]] = []
        status = "ok"
        stop_reason = None
        new_calls = 0

        for q_obj in abstain_queries:
            qid = str(q_obj["qid"])
            ckey = f"{model_key}::{qid}"
            raw_chunks = q_obj.get("retrieved", [])[:5]
            enriched_chunks = []
            for item in raw_chunks:
                cid = str(item.get("chunk_id", ""))
                base = dict(store.chunk_lookup.get(cid, {}))
                base.update(item)
                enriched_chunks.append(base)

            if ckey in cache:
                rec = cache[ckey]
            else:
                try:
                    rec = run_single_r2_query(
                        model_key=model_key,
                        query_obj=q_obj,
                        retrieved_chunks=enriched_chunks,
                        sys_prompt=sys_prompt,
                        model_mgr=model_mgr,
                        env_map=env_map,
                        ratelimit_logs=ratelimit_logs,
                    )
                    new_calls += rec["llm_calls"]
                    append_jsonl_cache(ABSTAIN_CACHE_PATH, rec)
                    cache[ckey] = rec
                except QuotaOrModelStopError as exc:
                    status = "stopped"
                    stop_reason = str(exc)
                    print(f"[Measure A STOP] {model_key} at {qid}: {stop_reason}", flush=True)
                    break

            parsed = rec["parsed"]
            ev = evaluate_single_rag_output(
                parsed=parsed,
                retrieved_chunks=enriched_chunks,
                gold_ids=[],
                gold_spans=store.gold_spans_by_id,
                gold_chunks=[],
                chunk_lookup=store.chunk_lookup,
            )
            parsed_safe = parsed or {"answer": "", "citations": [], "abstain": False}
            row = {
                "qid": qid,
                "category": q_obj.get("category", ""),
                "query": q_obj["query"],
                "abstain": bool(parsed_safe.get("abstain", False)),
                "answer": parsed_safe.get("answer", ""),
                "citations": "|".join(parsed_safe.get("citations", [])),
                "hallucinated_citation_count": ev["hallucinated_citation_count"],
                "latency_ms": rec["latency_ms"],
                "input_tokens": rec["input_tokens"],
                "output_tokens": rec["output_tokens"],
                "reasoning_tokens": rec["reasoning_tokens"],
                "total_tokens": rec["total_tokens"],
                "llm_calls": rec["llm_calls"],
            }
            eval_rows.append(row)

            if not row["abstain"]:
                cited_chunks = []
                for cid in parsed_safe.get("citations", []):
                    c_meta = store.chunk_lookup.get(cid, {})
                    cited_chunks.append({"chunk_id": cid, "content": c_meta.get("content", "(not in C0 lookup)")})
                non_abstain_cases.append(
                    {
                        "model_key": model_key,
                        "qid": qid,
                        "category": row["category"],
                        "query": row["query"],
                        "answer": row["answer"],
                        "citations": parsed_safe.get("citations", []),
                        "cited_chunks": cited_chunks,
                    }
                )

        write_dict_csv(DATA_DIR / f"stage2d_abstain_per_query_{model_key}.csv", eval_rows)
        metrics = compute_abstention_metrics(eval_rows)
        over = load_stage2c_over_abstention(model_key)
        summary_rows.append(
            {
                "model_key": model_key,
                "status": status,
                "stop_reason": stop_reason or "",
                "completed_n": metrics["count"],
                "abstention_accuracy": metrics["abstention_accuracy"],
                "abstain_count": metrics["abstain_count"],
                "non_abstain_count": metrics["non_abstain_count"],
                "over_abstain_rate_140": over["over_abstain_rate"],
                "over_abstain_count_140": over["over_abstain_count"],
                "hallucinated_citation_total": metrics["hallucinated_citation_total"],
                "mean_latency_ms": metrics["mean_latency_ms"],
                "input_tokens": metrics["input_tokens"],
                "output_tokens": metrics["output_tokens"],
                "reasoning_tokens": metrics["reasoning_tokens"],
                "total_tokens": metrics["total_tokens"],
                "new_llm_calls": new_calls,
            }
        )
        print(
            f"[Measure A] {model_key}: completed={metrics['count']}/20, abstain_acc={metrics['abstention_accuracy']}, "
            f"non_abstain={metrics['non_abstain_count']}, over_abstain_140={over['over_abstain_rate']}, "
            f"hall_cit={metrics['hallucinated_citation_total']}, tokens={metrics['total_tokens']}",
            flush=True,
        )

    write_dict_csv(DATA_DIR / "stage2d_abstain_summary.csv", summary_rows)
    (DATA_DIR / "stage2d_non_abstain_cases.json").write_text(
        json.dumps(non_abstain_cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"summary": summary_rows, "non_abstain_cases": non_abstain_cases}


def run_measurement_b(
    *,
    store: CorpusAndRetrievalStore,
    model_mgr: Stage2ModelManager,
    env_map: dict[str, str],
    sys_prompt: str,
    ratelimit_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    print("\n=== Measurement B: Groq Alternative Models (40 queries, v2) ===", flush=True)
    cache = load_jsonl_cache(ALT_CACHE_PATH)
    alt_models = [
        ("groq_gpt_oss_20b", "openai/gpt-oss-20b"),
        ("groq_qwen3_8_27b", "qwen/qwen3.8-27b"),
    ]

    alt_summaries: list[dict[str, Any]] = []
    alt_per_query: dict[str, list[dict[str, Any]]] = {}

    for model_key, model_id in alt_models:
        eval_rows: list[dict[str, Any]] = []
        status = "ok"
        stop_reason = ""
        new_calls = 0

        for q_obj in store.queries_v2:
            qid = str(q_obj["qid"])
            ckey = f"{model_key}::{qid}"
            chunks = store.retrieve(qid, "hybrid", 5)

            if ckey in cache:
                rec = cache[ckey]
            else:
                try:
                    rec = run_single_r2_query(
                        model_key=model_key,
                        query_obj=q_obj,
                        retrieved_chunks=chunks,
                        sys_prompt=sys_prompt,
                        model_mgr=model_mgr,
                        env_map=env_map,
                        ratelimit_logs=ratelimit_logs,
                    )
                    new_calls += rec["llm_calls"]
                    append_jsonl_cache(ALT_CACHE_PATH, rec)
                    cache[ckey] = rec
                    if model_key == "groq_qwen3_8_27b":
                        # Pacing for 1000 OTPM limit on qwen/qwen3.8-27b
                        time.sleep(9.0)
                except QuotaOrModelStopError as exc:
                    status = f"미완료({type(exc).__name__}: {str(exc)[:120]})"
                    stop_reason = str(exc)
                    print(f"[Measure B STOP] {model_key} at {qid}: {stop_reason}", flush=True)
                    break

            parsed = rec["parsed"]
            gold_ids = q_obj.get("gold_ids") or q_obj.get("gold") or []
            gold_chunks = [store.chunk_lookup[g] for g in gold_ids if g in store.chunk_lookup]
            ev = evaluate_single_rag_output(
                parsed=parsed,
                retrieved_chunks=chunks,
                gold_ids=gold_ids,
                gold_spans=store.gold_spans_by_id,
                gold_chunks=gold_chunks,
                chunk_lookup=store.chunk_lookup,
            )
            parsed_safe = parsed or {"answer": "", "citations": [], "abstain": False}
            row = {
                "exp_id": f"stage2d_{model_key}_v2",
                "dataset": "v2",
                "condition": "R2",
                "retrieval_method": "hybrid",
                "model_key": model_key,
                "qid": qid,
                "query": q_obj["query"],
                "answer": parsed_safe.get("answer", ""),
                "citations": "|".join(parsed_safe.get("citations", [])),
                "abstain": bool(parsed_safe.get("abstain", False)),
                "initial_parse_fail": 1 if rec["initial_parse_err"] else 0,
                "final_parse_fail": 1 if rec["final_parse_err"] else 0,
                "llm_calls": rec["llm_calls"],
                "latency_ms": rec["latency_ms"],
                "input_tokens": rec["input_tokens"],
                "output_tokens": rec["output_tokens"],
                "reasoning_tokens": rec["reasoning_tokens"],
                "total_tokens": rec["total_tokens"],
                **ev,
            }
            eval_rows.append(row)

        alt_per_query[model_key] = eval_rows
        write_dict_csv(DATA_DIR / f"stage2d_groq_alt_per_query_{model_key}.csv", eval_rows)
        summ = summarize_stage2d_rows(
            model_key=model_key,
            model_id=model_id,
            rows=eval_rows,
            status=status,
            stop_reason=stop_reason,
            new_llm_calls=new_calls,
        )
        alt_summaries.append(summ)
        print(
            f"[Measure B] {model_key}: n={summ['completed_n']}/40, status={status}, "
            f"cit_val={summ['citation_validity']}, cit_prec={summ['citation_precision']}, "
            f"cit_rec={summ['citation_recall']}, art_gold={summ['article_gold_match_rate']}, "
            f"abstain={summ['abstain_rate']}, tokens={summ['total_tokens']} (reas={summ['reasoning_tokens']})",
            flush=True,
        )

    write_dict_csv(DATA_DIR / "stage2d_groq_alt_summary.csv", alt_summaries)

    # Load 2-B rows for gemini_draft & groq_gpt_oss_120b for paired comparisons
    def _load_2b_csv(mk: str) -> list[dict[str, Any]]:
        p = DATA_DIR / f"stage2b_per_query_R2_hybrid_{mk}.csv"
        with p.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    base_rows = {
        "gemini_draft": _load_2b_csv("gemini_draft"),
        "groq_gpt_oss_120b": _load_2b_csv("groq_gpt_oss_120b"),
        **alt_per_query,
    }
    paired_comparisons = []
    keys = ["gemini_draft", "groq_gpt_oss_120b", "groq_gpt_oss_20b", "groq_qwen3_8_27b"]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            if len(base_rows[ka]) == 40 and len(base_rows[kb]) == 40:
                res = compute_paired_win_loss_tie(base_rows[ka], base_rows[kb], metric_key="citation_recall")
                paired_comparisons.append({"a": ka, "b": kb, **res})

    return {
        "alt_summaries": alt_summaries,
        "alt_per_query": alt_per_query,
        "paired_comparisons": paired_comparisons,
    }


def run_jev_qwen(
    *,
    store: CorpusAndRetrievalStore,
    env_map: dict[str, str],
    qwen_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    print("\n=== JEV Judge for qwen/qwen3.8-27b (within remaining 40 calls) ===", flush=True)
    guard = BudgetGuard.from_env()
    existing_cache: dict[str, dict[str, Any]] = {}
    if JEV_CACHE_PATH.exists():
        for line in JEV_CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cname = rec.get("cache_name") or f"stage2_gen_{rec.get('condition')}_{rec.get('retrieval_method')}_{rec.get('model_key')}_{rec.get('dataset')}"
            key = f"{cname}::{rec.get('qid')}"
            existing_cache[key] = rec
            if not rec.get("reused_from_r2"):
                guard.record_call(
                    cost_usd=float(rec.get("cost_usd") or 0.0),
                    label=f"cached:{cname}:{rec.get('qid')}",
                    calls=1,
                )
    print(f"[JEV BudgetGuard] max_calls={guard.max_calls}, already_used={guard.used_calls}, remaining={guard.remaining_calls}, used_usd={guard.used_budget_usd:.4f}", flush=True)

    sys_key = (env_map.get("JEV_API_KEY") or "").strip()
    sys_url = (env_map.get("JEV_BASE_URL") or "").strip().rstrip("/")
    if not sys_key or not sys_url:
        raise RuntimeError("Missing JEV_BASE_URL or JEV_API_KEY in .env")
    endpoint = f"{sys_url}/v1/systemone" if not sys_url.endswith("/v1") else f"{sys_url}/systemone"

    judgments: list[dict[str, Any]] = []
    new_calls = 0
    stop_reason = None
    target_cname = "stage2d_gen_R2_hybrid_groq_qwen3_8_27b_v2"

    with httpx.Client(timeout=45.0) as client, JEV_CACHE_PATH.open("a", encoding="utf-8") as f_cache:
        for row in qwen_rows:
            qid = str(row["qid"])
            ckey = f"{target_cname}::{qid}"
            if ckey in existing_cache:
                judgments.append(existing_cache[ckey])
                continue
            if guard.remaining_calls <= 0:
                stop_reason = "BudgetGuard remaining_calls == 0"
                break
            try:
                guard.check_can_call(estimated_cost_usd=0.01, calls=1)
            except BudgetExceededError as exc:
                stop_reason = str(exc)
                break

            chunks = store.retrieve(qid, "hybrid", 5)
            cits = [c for c in str(row.get("citations", "")).split("|") if c]
            payload = build_jev_payload(
                query=str(row["query"]),
                retrieved_chunks=chunks,
                answer=str(row["answer"]),
                citations=cits,
                abstain=bool(row.get("abstain", False)),
            )
            t0 = time.perf_counter()
            resp = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {sys_key}", "Content-Type": "application/json"},
                json=payload,
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                stop_reason = f"HTTP {resp.status_code}: {resp.text[:200]}"
                print(f"[JEV STOP] {qid}: {stop_reason}", flush=True)
                break
            rjson = resp.json()
            ok, err = validate_jev_response_schema(rjson)
            if not ok:
                stop_reason = f"Schema mismatch: {err}"
                break
            choice = rjson["answers"]["faithfulness"]["choice"]
            usage = rjson.get("usage") or {}
            cost_usd = float(resp.headers.get("x-jev-cost-usd") or 0.0)
            guard.record_call(cost_usd=cost_usd, label=f"jev_qwen_{qid}", calls=1)
            new_calls += 1
            rec = {
                "cache_name": target_cname,
                "model_key": "groq_qwen3_8_27b",
                "condition": "R2",
                "retrieval_method": "hybrid",
                "dataset": "v2",
                "qid": qid,
                "choice": choice,
                "latency_ms": lat_ms,
                "cost_usd": cost_usd,
                "usage": usage,
            }
            f_cache.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_cache.flush()
            judgments.append(rec)

    counts = {"supported": 0, "partially": 0, "unsupported": 0}
    for j in judgments:
        ch = j.get("choice")
        if ch in counts:
            counts[ch] += 1
    total_j = len(judgments)
    summary = {
        "model_key": "groq_qwen3_8_27b",
        "judged_count": total_j,
        "new_calls": new_calls,
        "supported": counts["supported"],
        "partially": counts["partially"],
        "unsupported": counts["unsupported"],
        "supported_rate": round(counts["supported"] / total_j, 4) if total_j else 0.0,
        "budget_used_total": guard.used_calls,
        "budget_remaining": guard.remaining_calls,
        "stop_reason": stop_reason,
    }
    (DATA_DIR / "stage2d_jev_qwen_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[JEV Qwen] judged={total_j}, counts={counts}, rate={summary['supported_rate']}, used_total={guard.used_calls}/200", flush=True)
    return summary


def main() -> None:
    env_map = load_env_safely()
    store = CorpusAndRetrievalStore.load()
    model_mgr = Stage2ModelManager(env_map=env_map)
    sys_prompt = model_mgr.sys_prompt_r2
    ratelimit_logs: list[dict[str, Any]] = []

    res_a = run_measurement_a(
        store=store,
        model_mgr=model_mgr,
        env_map=env_map,
        sys_prompt=sys_prompt,
        ratelimit_logs=ratelimit_logs,
    )
    res_b = run_measurement_b(
        store=store,
        model_mgr=model_mgr,
        env_map=env_map,
        sys_prompt=sys_prompt,
        ratelimit_logs=ratelimit_logs,
    )
    qwen_rows = res_b["alt_per_query"].get("groq_qwen3_8_27b", [])
    res_jev = run_jev_qwen(store=store, env_map=env_map, qwen_rows=qwen_rows)

    details = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_a_summary": res_a["summary"],
        "non_abstain_count_total": len(res_a["non_abstain_cases"]),
        "measurement_b_summary": res_b["alt_summaries"],
        "paired_comparisons": res_b["paired_comparisons"],
        "jev_qwen_summary": res_jev,
    }
    (DATA_DIR / "stage2d_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nStage 2-D complete! Saved stage2d_details.json", flush=True)


if __name__ == "__main__":
    main()
