"""Stage 2 JEV Faithfulness Judge Runner (`POST /v1/systemone`).

Enforces Section 6 rules:
1. Classification (`type="choice"`) only: `supported` / `partially` / `unsupported`.
2. First 3 calls verify request/response schema; stop immediately if schema mismatches.
3. First 20 calls (`--mode pilot20`) record latency, input_tokens, output_tokens, and cost headers to estimate total cost for `lab_log.md`.
4. Uses `BudgetGuard.from_env()` (`PAID_LLM_MAX_CALLS=200`, `PAID_LLM_BUDGET_USD=2.0` unchanged).
5. Prioritizes Stage 2-B R2 40-query sets per model, then Stage 2-C R3/R0 within budget.
6. Exports blind 30-item human validation sample (`seed=20261114`) to `data/judge_validation_sample_30.jsonl` with `[query, context, answer]` only (no JEV fields).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.rag_lab.budget_guard import BudgetExceededError, BudgetGuard
from eval.rag_lab.stage2_runner import (
    CACHE_DIR,
    DATA_DIR,
    load_env_safely,
    save_per_query_csv,
    save_summary_csv,
    summarize_experiment_rows,
)

JEV_CACHE_PATH = CACHE_DIR / "stage2_jev_judgments.jsonl"


def build_jev_payload(
    *,
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    answer: str,
    citations: list[str],
    abstain: bool,
    model: str = "jev-latest",
) -> dict[str, Any]:
    """Builds the POST /v1/systemone request payload with state=[질의, 컨텍스트 청크, 답변] and choice question."""
    state_obj = {
        "질의": query,
        "컨텍스트_청크": [
            {
                "chunk_id": str(ch.get("chunk_id", "")),
                "content": str(ch.get("content", "")),
            }
            for ch in retrieved_chunks
        ],
        "답변": {
            "answer": answer,
            "citations": citations,
            "abstain": abstain,
        },
    }
    return {
        "model": model,
        "state": json.dumps(state_obj, ensure_ascii=False),
        "questions": {
            "faithfulness": {
                "type": "choice",
                "instructions": "답변의 법적 주장이 모두 컨텍스트로 뒷받침되는가",
                "criteria": {
                    "supported": "답변의 모든 법적 주장과 인용 조문이 제공된 컨텍스트 청크로 완전히 뒷받침됨(근거 부재 시 적절한 기권 포함)",
                    "partially": "답변의 핵심 내용은 컨텍스트에 있으나 일부 부수적 주장이나 조문 설명이 컨텍스트만으로 충분히 뒷받침되지 않음",
                    "unsupported": "답변의 핵심 법적 주장이나 조문 번호가 컨텍스트에 없거나 컨텍스트 내용과 모순됨",
                },
            }
        },
    }


def validate_jev_response_schema(resp_json: Any) -> tuple[bool, str | None]:
    """Checks that JEV response matches SystemOneResponse schema for choice question `faithfulness`."""
    if not isinstance(resp_json, dict):
        return False, "response_not_dict"
    for req_key in ("model", "answers", "usage"):
        if req_key not in resp_json:
            return False, f"missing_top_key:{req_key}"
    answers = resp_json.get("answers")
    if not isinstance(answers, dict) or "faithfulness" not in answers:
        return False, "missing_answers_faithfulness"
    f_ans = answers["faithfulness"]
    if not isinstance(f_ans, dict):
        return False, "faithfulness_not_dict"
    if f_ans.get("type") != "choice":
        return False, f"unexpected_answer_type:{f_ans.get('type')}"
    choice_val = f_ans.get("choice")
    if choice_val not in ("supported", "partially", "unsupported"):
        return False, f"unexpected_choice_value:{choice_val}"
    if "confidence" not in f_ans or "probabilities" not in f_ans:
        return False, "missing_confidence_or_probabilities"
    usage = resp_json.get("usage")
    if not isinstance(usage, dict) or "input_tokens" not in usage or "output_tokens" not in usage:
        return False, "invalid_usage_schema"
    return True, None


def load_jev_cache() -> dict[str, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not JEV_CACHE_PATH.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in JEV_CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            key = f"{obj['cache_name']}::{obj['qid']}"
            out[key] = obj
    return out


def collect_candidate_items(method: str, top2_models: list[str], top1_model: str | None) -> list[tuple[str, dict[str, Any]]]:
    """Collects items in strict priority order:
    1) Stage 2-B R2 (40 queries per completed model: gemini_draft, groq_gpt_oss_120b, ollama_qwen3_4b)
    2) Stage 2-A other retrieval method R2 (40 queries for gemini_draft)
    3) Stage 2-C R3 on v2 (only queries where r3_retried=True need separate JEV call; un-retried reuse R2 judgment!)
    """
    ordered_cache_names: list[str] = []
    for mk in ("gemini_draft", "groq_gpt_oss_120b", "ollama_qwen3_4b"):
        cname = f"stage2_gen_R2_{method}_{mk}_v2"
        if (CACHE_DIR / f"{cname}.jsonl").exists():
            ordered_cache_names.append(cname)

    other_method = "vector" if method == "hybrid" else "hybrid"
    other_cname = f"stage2_gen_R2_{other_method}_gemini_draft_v2"
    if (CACHE_DIR / f"{other_cname}.jsonl").exists():
        ordered_cache_names.append(other_cname)

    if top1_model:
        r3_cname = f"stage2_gen_R3_{method}_{top1_model}_v2"
        if (CACHE_DIR / f"{r3_cname}.jsonl").exists():
            ordered_cache_names.append(r3_cname)

    items: list[tuple[str, dict[str, Any]]] = []
    for cname in ordered_cache_names:
        cpath = CACHE_DIR / f"{cname}.jsonl"
        for line in cpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                items.append((cname, row))
    return items


def generate_blind_validation_sample_30(items: list[tuple[str, dict[str, Any]]], seed: int = 20261114) -> Path:
    """Randomly samples 30 items from Stage 2-B R2 outputs with fixed seed and saves ONLY [질의, 컨텍스트, 답변] (NO JEV results)."""
    r2_items = [
        (cname, row)
        for cname, row in items
        if row.get("condition") == "R2" and row.get("dataset") == "v2"
    ]
    rng = random.Random(seed)
    sampled = rng.sample(r2_items, min(30, len(r2_items)))

    blind_path = DATA_DIR / "judge_validation_sample_30.jsonl"
    key_path = DATA_DIR / "judge_validation_sample_30_answer_key_internal.json"

    blind_lines: list[str] = []
    internal_key: list[dict[str, Any]] = []
    for idx, (cname, row) in enumerate(sampled, start=1):
        sample_id = f"jev_val_{idx:02d}"
        blind_record = {
            "sample_id": sample_id,
            "qid": row["qid"],
            "query": row["query"],
            "context": [
                {
                    "chunk_id": str(ch.get("chunk_id", "")),
                    "content": str(ch.get("content", "")),
                }
                for ch in row.get("retrieved_chunks", [])
            ],
            "response": {
                "answer": row.get("answer", ""),
                "citations": row.get("citations", []),
                "abstain": bool(row.get("abstain", False)),
            },
        }
        blind_lines.append(json.dumps(blind_record, ensure_ascii=False))
        internal_key.append(
            {
                "sample_id": sample_id,
                "cache_name": cname,
                "model_key": row.get("model_key"),
                "retrieval_method": row.get("retrieval_method"),
                "qid": row["qid"],
            }
        )

    blind_path.write_text("\n".join(blind_lines) + "\n", encoding="utf-8")
    key_path.write_text(json.dumps(internal_key, ensure_ascii=False, indent=2), encoding="utf-8")
    return blind_path


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot20", "full"], default="pilot20")
    args = parser.parse_args()

    env_map = load_env_safely()
    base_url = (env_map.get("JEV_BASE_URL") or "").rstrip("/")
    api_key = env_map.get("JEV_API_KEY") or ""
    if not base_url or not api_key:
        raise RuntimeError("Missing JEV_BASE_URL or JEV_API_KEY in .env")
    url = f"{base_url}/v1/systemone" if not base_url.endswith("/v1") else f"{base_url}/systemone"

    stage2a_path = DATA_DIR / "stage2a_details.json"
    stage2b_path = DATA_DIR / "stage2b_details.json"
    stage2a = json.loads(stage2a_path.read_text(encoding="utf-8")) if stage2a_path.exists() else {}
    stage2b = json.loads(stage2b_path.read_text(encoding="utf-8")) if stage2b_path.exists() else {}
    method = stage2a.get("selected_retrieval_method", "hybrid")
    top2_models = stage2b.get("top2_models", ["gemini_draft", "groq_gpt_oss_120b"])
    top1_model = stage2b.get("top1_model", "gemini_draft")

    jev_cache = load_jev_cache()
    guard = BudgetGuard.from_env()
    # Replay already-made JEV calls into BudgetGuard so cumulative count is strictly accurate
    for cached_item in jev_cache.values():
        if not cached_item.get("reused_from_r2"):
            guard.record_call(
                cost_usd=float(cached_item.get("cost_usd") or 0.0),
                label=f"cached:{cached_item['cache_name']}:{cached_item['qid']}",
                calls=1,
            )

    candidates = collect_candidate_items(method=method, top2_models=top2_models, top1_model=top1_model)
    max_target_calls = 20 if args.mode == "pilot20" else guard.max_calls

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    new_calls_in_run = 0
    schema_verified_3 = len(jev_cache) >= 3
    stopped_reason: str | None = None

    with httpx.Client(timeout=45.0) as client, JEV_CACHE_PATH.open("a", encoding="utf-8") as cache_f:
        for cname, row in candidates:
            qid = str(row["qid"])
            ckey = f"{cname}::{qid}"
            if ckey in jev_cache:
                continue

            # If this is an R3 row that did NOT retry (r3_retried=False), its answer is identical to R2!
            if row.get("condition") == "R3" and not row.get("r3_retried", False):
                r2_ckey = f"stage2_gen_R2_{row['retrieval_method']}_{row['model_key']}_v2::{qid}"
                if r2_ckey in jev_cache:
                    reused_rec = dict(jev_cache[r2_ckey])
                    reused_rec["cache_name"] = cname
                    reused_rec["reused_from_r2"] = True
                    cache_f.write(json.dumps(reused_rec, ensure_ascii=False) + "\n")
                    cache_f.flush()
                    jev_cache[ckey] = reused_rec
                    continue

            if guard.used_calls >= max_target_calls:
                if args.mode == "pilot20":
                    stopped_reason = "Reached 20 pilot calls target."
                else:
                    stopped_reason = f"Reached BudgetGuard max_calls={guard.max_calls}."
                break

            try:
                guard.check_can_call(estimated_cost_usd=0.0, calls=1)
            except BudgetExceededError as b_exc:
                stopped_reason = str(b_exc)
                break

            payload = build_jev_payload(
                query=str(row["query"]),
                retrieved_chunks=row.get("retrieved_chunks", []),
                answer=str(row.get("answer", "")),
                citations=list(row.get("citations", [])),
                abstain=bool(row.get("abstain", False)),
            )

            t0 = time.perf_counter()
            try:
                resp = client.post(url, headers=headers, json=payload)
            except Exception as exc:
                stopped_reason = f"NetworkError:{type(exc).__name__}:{str(exc)[:200]}"
                break
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            resp_headers = {
                k.lower(): v
                for k, v in resp.headers.items()
                if any(tok in k.lower() for tok in ("cost", "balance", "credit", "quota", "ratelimit", "request-id"))
            }

            if resp.status_code != 200:
                stopped_reason = f"HTTP_{resp.status_code}:{resp.text[:300]}"
                break

            resp_json = resp.json()
            is_valid_schema, schema_err = validate_jev_response_schema(resp_json)
            if not is_valid_schema:
                stopped_reason = f"SchemaMismatch:{schema_err}:{json.dumps(resp_json, ensure_ascii=False)[:300]}"
                break

            f_ans = resp_json["answers"]["faithfulness"]
            usage = resp_json["usage"]
            # Check if response or headers report a numeric cost
            billed_cost = resp_json.get("cost_usd") or usage.get("cost_usd")
            cost_val = float(billed_cost) if isinstance(billed_cost, (int, float)) else 0.0

            guard.record_call(cost_usd=cost_val, label=ckey, calls=1)
            new_calls_in_run += 1

            if guard.used_calls == 3 and not schema_verified_3:
                schema_verified_3 = True
                print(f"[JEV] First 3 schema verification calls passed (status=200, valid ChoiceAnswer).")

            jev_record = {
                "call_no": guard.used_calls,
                "cache_name": cname,
                "condition": row.get("condition"),
                "retrieval_method": row.get("retrieval_method"),
                "model_key": row.get("model_key"),
                "dataset": row.get("dataset"),
                "qid": qid,
                "verdict": f_ans["choice"],
                "confidence": round(float(f_ans["confidence"]), 6),
                "probabilities": f_ans["probabilities"],
                "jev_model": resp_json.get("model", "jev-latest"),
                "input_tokens": int(usage["input_tokens"]),
                "output_tokens": int(usage["output_tokens"]),
                "latency_ms": lat_ms,
                "cost_usd": cost_val,
                "cost_known": billed_cost is not None,
                "headers": resp_headers,
                "reused_from_r2": False,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            cache_f.write(json.dumps(jev_record, ensure_ascii=False) + "\n")
            cache_f.flush()
            jev_cache[ckey] = jev_record

    # Summarize pilot20 & overall stats
    actual_api_records = [r for r in jev_cache.values() if not r.get("reused_from_r2")]
    actual_api_records.sort(key=lambda x: int(x.get("call_no", 0)))
    pilot_20 = actual_api_records[:20]

    pilot_summary = {
        "pilot_count": len(pilot_20),
        "schema_verified_3_calls": schema_verified_3,
        "mean_latency_ms": round(sum(r["latency_ms"] for r in pilot_20) / len(pilot_20), 2) if pilot_20 else 0.0,
        "mean_input_tokens": round(sum(r["input_tokens"] for r in pilot_20) / len(pilot_20), 2) if pilot_20 else 0.0,
        "mean_output_tokens": round(sum(r["output_tokens"] for r in pilot_20) / len(pilot_20), 2) if pilot_20 else 0.0,
        "total_input_tokens_pilot20": sum(r["input_tokens"] for r in pilot_20),
        "total_output_tokens_pilot20": sum(r["output_tokens"] for r in pilot_20),
        "cost_reported_in_response": any(r.get("cost_known") for r in pilot_20),
        "estimated_160_calls_input_tokens": round(
            (sum(r["input_tokens"] for r in pilot_20) / len(pilot_20)) * 160
        )
        if pilot_20
        else 0,
        "first_3_calls_raw": pilot_20[:3],
    }

    # If mode is full, update cached JSONL files and CSVs with JEV judgments and create blind 30 sample
    if args.mode == "full":
        _apply_judgments_to_caches_and_csvs(jev_cache)
        blind_path = generate_blind_validation_sample_30(candidates, seed=20261114)
        print(f"[JEV] Generated blind 30 validation sample at: {blind_path}")

    out_summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "stopped_reason": stopped_reason,
        "budget_guard": {
            "max_calls": guard.max_calls,
            "used_calls": guard.used_calls,
            "remaining_calls": guard.remaining_calls,
            "max_budget_usd": guard.max_budget_usd,
            "used_budget_usd": guard.used_budget_usd,
            "remaining_budget_usd": guard.remaining_budget_usd,
        },
        "total_judged_items_including_r3_reused": len(jev_cache),
        "pilot_20_summary": pilot_summary,
    }
    out_file = DATA_DIR / f"jev_{args.mode}_summary.json"
    out_file.write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))


def _load_cache_rows(cache_name: str) -> list[dict[str, Any]]:
    cfile = CACHE_DIR / f"{cache_name}.jsonl"
    if not cfile.exists():
        return []
    return [json.loads(line) for line in cfile.read_text(encoding="utf-8").splitlines() if line.strip()]


def _apply_judgments_to_caches_and_csvs(jev_cache: dict[str, dict[str, Any]]) -> None:
    """Updates cached generation JSONLs and re-exports Stage 2-A/2-B/2-C CSVs and JSON summaries with JEV verdicts."""
    for cfile in sorted(CACHE_DIR.glob("stage2_gen_*.jsonl")):
        cname = cfile.stem
        lines = [json.loads(line) for line in cfile.read_text(encoding="utf-8").splitlines() if line.strip()]
        changed = False
        for row in lines:
            ckey = f"{cname}::{row['qid']}"
            if ckey in jev_cache:
                j = jev_cache[ckey]
                row["judge_verdict"] = j["verdict"]
                row["judge_confidence"] = j["confidence"]
                row["judge_probabilities"] = j["probabilities"]
                row["judge_reason"] = (
                    f"JEV({j['jev_model']}) choice={j['verdict']} "
                    f"(conf={j['confidence']:.4f}, probs={json.dumps(j['probabilities'])})"
                )
                changed = True
        if changed:
            cfile.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in lines) + "\n",
                encoding="utf-8",
            )

    # Refresh Stage 2-A per-query & summary CSVs + details JSON
    stage2a_path = DATA_DIR / "stage2a_details.json"
    if stage2a_path.exists():
        d2a = json.loads(stage2a_path.read_text(encoding="utf-8"))
        new_2a_sums: list[dict[str, Any]] = []
        for m_name in ("hybrid", "vector"):
            cname = f"stage2_gen_R2_{m_name}_gemini_draft_v2"
            rows = _load_cache_rows(cname)
            if rows:
                save_per_query_csv(rows, DATA_DIR / f"stage2a_per_query_R2_{m_name}_gemini_draft.csv")
                old_sum = d2a.get("summaries", {}).get(m_name, {})
                refreshed = summarize_experiment_rows(
                    rows=rows,
                    condition="R2",
                    retrieval_method=m_name,
                    model_meta={
                        "model_key": "gemini_draft",
                        "model_version": old_sum.get("model_version", "gemini-3.5-flash-lite"),
                        "display_name": old_sum.get("display_name", "Gemini (gemini-3.5-flash-lite)"),
                    },
                    target_n=int(old_sum.get("target_n", len(rows))),
                    stopped_error=old_sum.get("stopped_error"),
                    timestamp=old_sum.get("timestamp", datetime.now(timezone.utc).isoformat()),
                )
                d2a["summaries"][m_name] = refreshed
                new_2a_sums.append(refreshed)
        if new_2a_sums:
            save_summary_csv(new_2a_sums, DATA_DIR / "stage2a_summary_metrics.csv")
            stage2a_path.write_text(json.dumps(d2a, ensure_ascii=False, indent=2), encoding="utf-8")

    # Refresh Stage 2-B per-query & summary CSVs + details JSON
    stage2b_path = DATA_DIR / "stage2b_details.json"
    if stage2b_path.exists():
        d2b = json.loads(stage2b_path.read_text(encoding="utf-8"))
        method = d2b.get("selected_retrieval_method", "hybrid")
        refreshed_2b_sums: list[dict[str, Any]] = []
        for old_sum in d2b.get("summaries", []):
            mk = old_sum["model_key"]
            cname = f"stage2_gen_R2_{method}_{mk}_v2"
            rows = _load_cache_rows(cname)
            if rows:
                save_per_query_csv(rows, DATA_DIR / f"stage2b_per_query_R2_{method}_{mk}.csv")
                refreshed = summarize_experiment_rows(
                    rows=rows,
                    condition="R2",
                    retrieval_method=method,
                    model_meta={
                        "model_key": mk,
                        "model_version": old_sum.get("model_version", ""),
                        "display_name": old_sum.get("display_name", mk),
                    },
                    target_n=int(old_sum.get("target_n", len(rows))),
                    stopped_error=old_sum.get("stopped_error"),
                    timestamp=old_sum.get("timestamp", datetime.now(timezone.utc).isoformat()),
                )
                refreshed_2b_sums.append(refreshed)
            else:
                refreshed_2b_sums.append(old_sum)
        d2b["summaries"] = refreshed_2b_sums
        save_summary_csv(refreshed_2b_sums, DATA_DIR / "stage2b_summary_metrics.csv")
        stage2b_path.write_text(json.dumps(d2b, ensure_ascii=False, indent=2), encoding="utf-8")

    # Refresh Stage 2-C per-query & summary CSVs + details JSON
    stage2c_path = DATA_DIR / "stage2c_details.json"
    if stage2c_path.exists():
        d2c = json.loads(stage2c_path.read_text(encoding="utf-8"))
        method = d2c.get("selected_retrieval_method", "hybrid")
        refreshed_2c_sums: list[dict[str, Any]] = []
        for old_sum in d2c.get("summaries", []):
            cond = old_sum["condition"]
            mk = old_sum["model_key"]
            ds = old_sum["dataset"]
            rm = old_sum["retrieval_method"]
            if cond == "R1":
                rows = _load_cache_rows(f"stage2_gen_R1_{rm}_extractive_v2")
                csv_name = f"stage2c_per_query_R1_{rm}_extractive_v2.csv"
            elif cond == "R0":
                rows = _load_cache_rows(f"stage2_gen_R0_none_{mk}_v2")
                csv_name = f"stage2c_per_query_R0_none_{mk}_v2.csv"
            elif cond == "R2" and ds == "v3":
                rows = _load_cache_rows(f"stage2_gen_R2_{rm}_{mk}_v3")
                csv_name = f"stage2c_per_query_R2_{rm}_{mk}_v3.csv"
            elif cond == "R2" and "v2+v3" in ds:
                rows = _load_cache_rows(f"stage2_gen_R2_{rm}_{mk}_v2") + _load_cache_rows(
                    f"stage2_gen_R2_{rm}_{mk}_v3"
                )
                csv_name = f"stage2c_per_query_R2_{rm}_{mk}_all140.csv"
            elif cond == "R3":
                rows = _load_cache_rows(f"stage2_gen_R3_{rm}_{mk}_v2")
                csv_name = f"stage2c_per_query_R3_{rm}_{mk}_v2.csv"
            else:
                rows = []
                csv_name = ""

            if rows and csv_name:
                save_per_query_csv(rows, DATA_DIR / csv_name)
                refreshed = summarize_experiment_rows(
                    rows=rows,
                    condition=cond,
                    retrieval_method=rm,
                    model_meta={
                        "model_key": mk,
                        "model_version": old_sum.get("model_version", ""),
                        "display_name": old_sum.get("display_name", mk),
                    },
                    target_n=int(old_sum.get("target_n", len(rows))),
                    stopped_error=old_sum.get("stopped_error"),
                    timestamp=old_sum.get("timestamp", datetime.now(timezone.utc).isoformat()),
                )
                refreshed_2c_sums.append(refreshed)
            else:
                refreshed_2c_sums.append(old_sum)
        d2c["summaries"] = refreshed_2c_sums
        save_summary_csv(refreshed_2c_sums, DATA_DIR / "stage2c_summary_metrics.csv")
        stage2c_path.write_text(json.dumps(d2c, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
