"""Stage 2 Langfuse Experiment Upload Runner (`stage2_{조건}_{모델}_{날짜}`).

Uploads Stage 2 RAG generation runs (including automatic verification & JEV faithfulness scores)
to Langfuse Datasets `safedrive-law-queries-v2` and `safedrive-law-queries-v3` using the verified
Langfuse 4.17.0 `dataset.run_experiment(...)` API and `app.observability.mask_sensitive_data`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env")

from langfuse import Evaluation, Langfuse

from app.observability import mask_sensitive_data
from eval.rag_lab.stage2_runner import CACHE_DIR, DATA_DIR


def create_langfuse_client() -> Langfuse:
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    host = (
        os.environ.get("LANGFUSE_BASE_URL", "").strip()
        or os.environ.get("LANGFUSE_HOST", "").strip()
        or "https://jp.cloud.langfuse.com"
    )
    if not public_key or not secret_key:
        raise RuntimeError("Missing LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY in environment.")
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
        mask=mask_sensitive_data,
    )


def load_cache_by_qid(cache_name: str) -> dict[str, dict[str, Any]]:
    path = CACHE_DIR / f"{cache_name}.jsonl"
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            if obj.get("qid"):
                out[str(obj["qid"])] = obj
    return out


def upload_stage2_run(
    *,
    client: Langfuse,
    dataset: Any,
    run_name: str,
    records_by_qid: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    processed_qids: list[str] = []

    def task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        inp = item.input if isinstance(item.input, dict) else {}
        meta = item.metadata if isinstance(item.metadata, dict) else {}
        qid = str(inp.get("qid") or meta.get("qid") or "")
        query_text = str(inp.get("query") or "")
        rec = records_by_qid.get(qid)
        if rec is None:
            return {"qid": qid, "status": "missing"}
        processed_qids.append(qid)
        out_payload = mask_sensitive_data(
            {
                "qid": qid,
                "condition": rec.get("condition"),
                "retrieval_method": rec.get("retrieval_method"),
                "model_key": rec.get("model_key"),
                "retrieved_chunk_ids": rec.get("retrieved_chunk_ids", []),
                "answer": rec.get("answer", ""),
                "citations": rec.get("citations", []),
                "abstain": bool(rec.get("abstain", False)),
                "r3_retried": bool(rec.get("r3_retried", False)),
                "judge_verdict": rec.get("judge_verdict", "미판정"),
                "latency_ms": rec.get("latency_ms", 0.0),
                "total_tokens": rec.get("total_tokens", 0),
            }
        )
        client.set_current_trace_io(
            input=mask_sensitive_data(query_text or rec.get("query", "")),
            output=out_payload,
        )
        return out_payload

    def item_evaluator(*, input: Any, output: Any, expected_output: Any = None, **kwargs: Any) -> list[Evaluation]:
        qid = str(output.get("qid", "")) if isinstance(output, dict) else ""
        rec = records_by_qid.get(qid)
        if rec is None:
            return []
        evals = [
            Evaluation(name="citation_validity", value=float(rec.get("citation_validity", 0.0))),
            Evaluation(name="citation_recall", value=float(rec.get("citation_recall", 0.0))),
            Evaluation(name="citation_precision", value=float(rec.get("citation_precision", 0.0))),
            Evaluation(name="article_match_rate", value=float(rec.get("article_match_rate", 0.0))),
            Evaluation(name="abstain", value=float(rec.get("abstain", False))),
            Evaluation(name="parse_success", value=float(rec.get("parse_success", 0.0))),
        ]
        verdict = rec.get("judge_verdict")
        if verdict in ("supported", "partially", "unsupported"):
            score_val = 1.0 if verdict == "supported" else (0.5 if verdict == "partially" else 0.0)
            evals.append(
                Evaluation(
                    name="faithfulness_jev",
                    value=score_val,
                    comment=f"verdict={verdict}, confidence={rec.get('judge_confidence')}",
                )
            )
        return evals

    res = dataset.run_experiment(
        name=run_name,
        run_name=run_name,
        description=f"SafeDrive AI Stage 2 RAG: {run_name}",
        task=task,
        evaluators=[item_evaluator],
        metadata=mask_sensitive_data(metadata),
        max_concurrency=5,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    run_id = getattr(res, "dataset_run_id", None)
    return {
        "dataset_name": dataset.name,
        "run_name": run_name,
        "dataset_run_id": run_id,
        "items_processed": len(processed_qids),
        "elapsed_sec": elapsed,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Stage 2: Langfuse Experiment Upload ===", flush=True)
    client = create_langfuse_client()
    auth_ok = client.auth_check()
    print(f"Langfuse auth_check(): {auth_ok}", flush=True)
    if not auth_ok:
        raise RuntimeError("Langfuse auth_check() returned False.")

    ds_v2 = client.get_dataset("safedrive-law-queries-v2", fetch_items_page_size=100)
    ds_v3 = client.get_dataset("safedrive-law-queries-v3", fetch_items_page_size=100)

    stage2a = json.loads((DATA_DIR / "stage2a_details.json").read_text(encoding="utf-8"))
    stage2b = json.loads((DATA_DIR / "stage2b_details.json").read_text(encoding="utf-8"))
    method = stage2a.get("selected_retrieval_method", "hybrid")
    top2 = stage2b.get("top2_models", [])
    top1 = stage2b.get("top1_model", "")

    # Build run specs: (dataset_obj, run_name, cache_name, metadata)
    specs: list[tuple[Any, str, str, dict[str, Any]]] = [
        (
            ds_v2,
            f"stage2_R2_{method}_gemini_draft_20261114",
            f"stage2_gen_R2_{method}_gemini_draft_v2",
            {"stage": "2-A/2-B", "condition": "R2", "retrieval_method": method, "model": "gemini_draft", "dataset": "v2"},
        ),
        (
            ds_v2,
            "stage2_R2_vector_gemini_draft_20261114",
            "stage2_gen_R2_vector_gemini_draft_v2",
            {"stage": "2-A", "condition": "R2", "retrieval_method": "vector", "model": "gemini_draft", "dataset": "v2"},
        ),
        (
            ds_v2,
            f"stage2_R2_{method}_groq_gpt_oss_120b_20261114",
            f"stage2_gen_R2_{method}_groq_gpt_oss_120b_v2",
            {"stage": "2-B", "condition": "R2", "retrieval_method": method, "model": "groq_gpt_oss_120b", "dataset": "v2"},
        ),
        (
            ds_v2,
            f"stage2_R2_{method}_ollama_qwen3_4b_20261114",
            f"stage2_gen_R2_{method}_ollama_qwen3_4b_v2",
            {"stage": "2-B", "condition": "R2", "retrieval_method": method, "model": "ollama_qwen3_4b", "dataset": "v2"},
        ),
        (
            ds_v2,
            "stage2_R1_extractive_20261114",
            f"stage2_gen_R1_{method}_extractive_v2",
            {"stage": "2-C", "condition": "R1", "retrieval_method": method, "model": "extractive_r1", "dataset": "v2"},
        ),
    ]

    for mk in top2:
        specs.append(
            (
                ds_v2,
                f"stage2_R0_{mk}_20261114",
                f"stage2_gen_R0_none_{mk}_v2",
                {"stage": "2-C", "condition": "R0", "retrieval_method": "none", "model": mk, "dataset": "v2"},
            )
        )
        specs.append(
            (
                ds_v3,
                f"stage2_R2_{method}_{mk}_v3_20261114",
                f"stage2_gen_R2_{method}_{mk}_v3",
                {"stage": "2-C", "condition": "R2", "retrieval_method": method, "model": mk, "dataset": "v3"},
            )
        )

    if top1:
        specs.append(
            (
                ds_v2,
                f"stage2_R3_{method}_{top1}_20261114",
                f"stage2_gen_R3_{method}_{top1}_v2",
                {"stage": "2-C", "condition": "R3", "retrieval_method": method, "model": top1, "dataset": "v2"},
            )
        )

    uploaded: list[dict[str, Any]] = []
    for ds_obj, run_name, cname, meta in specs:
        recs = load_cache_by_qid(cname)
        if not recs:
            print(f"[Skip] Missing cache for {cname}", flush=True)
            continue
        print(f"Uploading {run_name} ({len(recs)} items) to {ds_obj.name}...", flush=True)
        info = upload_stage2_run(
            client=client,
            dataset=ds_obj,
            run_name=run_name,
            records_by_qid=recs,
            metadata=meta,
        )
        uploaded.append(info)
        print(f"  -> run_id={info['dataset_run_id']}, items={info['items_processed']}, elapsed={info['elapsed_sec']}s", flush=True)

    client.flush()

    # Verify via /api/public/experiments
    experiments_after: dict[str, Any] = {}
    try:
        raw_http = client.api.datasets._raw_client._client_wrapper.httpx_client
        resp = raw_http.request(
            "api/public/experiments",
            method="GET",
            params={"fromStartTime": "2026-11-14T00:00:00Z"},
        )
        experiments_after = {
            "status_code": resp.status_code,
            "body": resp.json() if resp.status_code == 200 else resp.text[:500],
        }
    except Exception as exc:
        experiments_after = {"error": f"{type(exc).__name__}: {exc}"}

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "auth_check": auth_ok,
        "uploaded_count": len(uploaded),
        "uploaded_runs": uploaded,
        "v4_experiments_endpoint_check": experiments_after,
    }
    out_path = DATA_DIR / "stage2_langfuse_upload_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Langfuse Stage 2 upload summary to {out_path}")


if __name__ == "__main__":
    main()
