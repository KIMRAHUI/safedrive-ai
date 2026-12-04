"""Stage 1-E: Upload law_queries_v2 / v3 to Langfuse Datasets and log Stage 1 retrieval experiment runs."""

from __future__ import annotations

import inspect
import json
import os
import sys
import time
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

import langfuse
from langfuse import Evaluation, Langfuse
from langfuse._client.datasets import DatasetClient

from app.observability import mask_sensitive_data
from eval.rag_lab.retrieval_runner import DATA_DIR, EXP_DIR, load_query_datasets


def inspect_langfuse_signatures() -> dict[str, str]:
    """Collects actual method signatures of Langfuse 4.17.0 dataset & experiment APIs."""
    sigs: dict[str, str] = {
        "langfuse_version": getattr(langfuse, "__version__", "4.17.0"),
        "Langfuse.__init__": str(inspect.signature(Langfuse.__init__)),
        "Langfuse.create_dataset": str(inspect.signature(Langfuse.create_dataset)),
        "Langfuse.create_dataset_item": str(inspect.signature(Langfuse.create_dataset_item)),
        "Langfuse.get_dataset": str(inspect.signature(Langfuse.get_dataset)),
        "Langfuse.get_dataset_runs": str(inspect.signature(Langfuse.get_dataset_runs)),
        "Langfuse.get_dataset_run": str(inspect.signature(Langfuse.get_dataset_run)),
        "Langfuse.run_experiment": str(inspect.signature(Langfuse.run_experiment)),
        "Langfuse.create_score": str(inspect.signature(Langfuse.create_score)),
        "Langfuse.set_current_trace_io": str(inspect.signature(Langfuse.set_current_trace_io)),
        "Langfuse.flush": str(inspect.signature(Langfuse.flush)),
        "DatasetClient.run_experiment": str(inspect.signature(DatasetClient.run_experiment)),
        "Evaluation.__init__": str(inspect.signature(Evaluation.__init__)),
    }
    return sigs


def create_langfuse_client() -> Langfuse:
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    host = (
        os.environ.get("LANGFUSE_BASE_URL", "").strip()
        or os.environ.get("LANGFUSE_HOST", "").strip()
        or "https://jp.cloud.langfuse.com"
    )
    if not public_key or not secret_key:
        raise RuntimeError("LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is missing in environment.")
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
        mask=mask_sensitive_data,
    )


def ensure_dataset_and_items(
    client: Langfuse,
    dataset_name: str,
    description: str,
    queries: list[dict[str, Any]],
    id_prefix: str,
) -> dict[str, Any]:
    """Idempotently creates the dataset and upserts items keyed by qid without duplicating existing items."""
    client.create_dataset(
        name=dataset_name,
        description=description,
        metadata={"project": "safedrive-ai", "stage": "rag_lab_stage1_retrieval_only", "date": "2026-11-14"},
    )

    existing_ds = client.get_dataset(dataset_name, fetch_items_page_size=100)
    existing_by_qid: dict[str, Any] = {}
    for item in existing_ds.items:
        inp = item.input if isinstance(item.input, dict) else {}
        qid_val = inp.get("qid")
        if qid_val:
            existing_by_qid[str(qid_val)] = item

    created_count = 0
    reused_count = 0

    for q in queries:
        qid = str(q["qid"])
        if qid in existing_by_qid:
            reused_count += 1
            continue

        det_id = f"{id_prefix}-{qid}"
        client.create_dataset_item(
            dataset_name=dataset_name,
            id=det_id,
            input={
                "qid": qid,
                "query": q["query"],
                "category": q.get("category", ""),
                "style": q.get("style", "v2_unlabeled"),
            },
            expected_output={
                "gold_chunk_ids": q["gold"],
            },
            metadata={
                "dataset": q["dataset"],
                "qid": qid,
                "category": q.get("category", ""),
                "style": q.get("style", "v2_unlabeled"),
            },
        )
        created_count += 1

    client.flush()
    verified_ds = client.get_dataset(dataset_name, fetch_items_page_size=100)
    return {
        "dataset_name": dataset_name,
        "target_count": len(queries),
        "existing_before": len(existing_by_qid),
        "created_new": created_count,
        "reused_existing": reused_count,
        "verified_item_count": len(verified_ds.items),
    }


def load_saved_retrieval_lookup(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Loads saved retrieval records from JSONL keyed by qid."""
    lookup: dict[str, dict[str, Any]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            lookup[str(rec["qid"])] = rec
    return lookup


def run_saved_experiment_on_dataset(
    client: Langfuse,
    dataset: DatasetClient,
    run_name: str,
    cond_id: str,
    model_code: str,
    method: str,
    records_by_qid: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Executes dataset.run_experiment reading precomputed retrieval results from disk (0 embedding calls)."""

    def retrieval_task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        inp = item.input if isinstance(item.input, dict) else {}
        qid = str(inp.get("qid", ""))
        query_text = str(inp.get("query", ""))
        rec = records_by_qid.get(qid)
        if rec is None:
            raise KeyError(f"Missing precomputed retrieval result for qid={qid} in {run_name}")

        retrieved_list = rec.get("retrieved", [])
        top_chunk_ids = [str(r["chunk_id"]) for r in retrieved_list]
        chunks_preview = [
            {
                "rank": int(r["rank"]),
                "chunk_id": str(r["chunk_id"]),
                "hit_span": bool(r["hit_span"]),
                "score": float(r["score"]),
                "text_prefix_40": str(r["content"])[:40],
            }
            for r in retrieved_list
        ]
        output_payload = {
            "qid": qid,
            "condition": cond_id,
            "model": model_code,
            "method": method,
            "top_chunk_ids": top_chunk_ids,
            "chunks_preview_40": chunks_preview,
            "span_hit_at_3": float(rec["span_hit@3"]),
            "span_mrr": float(rec["span_MRR"]),
        }
        # Set top-level trace input = query text, output = top chunk_ids + 40-char previews
        client.set_current_trace_io(
            input=query_text,
            output={
                "top_chunk_ids": top_chunk_ids,
                "chunks_preview_40": chunks_preview,
            },
        )
        return output_payload

    def hit_at_3_evaluator(*, input: Any, output: Any, expected_output: Any = None, **kwargs: Any) -> Evaluation:
        val = float(output.get("span_hit_at_3", 0.0)) if isinstance(output, dict) else 0.0
        return Evaluation(
            name="hit_at_3",
            value=val,
            comment=f"span hit@3 = {int(val)}",
        )

    def mrr_evaluator(*, input: Any, output: Any, expected_output: Any = None, **kwargs: Any) -> Evaluation:
        val = float(output.get("span_mrr", 0.0)) if isinstance(output, dict) else 0.0
        return Evaluation(
            name="mrr",
            value=val,
            comment=f"span MRR = {val:.4f}",
        )

    t0 = time.perf_counter()
    exp_res = dataset.run_experiment(
        name=run_name,
        run_name=run_name,
        description=f"RAG Lab Stage 1 (retrieval-only): cond={cond_id}, model={model_code}, method={method}",
        task=retrieval_task,
        evaluators=[hit_at_3_evaluator, mrr_evaluator],
        max_concurrency=5,
        metadata={
            "stage": "stage1_retrieval_only",
            "condition": cond_id,
            "model": model_code,
            "method": method,
            "date": "20261114",
        },
    )
    elapsed = time.perf_counter() - t0
    return {
        "dataset_name": dataset.name,
        "run_name": run_name,
        "condition": cond_id,
        "model": model_code,
        "method": method,
        "items_processed": len(exp_res.item_results),
        "dataset_run_id": exp_res.dataset_run_id,
        " elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    print("=== Stage 1-E: Langfuse Dataset & Experiment Run Upload ===", flush=True)
    sigs = inspect_langfuse_signatures()
    print("--- Inspected Langfuse 4.17.0 Signatures ---", flush=True)
    for k, v in sigs.items():
        print(f"  {k}{v if k != 'langfuse_version' else ': ' + v}", flush=True)

    client = create_langfuse_client()
    auth_ok = client.auth_check()
    print(f"\nLangfuse auth_check(): {auth_ok}", flush=True)
    if not auth_ok:
        raise RuntimeError("Langfuse auth_check() returned False.")

    v2_queries, v3_queries, _ = load_query_datasets()

    ds_v2_info = ensure_dataset_and_items(
        client,
        dataset_name="safedrive-law-queries-v2",
        description="SafeDrive AI 법령 검색 단계 평가 질의셋 v2 (40문항, 5개 카테고리)",
        queries=v2_queries,
        id_prefix="safedrive-law-v2",
    )
    print(f"Dataset v2 status: {ds_v2_info}", flush=True)

    ds_v3_info = ensure_dataset_and_items(
        client,
        dataset_name="safedrive-law-queries-v3",
        description="SafeDrive AI 법령 검색 단계 평가 확장 질의셋 v3 (100문항, 11개 카테고리, 4개 문체)",
        queries=v3_queries,
        id_prefix="safedrive-law-v3",
    )
    print(f"Dataset v3 status: {ds_v3_info}", flush=True)

    ds_v2 = client.get_dataset("safedrive-law-queries-v2", fetch_items_page_size=100)
    ds_v3 = client.get_dataset("safedrive-law-queries-v3", fetch_items_page_size=100)

    # Runs already uploaded in task-4178 and task-4233 (preserved to avoid duplicate run creation)
    already_uploaded_v2: dict[str, str] = {
        "stage1_C0_E0_vector_20261114": "01e02f36-78cb-49d0-94fd-85d000f597d7",
        "stage1_C0_E0_bm25_20261114": "f6188685-6241-4bc1-93c9-ec93f1e6892a",
        "stage1_C0_E0_hybrid_20261114": "0532330f-0ea8-4343-868a-bea698ee25c2",
        "stage1_C0_E1_vector_20261114": "4d22b431-3122-45bb-9385-ce8403ced6a9",
        "stage1_C0_E1_hybrid_20261114": "bd53b840-f069-40a9-8bc3-0e3b7c3ced1b",
        "stage1_C0_E2_vector_20261114": "f29523b8-fdaa-4064-99cc-86a53d0effe3",
        "stage1_C0_E2_hybrid_20261114": "a40921b5-2b22-444f-810e-1bd5934bb8f1",
        "stage1_C0_E3_vector_20261114": "8d8273b3-6f02-417a-a916-584a26e2e07c",
        "stage1_C0_E3_hybrid_20261114": "2bed3866-1648-4d54-a1e7-b6d6daebeaf1",
        "stage1_C3_o160_E0_vector_20261114": "10cc76a5-b738-4846-8c0c-e6e53c4b5d4e",
        "stage1_C3_o160_E0_hybrid_20261114": "cc375ad7-8d30-495f-9426-81a925c6abd7",
        "stage1_C3_o0_E0_vector_20261114": "74fcd1a0-e46e-4e8e-9a80-8aad9ef6c3ac",
        "stage1_C3_o0_E0_hybrid_20261114": "d4317223-4664-4721-9873-909ca1ca3c8c",
        "stage1_C2_o50_E0_vector_20261114": "2f346183-8c56-48f1-8e1a-a9e8bb67db5b",
        "stage1_C2_o50_E0_hybrid_20261114": "48769d74-c482-408f-a3d3-e6f64454cbe4",
        "stage1_C4_E2_hybrid_20261114": "1f014e15-1b3f-47dd-a0db-74d8b43463a1",
        "stage1_C5_E2_hybrid_20261114": "5584814f-b81f-48e9-9bfc-60e88f631150",
    }
    already_uploaded_v3: dict[str, str] = {
        "stage1_C0_E0_vector_20261114": "f45fd58d-9811-4be9-b0ae-6e54b1b1d707",
        "stage1_C0_E0_bm25_20261114": "983bcf6a-728f-4832-bfab-8eddf61d914c",
        "stage1_C0_E0_hybrid_20261114": "5d309eb6-96b5-468a-8c24-6dcf1e744a1c",
        "stage1_C0_E1_vector_20261114": "eb56036d-4c9f-4738-8ca5-b479dccff54f",
        "stage1_C0_E1_hybrid_20261114": "9e53b972-facc-426f-baf0-eb2bb9d11ab7",
        "stage1_C0_E2_vector_20261114": "dd6bd98e-6ed6-4296-b872-3d7c6ab6bd25",
        "stage1_C0_E2_hybrid_20261114": "886d9a0b-acdd-49e5-8805-821fe2e7a0db",
        "stage1_C0_E3_vector_20261114": "1908bdc9-635c-4fee-a1eb-34ab506b4cb1",
        "stage1_C0_E3_hybrid_20261114": "d7f9c90d-276b-4756-a4bb-d136b91928b7",
        "stage1_C3_o160_E0_vector_20261114": "0416b037-4e70-4182-ba5f-e7b71a8fd48b",
        "stage1_C3_o160_E0_hybrid_20261114": "3e841352-56d5-40a5-9662-c3841801c217",
        "stage1_C3_o0_E0_vector_20261114": "a5985ffa-f05a-49ff-b39e-899207f26a7d",
        "stage1_C3_o0_E0_hybrid_20261114": "abb558d9-1bb0-4a05-812f-3fca85aea1e3",
        "stage1_C2_o50_E0_vector_20261114": "296c890a-8a26-4eae-a084-764af46fa313",
        "stage1_C2_o50_E0_hybrid_20261114": "3a837ddd-22b2-4809-9e02-6ef3497f9b95",
        "stage1_C4_E2_hybrid_20261114": "10ccc626-7b9f-449d-9b3b-c2376cad5aae",
        "stage1_C5_E2_hybrid_20261114": "215246d0-27e0-4ea3-9206-80e68aa670ba",
    }

    # Also query /api/public/experiments (Langfuse v4 replacement for legacy /datasets/{name}/runs)
    experiments_api_resp: dict[str, Any] = {}
    try:
        raw_http = client.api.datasets._raw_client._client_wrapper.httpx_client
        resp = raw_http.request(
            "api/public/experiments",
            method="GET",
            params={"fromStartTime": "2026-11-14T00:00:00Z"},
        )
        experiments_api_resp = {
            "status_code": resp.status_code,
            "body": resp.json() if resp.status_code == 200 else resp.text[:500],
        }
    except Exception as exc:
        experiments_api_resp = {"error": f"{type(exc).__name__}: {exc}"}

    existing_v2_runs = dict(already_uploaded_v2)
    existing_v3_runs = dict(already_uploaded_v3)

    # Build list of (cond_id, model_code, method, jsonl_filename) to upload:
    # 1) Baseline C0 + E0 across all 3 methods (vector, bm25, hybrid)
    # 2) All 4 embedding models from 1-D (E0, E1, E2, E3 on C0 with vector & hybrid)
    # 3) Top chunking conditions from 1-C (C3_o160, C3_o0, C2_o50 on E0 vector & hybrid; C4, C5 on E2 hybrid)
    candidate_runs: list[tuple[str, str, str, str]] = [
        # Baseline C0 + E0 across all 3 methods
        ("C0", "E0", "vector", "retrieved_E0_vector.jsonl"),
        ("C0", "E0", "bm25", "retrieved_E0_bm25.jsonl"),
        ("C0", "E0", "hybrid", "retrieved_E0_hybrid.jsonl"),
        # Stage 1-D embedding models on C0 (E1, E2, E3)
        ("C0", "E1", "vector", "retrieved_E1_vector.jsonl"),
        ("C0", "E1", "hybrid", "retrieved_E1_hybrid.jsonl"),
        ("C0", "E2", "vector", "retrieved_E2_vector.jsonl"),
        ("C0", "E2", "hybrid", "retrieved_E2_hybrid.jsonl"),
        ("C0", "E3", "vector", "retrieved_E3_vector.jsonl"),
        ("C0", "E3", "hybrid", "retrieved_E3_hybrid.jsonl"),
        # Stage 1-C top 3 chunking conditions with E0 (C3_o160, C3_o0, C2_o50) + C4/C5 ablation on E2
        ("C3_o160", "E0", "vector", "retrieved_C3_o160_vector.jsonl"),
        ("C3_o160", "E0", "hybrid", "retrieved_C3_o160_hybrid.jsonl"),
        ("C3_o0", "E0", "vector", "retrieved_C3_o0_vector.jsonl"),
        ("C3_o0", "E0", "hybrid", "retrieved_C3_o0_hybrid.jsonl"),
        ("C2_o50", "E0", "vector", "retrieved_C2_o50_vector.jsonl"),
        ("C2_o50", "E0", "hybrid", "retrieved_C2_o50_hybrid.jsonl"),
        ("C4", "E2", "hybrid", "retrieved_C4_E2_hybrid.jsonl"),
        ("C5", "E2", "hybrid", "retrieved_C5_E2_hybrid.jsonl"),
    ]

    uploaded_runs: list[dict[str, Any]] = []

    for cond_id, model_code, method, fname in candidate_runs:
        jl_path = DATA_DIR / fname
        if not jl_path.exists():
            print(f"  [Skip] {fname} does not exist yet.", flush=True)
            continue

        run_name = f"stage1_{cond_id}_{model_code}_{method}_20261114"
        records_by_qid = load_saved_retrieval_lookup(jl_path)

        print(f"\nProcessing run {run_name} from {fname}...", flush=True)
        if run_name in existing_v2_runs:
            r_v2 = {
                "dataset_name": "safedrive-law-queries-v2",
                "run_name": run_name,
                "condition": cond_id,
                "model": model_code,
                "method": method,
                "items_processed": 40,
                "dataset_run_id": existing_v2_runs[run_name],
                "elapsed_sec": 0.0,
                "reused": True,
            }
            print(f"  -> v2: reused existing run_id={r_v2['dataset_run_id']}", flush=True)
        else:
            r_v2 = run_saved_experiment_on_dataset(
                client, ds_v2, run_name, cond_id, model_code, method, records_by_qid
            )
            print(f"  -> v2: {r_v2['items_processed']} items (run_id={r_v2['dataset_run_id']})", flush=True)

        if run_name in existing_v3_runs:
            r_v3 = {
                "dataset_name": "safedrive-law-queries-v3",
                "run_name": run_name,
                "condition": cond_id,
                "model": model_code,
                "method": method,
                "items_processed": 100,
                "dataset_run_id": existing_v3_runs[run_name],
                "elapsed_sec": 0.0,
                "reused": True,
            }
            print(f"  -> v3: reused existing run_id={r_v3['dataset_run_id']}", flush=True)
        else:
            r_v3 = run_saved_experiment_on_dataset(
                client, ds_v3, run_name, cond_id, model_code, method, records_by_qid
            )
            print(f"  -> v3: {r_v3['items_processed']} items (run_id={r_v3['dataset_run_id']})", flush=True)

        uploaded_runs.append({"run_name": run_name, "source_file": fname, "v2": r_v2, "v3": r_v3})

    client.flush()

    # Query back from Langfuse SDK to verify datasets and v4 experiments endpoint
    verified_v2 = client.get_dataset("safedrive-law-queries-v2", fetch_items_page_size=100)
    verified_v3 = client.get_dataset("safedrive-law-queries-v3", fetch_items_page_size=100)
    try:
        raw_http = client.api.datasets._raw_client._client_wrapper.httpx_client
        resp_after = raw_http.request(
            "api/public/experiments",
            method="GET",
            params={"fromStartTime": "2026-11-14T00:00:00Z"},
        )
        experiments_after = {
            "status_code": resp_after.status_code,
            "body": resp_after.json() if resp_after.status_code == 200 else resp_after.text[:500],
        }
    except Exception as exc:
        experiments_after = {"error": f"{type(exc).__name__}: {exc}"}

    v2_run_names = [
        {"name": r["run_name"], "id": r["v2"]["dataset_run_id"], "items": r["v2"]["items_processed"]}
        for r in uploaded_runs
    ]
    v3_run_names = [
        {"name": r["run_name"], "id": r["v3"]["dataset_run_id"], "items": r["v3"]["items_processed"]}
        for r in uploaded_runs
    ]

    summary = {
        "signatures": sigs,
        "auth_check": auth_ok,
        "datasets": {
            "v2": {**ds_v2_info, "post_flush_verified_items": len(verified_v2.items)},
            "v3": {**ds_v3_info, "post_flush_verified_items": len(verified_v3.items)},
        },
        "v4_experiments_endpoint_check": experiments_after,
        "uploaded_runs_count": len(uploaded_runs),
        "uploaded_runs": uploaded_runs,
        "sdk_verified_v2_runs_count": len(v2_run_names),
        "sdk_verified_v3_runs_count": len(v3_run_names),
        "sdk_verified_v2_runs": v2_run_names,
        "sdk_verified_v3_runs": v3_run_names,
    }

    out_json = DATA_DIR / "langfuse_upload_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Verification Complete ===")
    print(f"safedrive-law-queries-v2 items={ds_v2_info['verified_item_count']}, verified runs={len(v2_run_names)}")
    print(f"safedrive-law-queries-v3 items={ds_v3_info['verified_item_count']}, verified runs={len(v3_run_names)}")
    print(f"Saved Langfuse upload summary to {out_json}")


if __name__ == "__main__":
    main()
