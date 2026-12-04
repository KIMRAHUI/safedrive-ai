"""Stage 0: Environment verification, 1-time JEV models check, and v2 baseline reproduction."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag.scope import EXPECTED_SCOPED_COUNT, filter_scoped_chunks, is_in_kb_scope
from eval.rag_eval import run_evaluation


def load_env_safely() -> dict[str, str]:
    """Loads .env key-values into memory without printing values."""
    merged: dict[str, str] = {}
    for p in (ROOT_DIR / ".env", BACKEND_DIR / ".env"):
        if p.exists():
            raw = dotenv_values(p)
            for k, v in raw.items():
                if k and v is not None:
                    merged[k] = str(v).strip()
    return merged


def check_jev_models_once(env_map: dict[str, str]) -> dict[str, Any]:
    """Calls GET {JEV_BASE_URL}/v1/models exactly once (no retries) and extracts status_code and model names only."""
    base_url = (env_map.get("JEV_BASE_URL") or "").rstrip("/")
    api_key = env_map.get("JEV_API_KEY") or ""
    if not base_url or not api_key:
        return {
            "called": False,
            "status_code": None,
            "models": [],
            "error": "MissingJEVConfig",
        }

    url = f"{base_url}/v1/models" if not base_url.endswith("/v1") else f"{base_url}/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, headers=headers)
        status_code = resp.status_code
        model_names: list[str] = []
        if status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                for item in data["data"]:
                    if isinstance(item, dict) and "id" in item:
                        model_names.append(str(item["id"]))
                    elif isinstance(item, str):
                        model_names.append(item)
            elif isinstance(data, dict) and isinstance(data.get("models"), list):
                for item in data["models"]:
                    if isinstance(item, dict) and ("id" in item or "name" in item):
                        model_names.append(str(item.get("id") or item.get("name")))
                    elif isinstance(item, str):
                        model_names.append(item)
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and ("id" in item or "name" in item):
                        model_names.append(str(item.get("id") or item.get("name")))
                    elif isinstance(item, str):
                        model_names.append(item)
        return {
            "called": True,
            "endpoint_path": "/v1/models",
            "status_code": status_code,
            "models": model_names,
            "error": None if status_code == 200 else f"HTTPStatus_{status_code}",
        }
    except Exception as exc:
        return {
            "called": True,
            "endpoint_path": "/v1/models",
            "status_code": None,
            "models": [],
            "error": type(exc).__name__,
        }


def inspect_corpus_scope() -> dict[str, Any]:
    """Reads data/law/chunks/law_chunks.jsonl and verifies scope filtering via app.rag.scope."""
    chunks_path = ROOT_DIR / "data" / "law" / "chunks" / "law_chunks.jsonl"
    raw_bytes = chunks_path.read_bytes()
    chunks_md5 = hashlib.md5(raw_bytes).hexdigest()
    all_chunks = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    scoped_chunks = filter_scoped_chunks(all_chunks)

    by_law_all: dict[str, int] = {}
    by_law_scoped: dict[str, int] = {}
    for c in all_chunks:
        lid = c.get("law_id", "unknown")
        art = c.get("article_no", "")
        key = f"{lid}:annex8" if art == "별표8" else lid
        by_law_all[key] = by_law_all.get(key, 0) + 1
        if is_in_kb_scope(c):
            by_law_scoped[key] = by_law_scoped.get(key, 0) + 1

    return {
        "chunks_path": str(chunks_path.relative_to(ROOT_DIR)),
        "chunks_md5": chunks_md5,
        "total_chunks": len(all_chunks),
        "scoped_chunks": len(scoped_chunks),
        "expected_scoped_count": EXPECTED_SCOPED_COUNT,
        "by_law_all": by_law_all,
        "by_law_scoped": by_law_scoped,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    exp_dir = ROOT_DIR / "docs" / "experiments" / "rag_lab_20261114"
    data_dir = exp_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    env_map = load_env_safely()
    target_env_keys = [
        "GEMINI_API_KEY",
        "GEMINI_EMBED_MODEL",
        "HF_TOKEN",
        "OLLAMA_HOST",
        "JEV_BASE_URL",
        "JEV_API_KEY",
        "PAID_LLM_BUDGET_USD",
        "PAID_LLM_MAX_CALLS",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_HOST",
    ]
    env_presence = {k: bool(env_map.get(k)) for k in target_env_keys}

    print("=== [Stage 0-1] .env Key Existence Check (Values Hidden) ===")
    for k, present in env_presence.items():
        print(f"  {k}: present={present}")

    print("\n=== [Stage 0-2] 1-Time JEV /v1/models Check ===")
    jev_result = check_jev_models_once(env_map)
    print(json.dumps(jev_result, ensure_ascii=False, indent=2))

    print("\n=== [Stage 0-3] Corpus Scope Filter Verification ===")
    scope_info = inspect_corpus_scope()
    print(json.dumps(scope_info, ensure_ascii=False, indent=2))

    print("\n=== [Stage 0-4] Reproducing Baseline on eval/datasets/law_queries_v2.jsonl ===")
    v2_path = ROOT_DIR / "eval" / "datasets" / "law_queries_v2.jsonl"
    buf = io.StringIO()
    with redirect_stdout(buf):
        report_data = run_evaluation(str(v2_path))
    baseline_stdout = buf.getvalue()

    baseline_log_path = data_dir / "stage0_baseline_v2.log"
    baseline_log_path.write_text(baseline_stdout, encoding="utf-8")
    print(baseline_stdout)
    print(f"[STAGE 0] Saved baseline log to: {baseline_log_path}")

    summary_out = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "env_presence": env_presence,
        "jev_models_check": jev_result,
        "corpus_scope": scope_info,
        "baseline_v2_summary_metrics": report_data["summary_metrics"],
        "baseline_v2_bundle_comparison": report_data["bundle_comparison"],
        "baseline_v2_category_metrics": report_data["category_metrics"],
        "baseline_log_path": str(baseline_log_path),
    }
    summary_json_path = data_dir / "stage0_summary.json"
    summary_json_path.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
