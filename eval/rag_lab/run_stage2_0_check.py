"""Stage 2-0: Preparation & 1-call smoke test for each of the 5 generator models (<= 5 calls total).

Verifies:
1. Dependency versions (langgraph 1.2.14, langchain-core 1.6.7, langchain 1.4.3, langfuse 4.17.0 unchanged).
2. Prompt file hashes in eval/rag_lab/prompts/.
3. 1-time test call per generator model on v2 q01 with C0+E0 hybrid Top-5 context:
   - Model 1: Gemini service draft model (from backend/app/config.py) via langchain-google-genai
   - Model 2: Groq openai/gpt-oss-120b via langchain-groq (capturing x-ratelimit-* headers)
   - Model 3: Groq llama-3.3-70b-versatile via langchain-groq (capturing x-ratelimit-* headers)
   - Model 4: EXAONE k-exaone_v2.5 via langchain-openai ChatOpenAI (reasoning_effort="low", max_tokens)
   - Model 5: Local Ollama qwen3:4b via langchain-ollama ChatOllama (reasoning=False)
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from eval.rag_lab.rag_metrics import (
    extract_text_from_lc_content,
    get_all_prompt_hashes,
    parse_rag_json_response,
)


def load_env_safely() -> dict[str, str]:
    merged: dict[str, str] = {}
    for p in (ROOT_DIR / ".env", BACKEND_DIR / ".env"):
        if p.exists():
            raw = dotenv_values(p)
            for k, v in raw.items():
                if k and v is not None:
                    merged[k] = str(v).strip()
    return merged


def format_context_chunks(chunks: list[dict[str, Any]], k: int = 5) -> str:
    lines: list[str] = []
    for idx, ch in enumerate(chunks[:k], start=1):
        cid = ch.get("chunk_id", "")
        content = ch.get("content", "")
        lines.append(f"[{idx}] chunk_id=\"{cid}\"\n{content}")
    return "\n\n".join(lines)


def extract_lc_usage(ai_msg: Any) -> dict[str, Any]:
    usage_meta = getattr(ai_msg, "usage_metadata", None) or {}
    resp_meta = getattr(ai_msg, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}

    input_tokens = usage_meta.get("input_tokens") or token_usage.get("prompt_tokens") or resp_meta.get("prompt_eval_count") or 0
    output_tokens = usage_meta.get("output_tokens") or token_usage.get("completion_tokens") or resp_meta.get("eval_count") or 0
    total_tokens = usage_meta.get("total_tokens") or token_usage.get("total_tokens") or (int(input_tokens) + int(output_tokens))

    details = usage_meta.get("output_token_details") or token_usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning") or details.get("reasoning_tokens") or 0

    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "reasoning_tokens": int(reasoning_tokens),
        "total_tokens": int(total_tokens),
        "raw_usage_metadata": dict(usage_meta) if isinstance(usage_meta, dict) else str(usage_meta),
    }


def make_header_capturing_client(captured_headers: list[dict[str, str]]) -> httpx.Client:
    def _on_response(response: httpx.Response) -> None:
        interesting: dict[str, str] = {"status_code": str(response.status_code)}
        for k, v in response.headers.items():
            kl = k.lower()
            if (
                kl.startswith("x-ratelimit")
                or kl.startswith("retry-after")
                or "cost" in kl
                or "quota" in kl
                or "credit" in kl
                or "balance" in kl
                or "usage" in kl
                or kl.startswith("x-groq")
                or kl.startswith("x-exaone")
                or kl.startswith("x-request-id")
            ):
                interesting[kl] = v
        captured_headers.append(interesting)

    return httpx.Client(timeout=60.0, event_hooks={"response": [_on_response]})


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    env_map = load_env_safely()
    exp_dir = ROOT_DIR / "docs" / "experiments" / "rag_lab_20261114"
    data_dir = exp_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dependency versions check
    pkg_names = [
        "langgraph",
        "langchain-core",
        "langchain",
        "langfuse",
        "langchain-google-genai",
        "langchain-groq",
        "langchain-openai",
        "langchain-ollama",
    ]
    versions = {p: importlib_metadata.version(p) for p in pkg_names}
    print("=== [Stage 2-0] Dependency Versions ===")
    print(json.dumps(versions, indent=2))

    # 2. Prompt hashes
    prompt_hashes = get_all_prompt_hashes()
    print("\n=== [Stage 2-0] Prompt Hashes ===")
    print(json.dumps(prompt_hashes, ensure_ascii=False, indent=2))

    # 3. Load q01 from retrieved_E0_hybrid.jsonl (0 embedding API calls)
    ret_hybrid_path = data_dir / "retrieved_E0_hybrid.jsonl"
    first_row = json.loads(ret_hybrid_path.read_text(encoding="utf-8").splitlines()[0])
    query_text = first_row["query"]
    top5_chunks = first_row["retrieved"][:5]
    context_str = format_context_chunks(top5_chunks, k=5)

    sys_prompt = (ROOT_DIR / "eval" / "rag_lab" / "prompts" / "rag_r2_system.md").read_text(encoding="utf-8")
    user_prompt = f"[질의]\n{query_text}\n\n[검색된 법령 컨텍스트 (Top-5)]\n{context_str}"
    messages = [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]

    gemini_draft_model = settings.require_gemini_draft_model()
    exaone_base_url_raw = (env_map.get("EXAONE_BASE_URL") or "").rstrip("/")
    exaone_base_url = exaone_base_url_raw if exaone_base_url_raw.endswith("/v1") else f"{exaone_base_url_raw}/v1"

    if "--refresh-local-only" in sys.argv and (data_dir / "stage2_0_check.json").exists():
        existing = json.loads((data_dir / "stage2_0_check.json").read_text(encoding="utf-8"))
        results = existing.get("models_smoke_test", {})
        # Re-parse gemini_draft from existing raw_content (0 API calls)
        if "gemini_draft" in results and "raw_content" in results["gemini_draft"]:
            raw_g = results["gemini_draft"]["raw_content"]
            txt_g = extract_text_from_lc_content(raw_g)
            parsed_g, err_g = parse_rag_json_response(txt_g)
            results["gemini_draft"]["extracted_text"] = txt_g
            results["gemini_draft"]["parse_ok"] = parsed_g is not None
            results["gemini_draft"]["parse_error"] = err_g
            results["gemini_draft"]["parsed"] = parsed_g

        # Keep first qwen3:4b attempt without format="json" for lab_log transparency
        if "ollama_qwen3_4b" in results:
            results["ollama_qwen3_4b_no_json_format"] = results["ollama_qwen3_4b"]

        print("\n--- Re-testing [5/5] Local Ollama (qwen3:4b, reasoning=False, format='json') ---")
        t0 = time.perf_counter()
        llm_ollama = ChatOllama(
            model="qwen3:4b",
            base_url=env_map.get("OLLAMA_HOST") or "http://localhost:11434",
            temperature=0.0,
            num_predict=512,
            reasoning=False,
            format="json",
        )
        resp_ollama = llm_ollama.invoke(messages)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_content = extract_text_from_lc_content(resp_ollama.content)
        parsed, err = parse_rag_json_response(raw_content)
        usage = extract_lc_usage(resp_ollama)
        results["ollama_qwen3_4b"] = {
            "provider": "langchain-ollama",
            "model": "qwen3:4b",
            "temperature": 0.0,
            "num_predict": 512,
            "reasoning": False,
            "format": "json",
            "status": "ok",
            "latency_ms": lat_ms,
            "usage": usage,
            "parse_ok": parsed is not None,
            "parse_error": err,
            "parsed": parsed,
            "raw_content": raw_content,
        }
        print(json.dumps(results[" gemini_draft" if " gemini_draft" in results else "gemini_draft"], ensure_ascii=False, indent=2))
        print(json.dumps(results["ollama_qwen3_4b"], ensure_ascii=False, indent=2))
        existing["models_smoke_test"] = results
        existing["prompt_hashes"] = prompt_hashes
        existing["dependency_versions"] = versions
        (data_dir / "stage2_0_check.json").write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[Stage 2-0] Refreshed local/cached results in: {data_dir / 'stage2_0_check.json'}")
        return

    results: dict[str, Any] = {}

    # Model 1: Gemini service draft model
    print(f"\n--- Testing [1/5] Gemini ({gemini_draft_model}) ---")
    t0 = time.perf_counter()
    try:
        llm_gemini = ChatGoogleGenerativeAI(
            model=gemini_draft_model,
            google_api_key=env_map.get("GEMINI_API_KEY"),
            temperature=0.0,
            max_output_tokens=512,
            max_retries=1,
        )
        resp_gemini = llm_gemini.invoke(messages)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_content = resp_gemini.content if isinstance(resp_gemini.content, str) else json.dumps(resp_gemini.content, ensure_ascii=False)
        parsed, err = parse_rag_json_response(raw_content)
        usage = extract_lc_usage(resp_gemini)
        results["gemini_draft"] = {
            "provider": "langchain-google-genai",
            "model": gemini_draft_model,
            "temperature": 0.0,
            "max_output_tokens": 512,
            "status": "ok",
            "latency_ms": lat_ms,
            "usage": usage,
            "parse_ok": parsed is not None,
            "parse_error": err,
            "parsed": parsed,
            "raw_content": raw_content,
        }
    except Exception as exc:
        results["gemini_draft"] = {
            "provider": "langchain-google-genai",
            "model": gemini_draft_model,
            "status": "error",
            "error_type": type(exc).__name__,
            "error_msg": str(exc)[:300],
        }
    print(json.dumps(results["gemini_draft"], ensure_ascii=False, indent=2))

    # Model 2: Groq openai/gpt-oss-120b
    print("\n--- Testing [2/5] Groq (openai/gpt-oss-120b) ---")
    groq_headers_120b: list[dict[str, str]] = []
    t0 = time.perf_counter()
    try:
        with make_header_capturing_client(groq_headers_120b) as hclient:
            llm_groq_120b = ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=env_map.get("GROQ_API_KEY"),
                temperature=0.0,
                max_tokens=1024,
                max_retries=0,
                http_client=hclient,
            )
            resp_g120 = llm_groq_120b.invoke(messages)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_content = str(resp_g120.content)
        parsed, err = parse_rag_json_response(raw_content)
        usage = extract_lc_usage(resp_g120)
        results["groq_gpt_oss_120b"] = {
            "provider": "langchain-groq",
            "model": "openai/gpt-oss-120b",
            "temperature": 0.0,
            "max_tokens": 1024,
            "status": "ok",
            "latency_ms": lat_ms,
            "usage": usage,
            "ratelimit_headers": groq_headers_120b[-1] if groq_headers_120b else {},
            "parse_ok": parsed is not None,
            "parse_error": err,
            "parsed": parsed,
            "raw_content": raw_content,
        }
    except Exception as exc:
        results["groq_gpt_oss_120b"] = {
            "provider": "langchain-groq",
            "model": "openai/gpt-oss-120b",
            "status": "error",
            "error_type": type(exc).__name__,
            "error_msg": str(exc)[:300],
            "ratelimit_headers": groq_headers_120b[-1] if groq_headers_120b else {},
        }
    print(json.dumps(results["groq_gpt_oss_120b"], ensure_ascii=False, indent=2))

    # Model 3: Groq llama-3.3-70b-versatile
    print("\n--- Testing [3/5] Groq (llama-3.3-70b-versatile) ---")
    groq_headers_llama: list[dict[str, str]] = []
    t0 = time.perf_counter()
    try:
        with make_header_capturing_client(groq_headers_llama) as hclient:
            llm_groq_llama = ChatGroq(
                model="llama-3.3-70b-versatile",
                api_key=env_map.get("GROQ_API_KEY"),
                temperature=0.0,
                max_tokens=512,
                max_retries=0,
                http_client=hclient,
            )
            resp_gllama = llm_groq_llama.invoke(messages)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_content = str(resp_gllama.content)
        parsed, err = parse_rag_json_response(raw_content)
        usage = extract_lc_usage(resp_gllama)
        results["groq_llama_3_3_70b"] = {
            "provider": "langchain-groq",
            "model": "llama-3.3-70b-versatile",
            "temperature": 0.0,
            "max_tokens": 512,
            "status": "ok",
            "latency_ms": lat_ms,
            "usage": usage,
            "ratelimit_headers": groq_headers_llama[-1] if groq_headers_llama else {},
            "parse_ok": parsed is not None,
            "parse_error": err,
            "parsed": parsed,
            "raw_content": raw_content,
        }
    except Exception as exc:
        results["groq_llama_3_3_70b"] = {
            "provider": "langchain-groq",
            "model": "llama-3.3-70b-versatile",
            "status": "error",
            "error_type": type(exc).__name__,
            "error_msg": str(exc)[:300],
            "ratelimit_headers": groq_headers_llama[-1] if groq_headers_llama else {},
        }
    print(json.dumps(results["groq_llama_3_3_70b"], ensure_ascii=False, indent=2))

    # Model 4: EXAONE k-exaone_v2.5
    print(f"\n--- Testing [4/5] EXAONE (k-exaone_v2.5, base_url={exaone_base_url}) ---")
    exaone_headers: list[dict[str, str]] = []
    t0 = time.perf_counter()
    try:
        with make_header_capturing_client(exaone_headers) as hclient:
            llm_exaone = ChatOpenAI(
                base_url=exaone_base_url,
                api_key=env_map.get("EXAONE_API_KEY"),
                model="k-exaone_v2.5",
                temperature=0.0,
                max_tokens=1024,
                reasoning_effort="low",
                max_retries=0,
                http_client=hclient,
            )
            resp_exaone = llm_exaone.invoke(messages)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_content = str(resp_exaone.content)
        parsed, err = parse_rag_json_response(raw_content)
        usage = extract_lc_usage(resp_exaone)
        results["exaone_k_v2_5"] = {
            "provider": "langchain-openai",
            "base_url": exaone_base_url,
            "model": "k-exaone_v2.5",
            "temperature": 0.0,
            "max_tokens": 1024,
            "reasoning_effort": "low",
            "status": "ok",
            "latency_ms": lat_ms,
            "usage": usage,
            "response_headers": exaone_headers[-1] if exaone_headers else {},
            "response_metadata": getattr(resp_exaone, "response_metadata", {}),
            "parse_ok": parsed is not None,
            "parse_error": err,
            "parsed": parsed,
            "raw_content": raw_content,
        }
    except Exception as exc:
        results["exaone_k_v2_5"] = {
            "provider": "langchain-openai",
            "base_url": exaone_base_url,
            "model": "k-exaone_v2.5",
            "status": "error",
            "error_type": type(exc).__name__,
            "error_msg": str(exc)[:300],
            "response_headers": exaone_headers[-1] if exaone_headers else {},
        }
    print(json.dumps(results["exaone_k_v2_5"], ensure_ascii=False, indent=2))

    # Model 5: Local Ollama qwen3:4b (reasoning=False)
    print("\n--- Testing [5/5] Local Ollama (qwen3:4b, reasoning=False) ---")
    t0 = time.perf_counter()
    try:
        llm_ollama = ChatOllama(
            model="qwen3:4b",
            base_url=env_map.get("OLLAMA_HOST") or "http://localhost:11434",
            temperature=0.0,
            num_predict=512,
            reasoning=False,
        )
        resp_ollama = llm_ollama.invoke(messages)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_content = str(resp_ollama.content)
        parsed, err = parse_rag_json_response(raw_content)
        usage = extract_lc_usage(resp_ollama)
        results["ollama_qwen3_4b"] = {
            "provider": "langchain-ollama",
            "model": "qwen3:4b",
            "temperature": 0.0,
            "num_predict": 512,
            "reasoning": False,
            "status": "ok",
            "latency_ms": lat_ms,
            "usage": usage,
            "parse_ok": parsed is not None,
            "parse_error": err,
            "parsed": parsed,
            "raw_content": raw_content,
        }
    except Exception as exc:
        results["ollama_qwen3_4b"] = {
            "provider": "langchain-ollama",
            "model": "qwen3:4b",
            "status": "error",
            "error_type": type(exc).__name__,
            "error_msg": str(exc)[:300],
        }
    print(json.dumps(results["ollama_qwen3_4b"], ensure_ascii=False, indent=2))

    out_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dependency_versions": versions,
        "prompt_hashes": prompt_hashes,
        "test_query_qid": first_row["qid"],
        "test_query": query_text,
        "models_smoke_test": results,
    }
    out_path = data_dir / "stage2_0_check.json"
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Stage 2-0] Saved check output to: {out_path}")


if __name__ == "__main__":
    main()
