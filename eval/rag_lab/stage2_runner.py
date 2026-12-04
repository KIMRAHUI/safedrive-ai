"""Stage 2 execution engine: model wrappers, rate-limit/quota guards, disk cache, and CSV/JSON exporters."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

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
from app.rag.scope import filter_scoped_chunks
from eval.rag_lab.chunking import build_canonical_articles, build_condition_documents
from eval.rag_lab.rag_graph import (
    RAGGraphState,
    build_rag_langgraph,
    make_experiment_langgraph_config,
)
from eval.rag_lab.rag_metrics import (
    extract_text_from_lc_content,
    parse_rag_json_response,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
EXP_DIR = ROOT_DIR / "docs" / "experiments" / "rag_lab_20261114"
DATA_DIR = EXP_DIR / "data"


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


def extract_lc_usage(ai_msg: Any) -> dict[str, int]:
    usage_meta = getattr(ai_msg, "usage_metadata", None) or {}
    resp_meta = getattr(ai_msg, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}

    input_tokens = (
        usage_meta.get("input_tokens")
        or token_usage.get("prompt_tokens")
        or resp_meta.get("prompt_eval_count")
        or 0
    )
    output_tokens = (
        usage_meta.get("output_tokens")
        or token_usage.get("completion_tokens")
        or resp_meta.get("eval_count")
        or 0
    )
    total_tokens = (
        usage_meta.get("total_tokens")
        or token_usage.get("total_tokens")
        or (int(input_tokens) + int(output_tokens))
    )

    details = (
        usage_meta.get("output_token_details")
        or token_usage.get("completion_tokens_details")
        or {}
    )
    reasoning_tokens = details.get("reasoning") or details.get("reasoning_tokens") or 0

    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "reasoning_tokens": int(reasoning_tokens),
        "total_tokens": int(total_tokens),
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


class QuotaOrModelStopError(RuntimeError):
    """Raised when an API quota, 404 model_not_found, 402/429, or daily call cap is reached."""


@dataclass
class CorpusAndRetrievalStore:
    """Holds C0 corpus span metadata and cached E0 retrieval results with 0 new embedding calls."""

    chunk_lookup: dict[str, dict[str, Any]]
    gold_spans_by_id: dict[str, dict[str, Any]]
    retrieved_by_method: dict[str, dict[str, dict[str, Any]]]
    queries_v2: list[dict[str, Any]]
    queries_v3: list[dict[str, Any]]
    new_embedding_calls: int = 0

    @classmethod
    def load(cls) -> CorpusAndRetrievalStore:
        chunks_path = ROOT_DIR / "data" / "law" / "chunks" / "law_chunks.jsonl"
        all_raw_chunks = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        scoped_chunks = filter_scoped_chunks(all_raw_chunks)
        articles, gold_spans_by_id = build_canonical_articles(scoped_chunks)
        c0_docs = build_condition_documents("C0", scoped_chunks, articles, gold_spans_by_id)

        chunk_lookup: dict[str, dict[str, Any]] = {}
        for doc in c0_docs:
            meta = dict(doc.metadata)
            meta["content"] = doc.page_content
            chunk_lookup[str(meta["chunk_id"])] = meta

        retrieved_by_method: dict[str, dict[str, dict[str, Any]]] = {"hybrid": {}, "vector": {}}
        queries_v2: list[dict[str, Any]] = []
        queries_v3: list[dict[str, Any]] = []

        for method in ("hybrid", "vector"):
            ret_path = DATA_DIR / f"retrieved_E0_{method}.jsonl"
            if not ret_path.exists():
                raise RuntimeError(
                    f"Missing cached retrieval file {ret_path}; stopping to prevent new embedding API calls."
                )
            for line in ret_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = str(row["qid"])
                retrieved_by_method[method][qid] = row
                if method == "hybrid":
                    if row.get("dataset") == "v2":
                        queries_v2.append(row)
                    elif row.get("dataset") == "v3":
                        queries_v3.append(row)

        return cls(
            chunk_lookup=chunk_lookup,
            gold_spans_by_id=gold_spans_by_id,
            retrieved_by_method=retrieved_by_method,
            queries_v2=queries_v2,
            queries_v3=queries_v3,
            new_embedding_calls=0,
        )

    def retrieve(self, qid: str, method: str, top_k: int) -> list[dict[str, Any]]:
        if method == "none" or top_k <= 0:
            return []
        method_map = self.retrieved_by_method.get(method)
        if not method_map or qid not in method_map:
            raise RuntimeError(
                f"Query {qid} not found in cached E0 {method} retrieval results; refusing network embedding call."
            )
        raw_list = method_map[qid].get("retrieved", [])[:top_k]
        enriched: list[dict[str, Any]] = []
        for item in raw_list:
            cid = str(item.get("chunk_id", ""))
            base_meta = self.chunk_lookup.get(cid, {})
            merged = dict(base_meta)
            merged.update(item)
            enriched.append(merged)
        return enriched


@dataclass
class Stage2ModelManager:
    """Manages LLM invocations across the 5 generator models with strict call/rate-limit guards."""

    env_map: dict[str, str]
    gemini_max_daily_calls: int = 300
    gemini_calls_used: int = 1  # 1 call used in Stage 2-0 check
    gemini_last_call_ts: float = 0.0
    exaone_max_probe_calls: int = 5
    exaone_calls_used: int = 0
    groq_ratelimit_logs: list[dict[str, Any]] = field(default_factory=list)
    exaone_probe_logs: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sys_prompt_r2 = (PROMPTS_DIR / "rag_r2_system.md").read_text(encoding="utf-8")
        self.retry_prompt_r3 = (PROMPTS_DIR / "rag_r3_retry.md").read_text(encoding="utf-8")
        self.sys_prompt_r0 = (PROMPTS_DIR / "rag_r0_closed_book.md").read_text(encoding="utf-8")
        self.gemini_draft_model = settings.require_gemini_draft_model()
        exaone_raw = (self.env_map.get("EXAONE_BASE_URL") or "").rstrip("/")
        self.exaone_base_url = exaone_raw if exaone_raw.endswith("/v1") else f"{exaone_raw}/v1"

    def get_model_metadata(self, model_key: str) -> dict[str, Any]:
        meta_map: dict[str, dict[str, Any]] = {
            "gemini_draft": {
                "model_key": "gemini_draft",
                "display_name": f"Gemini ({self.gemini_draft_model})",
                "model_version": self.gemini_draft_model,
                "wrapper": "langchain-google-genai (4.4.0)",
                "temperature": 0.0,
                "max_output_tokens": 512,
                "unit_cost_usd": 0.0,
            },
            "groq_gpt_oss_120b": {
                "model_key": "groq_gpt_oss_120b",
                "display_name": "Groq (openai/gpt-oss-120b)",
                "model_version": "openai/gpt-oss-120b",
                "wrapper": "langchain-groq (1.1.3)",
                "temperature": 0.0,
                "max_output_tokens": 1024,
                "reasoning_effort": "low",
                "unit_cost_usd": 0.0,
            },
            "groq_llama_3_3_70b": {
                "model_key": "groq_llama_3_3_70b",
                "display_name": "Groq (llama-3.3-70b-versatile)",
                "model_version": "llama-3.3-70b-versatile",
                "wrapper": "langchain-groq (1.1.3)",
                "temperature": 0.0,
                "max_output_tokens": 512,
                "unit_cost_usd": 0.0,
            },
            "exaone_k_v2_5": {
                "model_key": "exaone_k_v2_5",
                "display_name": "EXAONE (k-exaone_v2.5)",
                "model_version": "k-exaone_v2.5",
                "wrapper": "langchain-openai (1.6.7)",
                "temperature": 0.0,
                "max_output_tokens": 1024,
                "reasoning_effort": "low",
                "unit_cost_usd": 0.0,
            },
            "ollama_qwen3_4b": {
                "model_key": "ollama_qwen3_4b",
                "display_name": "Local Ollama (qwen3:4b)",
                "model_version": "qwen3:4b",
                "wrapper": "langchain-ollama (1.1.0)",
                "temperature": 0.0,
                "max_output_tokens": 512,
                "reasoning": False,
                "format": "json",
                "unit_cost_usd": 0.0,
            },
        }
        return meta_map[model_key]

    def _build_messages(
        self,
        state: RAGGraphState,
        is_r3_retry: bool,
        is_parse_retry: bool = False,
        prev_raw: str = "",
        parse_err: str | None = None,
    ) -> list[Any]:
        cond = state.get("condition", "R2")
        query_text = state.get("masked_query") or state.get("query", "")
        retrieved_chunks = state.get("retrieved_chunks", [])

        if cond == "R0":
            sys_msg = self.sys_prompt_r0
            user_msg = f"[질의]\n{query_text}"
        else:
            sys_msg = self.sys_prompt_r2
            ctx_str = format_context_chunks(retrieved_chunks, k=len(retrieved_chunks))
            user_msg = f"[질의]\n{query_text}\n\n[검색된 법령 컨텍스트 (Top-{len(retrieved_chunks)})]\n{ctx_str}"

        if is_r3_retry:
            ver = state.get("verification") or {}
            reasons = "; ".join(ver.get("failure_reasons", ["인용 검증 실패"]))
            allowed_ids = [str(ch.get("chunk_id")) for ch in retrieved_chunks if ch.get("chunk_id")]
            retry_instruction = self.retry_prompt_r3.format(
                failure_reason=reasons,
                allowed_chunk_ids=json.dumps(allowed_ids, ensure_ascii=False),
            )
            prev_parsed = state.get("parsed_response")
            prev_str = json.dumps(prev_parsed, ensure_ascii=False) if prev_parsed else prev_raw
            user_msg = f"{user_msg}\n\n[이전 응답]\n{prev_str}\n\n[검증 피드백]\n{retry_instruction}"

        if is_parse_retry:
            user_msg = (
                f"{user_msg}\n\n[JSON 파싱 오류 재시도 안내]\n"
                f"직전 응답에서 JSON 파싱 오류({parse_err})가 발생했습니다. "
                f"마크다운 코드블록이나 설명 없이 오직 {{\"answer\": \"...\", \"citations\": [...], \"abstain\": false}} 형식의 순수 JSON만 출력하십시오."
            )

        return [SystemMessage(content=sys_msg), HumanMessage(content=user_msg)]

    def _invoke_once(self, model_key: str, messages: list[Any], qid: str) -> dict[str, Any]:
        t0 = time.perf_counter()

        if model_key == "gemini_draft":
            last_exc: Exception | None = None
            for attempt in range(4):
                if self.gemini_calls_used + 1 > self.gemini_max_daily_calls:
                    raise QuotaOrModelStopError(
                        f"Gemini daily call cap ({self.gemini_max_daily_calls}) reached."
                    )
                # Respect 15 RPM free-tier rate limit (~4.2s interval between requests)
                elapsed_since_last = time.perf_counter() - self.gemini_last_call_ts
                if self.gemini_last_call_ts > 0 and elapsed_since_last < 4.2:
                    time.sleep(4.2 - elapsed_since_last)

                llm = ChatGoogleGenerativeAI(
                    model=self.gemini_draft_model,
                    google_api_key=self.env_map.get("GEMINI_API_KEY"),
                    temperature=0.0,
                    max_output_tokens=512,
                    max_retries=0,
                )
                t_call = time.perf_counter()
                self.gemini_last_call_ts = t_call
                try:
                    self.gemini_calls_used += 1
                    resp = llm.invoke(messages)
                    lat_ms = round((time.perf_counter() - t_call) * 1000.0, 2)
                    raw_text = extract_text_from_lc_content(resp.content)
                    usage = extract_lc_usage(resp)
                    return {
                        "raw_text": raw_text,
                        "latency_ms": lat_ms,
                        "usage": usage,
                        "headers": {},
                    }
                except Exception as exc:
                    msg = str(exc)
                    # If daily quota is exhausted, stop immediately without retry
                    if "PerDay" in msg or "per_day" in msg.lower() or "Daily" in msg:
                        raise QuotaOrModelStopError(
                            f"Gemini daily quota exhausted: {type(exc).__name__}: {msg[:250]}"
                        ) from exc
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                        last_exc = exc
                        if attempt < 3:
                            time.sleep(10.0 * (attempt + 1))
                            continue
                        raise QuotaOrModelStopError(
                            f"Gemini rate limit/unavailable after 3 retries: {type(exc).__name__}: {msg[:250]}"
                        ) from exc
                    raise
            raise QuotaOrModelStopError(f"Gemini call failed: {last_exc}")

        if model_key in ("groq_gpt_oss_120b", "groq_llama_3_3_70b"):
            groq_model = "openai/gpt-oss-120b" if model_key == "groq_gpt_oss_120b" else "llama-3.3-70b-versatile"
            max_tok = 1024 if model_key == "groq_gpt_oss_120b" else 512
            extra_kwargs: dict[str, Any] = {}
            if model_key == "groq_gpt_oss_120b":
                extra_kwargs["reasoning_effort"] = "low"

            last_exc: Exception | None = None
            for attempt in range(4):  # initial + up to 3 exponential backoff retries on 429
                headers_captured: list[dict[str, str]] = []
                t_call = time.perf_counter()
                try:
                    with make_header_capturing_client(headers_captured) as hclient:
                        llm = ChatGroq(
                            model=groq_model,
                            api_key=self.env_map.get("GROQ_API_KEY"),
                            temperature=0.0,
                            max_tokens=max_tok,
                            max_retries=0,
                            http_client=hclient,
                            **extra_kwargs,
                        )
                        resp = llm.invoke(messages)
                    lat_ms = round((time.perf_counter() - t_call) * 1000.0, 2)
                    hdr = headers_captured[-1] if headers_captured else {}
                    self.groq_ratelimit_logs.append(
                        {"model": groq_model, "qid": qid, "attempt": attempt + 1, "headers": hdr}
                    )
                    raw_text = extract_text_from_lc_content(resp.content)
                    usage = extract_lc_usage(resp)
                    # Check remaining tokens header to pace gracefully when low (< 2200 tokens)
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
                    self.groq_ratelimit_logs.append(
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
                        raise QuotaOrModelStopError(
                            f"Groq {groq_model} returned 404 model_not_found: {err_str[:250]}"
                        ) from exc
                    if "429" in err_str or hdr.get("status_code") == "429":
                        last_exc = exc
                        if attempt < 3:
                            backoff_sec = 10.0 * (2**attempt)
                            time.sleep(backoff_sec)
                            continue
                        raise QuotaOrModelStopError(
                            f"Groq {groq_model} 429 rate limit exceeded after 3 backoff retries: {err_str[:250]}"
                        ) from exc
                    raise
            raise QuotaOrModelStopError(f"Groq {groq_model} failed: {last_exc}")

        if model_key == "exaone_k_v2_5":
            headers_captured = []
            t_call = time.perf_counter()
            self.exaone_calls_used += 1
            try:
                with make_header_capturing_client(headers_captured) as hclient:
                    llm = ChatOpenAI(
                        base_url=self.exaone_base_url,
                        api_key=self.env_map.get("EXAONE_API_KEY"),
                        model="k-exaone_v2.5",
                        temperature=0.0,
                        max_tokens=1024,
                        reasoning_effort="low",
                        max_retries=0,
                        http_client=hclient,
                    )
                    resp = llm.invoke(messages)
                lat_ms = round((time.perf_counter() - t_call) * 1000.0, 2)
                hdr = headers_captured[-1] if headers_captured else {}
                usage = extract_lc_usage(resp)
                resp_meta = getattr(resp, "response_metadata", {}) or {}
                self.exaone_probe_logs.append(
                    {
                        "call_no": self.exaone_calls_used,
                        "qid": qid,
                        "status": "ok",
                        "latency_ms": lat_ms,
                        "headers": hdr,
                        "usage": usage,
                        "response_metadata": resp_meta,
                    }
                )
                # Check if any paid charge or cost field is present
                hdr_str = json.dumps(hdr).lower()
                meta_str = json.dumps(resp_meta, default=str).lower()
                if "cost" in hdr_str or "charge" in hdr_str or ("cost" in meta_str and '"cost": 0' not in meta_str):
                    raise QuotaOrModelStopError(
                        f"EXAONE cost/charge indicator detected in response metadata/headers: {hdr} / {resp_meta}"
                    )
                raw_text = extract_text_from_lc_content(resp.content)
                return {
                    "raw_text": raw_text,
                    "latency_ms": lat_ms,
                    "usage": usage,
                    "headers": hdr,
                }
            except Exception as exc:
                hdr = headers_captured[-1] if headers_captured else {}
                err_str = str(exc)
                self.exaone_probe_logs.append(
                    {
                        "call_no": self.exaone_calls_used,
                        "qid": qid,
                        "status": "error",
                        "headers": hdr,
                        "error_type": type(exc).__name__,
                        "error_msg": err_str[:300],
                    }
                )
                if "402" in err_str or "429" in err_str or hdr.get("status_code") in ("402", "429"):
                    raise QuotaOrModelStopError(
                        f"EXAONE returned HTTP {hdr.get('status_code') or '429/402'} on call #{self.exaone_calls_used}: {err_str[:250]}"
                    ) from exc
                raise

        if model_key == "ollama_qwen3_4b":
            llm = ChatOllama(
                model="qwen3:4b",
                base_url=self.env_map.get("OLLAMA_HOST") or "http://localhost:11434",
                temperature=0.0,
                num_predict=512,
                reasoning=False,
                format="json",
            )
            resp = llm.invoke(messages)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_text = extract_text_from_lc_content(resp.content)
            usage = extract_lc_usage(resp)
            return {
                "raw_text": raw_text,
                "latency_ms": lat_ms,
                "usage": usage,
                "headers": {},
            }

        raise ValueError(f"Unknown model_key: {model_key}")

    def make_generator_fn(self, model_key: str):
        def _generator_fn(state: RAGGraphState, is_r3_retry: bool) -> dict[str, Any]:
            qid = str(state.get("qid", ""))
            msgs = self._build_messages(state, is_r3_retry=is_r3_retry)
            out1 = self._invoke_once(model_key, msgs, qid=qid)
            raw_text = out1["raw_text"]
            parsed, parse_err = parse_rag_json_response(raw_text)

            total_calls = 1
            total_in = out1["usage"]["input_tokens"]
            total_out = out1["usage"]["output_tokens"]
            total_reas = out1["usage"]["reasoning_tokens"]
            total_tok = out1["usage"]["total_tokens"]
            total_lat = out1["latency_ms"]
            headers = out1["headers"]
            parse_retries = 0
            initial_parse_failed = parsed is None

            # 1-time retry on JSON parse failure (Section 3)
            if parsed is None:
                parse_retries = 1
                retry_msgs = self._build_messages(
                    state,
                    is_r3_retry=is_r3_retry,
                    is_parse_retry=True,
                    prev_raw=raw_text,
                    parse_err=parse_err,
                )
                out2 = self._invoke_once(model_key, retry_msgs, qid=f"{qid}_parse_retry")
                total_calls += 1
                total_in += out2["usage"]["input_tokens"]
                total_out += out2["usage"]["output_tokens"]
                total_reas += out2["usage"]["reasoning_tokens"]
                total_tok += out2["usage"]["total_tokens"]
                total_lat = round(total_lat + out2["latency_ms"], 2)
                if out2["headers"]:
                    headers = out2["headers"]
                raw_text = out2["raw_text"]
                parsed, parse_err = parse_rag_json_response(raw_text)

            return {
                "raw_response": raw_text,
                "parsed_response": parsed,
                "parse_error": parse_err,
                "parse_retries": parse_retries,
                "initial_parse_failed": initial_parse_failed,
                "llm_calls": total_calls,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "reasoning_tokens": total_reas,
                "total_tokens": total_tok,
                "latency_ms": total_lat,
                "cost_usd": 0.0,
                "ratelimit_headers": headers,
                "error": None,
            }

        return _generator_fn


def run_condition_experiment(
    *,
    store: CorpusAndRetrievalStore,
    manager: Stage2ModelManager,
    condition: Literal["R0", "R1", "R2", "R3"],
    retrieval_method: Literal["hybrid", "vector", "none"],
    model_key: str,
    queries: list[dict[str, Any]],
    run_id: str,
    cache_name: str,
) -> dict[str, Any]:
    """Runs or resumes a Stage 2 experiment condition via LangGraph and caches per-query outputs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{cache_name}.jsonl"

    cached_by_qid: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("qid") and not obj.get("stopped_error"):
                    cached_by_qid[str(obj["qid"])] = obj

    graph = build_rag_langgraph(
        retriever_fn=store.retrieve,
        generator_fn=manager.make_generator_fn(model_key),
        judge_fn=None,
        gold_spans_by_id=store.gold_spans_by_id,
        chunk_lookup=store.chunk_lookup,
    )

    rows: list[dict[str, Any]] = []
    stopped_error: str | None = None
    start_ts = datetime.now(timezone.utc).isoformat()

    with cache_path.open("a", encoding="utf-8") as cache_f:
        for q_row in queries:
            qid = str(q_row["qid"])
            if qid in cached_by_qid:
                rows.append(cached_by_qid[qid])
                continue

            init_state: RAGGraphState = {
                "run_id": run_id,
                "condition": condition,
                "retrieval_method": retrieval_method,
                "model_key": model_key,
                "dataset": str(q_row.get("dataset", "v2")),
                "qid": qid,
                "category": str(q_row.get("category", "")),
                "style": str(q_row.get("style", "")),
                "query": str(q_row["query"]),
                "gold_ids": list(q_row.get("gold_ids", [])),
                "top_k": 0 if condition == "R0" else (3 if condition == "R1" else 5),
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
                "condition": condition,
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
        condition=condition,
        retrieval_method=retrieval_method,
        model_meta=manager.get_model_metadata(model_key) if model_key != "extractive_r1" else {
            "model_key": "extractive_r1",
            "display_name": "Extractive Top-3 (No LLM)",
            "model_version": "extractive_top3",
            "wrapper": "none",
            "temperature": 0.0,
            "max_output_tokens": 0,
            "unit_cost_usd": 0.0,
        },
        target_n=len(queries),
        stopped_error=stopped_error,
        timestamp=start_ts,
    )
    return {
        "summary": summary,
        "rows": rows,
        "cache_path": str(cache_path),
    }


def summarize_experiment_rows(
    *,
    rows: list[dict[str, Any]],
    condition: str,
    retrieval_method: str,
    model_meta: dict[str, Any],
    target_n: int,
    stopped_error: str | None,
    timestamp: str,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "condition": condition,
            "retrieval_method": retrieval_method,
            "dataset": "v2",
            "model_key": model_meta["model_key"],
            "model_version": model_meta["model_version"],
            "display_name": model_meta["display_name"],
            "target_n": target_n,
            "completed_n": 0,
            "status": "stopped_or_failed",
            "stopped_error": stopped_error,
            "timestamp": timestamp,
            "citation_validity": 0.0,
            "citation_validity_strict_active": 0.0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "grounded_citation_recall": 0.0,
            "article_match_rate": 0.0,
            "article_ctx_match_rate": 0.0,
            "article_gold_match_rate": 0.0,
            "abstain_rate": 0.0,
            "initial_parse_fail_rate": 0.0,
            "final_parse_fail_rate": 0.0,
            "hallucinated_citation_total": 0,
            "hallucinated_article_total": 0,
            "r3_retry_count": 0,
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "actual_cost_usd": 0.0,
            "jev_judged_n": 0,
            "jev_supported": 0,
            "jev_partially": 0,
            "jev_unsupported": 0,
            "jev_unjudged": 0,
            "jev_supported_rate": None,
        }

    def _mean(key: str) -> float:
        return round(sum(float(r.get(key, 0.0)) for r in rows) / n, 4)

    latencies = sorted(float(r.get("latency_ms", 0.0)) for r in rows)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    p95_lat = round(latencies[p95_idx], 2)
    mean_lat = round(sum(latencies) / n, 2)

    datasets_present = sorted({str(r.get("dataset", "")) for r in rows})
    ds_label = "+".join(datasets_present) if len(datasets_present) > 1 else (datasets_present[0] if datasets_present else "v2")

    initial_parse_failures = sum(1 for r in rows if r.get("initial_parse_failed"))
    final_parse_failures = sum(1 for r in rows if float(r.get("parse_success", 0.0)) < 1.0)
    r3_retries = sum(1 for r in rows if r.get("r3_retried"))

    verdict_counts = {"supported": 0, "partially": 0, "unsupported": 0, "미판정": 0}
    for r in rows:
        v = str(r.get("judge_verdict", "미판정"))
        verdict_counts[v] = verdict_counts.get(v, 0) + 1

    judged_n = verdict_counts["supported"] + verdict_counts["partially"] + verdict_counts["unsupported"]
    supported_rate = round(verdict_counts["supported"] / judged_n, 4) if judged_n > 0 else None

    return {
        "condition": condition,
        "retrieval_method": retrieval_method,
        "dataset": ds_label,
        "model_key": model_meta["model_key"],
        "model_version": model_meta["model_version"],
        "display_name": model_meta["display_name"],
        "target_n": target_n,
        "completed_n": n,
        "status": "ok" if stopped_error is None and n == target_n else "partial_or_stopped",
        "stopped_error": stopped_error,
        "timestamp": timestamp,
        "citation_validity": _mean("citation_validity"),
        "citation_validity_strict_active": _mean("citation_validity_strict_active"),
        "citation_precision": _mean("citation_precision"),
        "citation_recall": _mean("citation_recall"),
        "grounded_citation_recall": _mean("grounded_citation_recall"),
        "article_match_rate": _mean("article_match_rate"),
        "article_ctx_match_rate": _mean("article_ctx_match_rate"),
        "article_gold_match_rate": _mean("article_gold_match_rate"),
        "abstain_rate": _mean("abstain"),
        "initial_parse_fail_rate": round(initial_parse_failures / n, 4),
        "final_parse_fail_rate": round(final_parse_failures / n, 4),
        "hallucinated_citation_total": sum(int(r.get("hallucinated_citation_count", 0)) for r in rows),
        "hallucinated_article_total": sum(int(r.get("hallucinated_article_count", 0)) for r in rows),
        "r3_retry_count": r3_retries,
        "llm_calls": sum(int(r.get("llm_calls", 0)) for r in rows),
        "input_tokens": sum(int(r.get("input_tokens", 0)) for r in rows),
        "output_tokens": sum(int(r.get("output_tokens", 0)) for r in rows),
        "reasoning_tokens": sum(int(r.get("reasoning_tokens", 0)) for r in rows),
        "total_tokens": sum(int(r.get("total_tokens", 0)) for r in rows),
        "mean_latency_ms": mean_lat,
        "p95_latency_ms": p95_lat,
        "actual_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 6),
        "jev_judged_n": judged_n,
        "jev_supported": verdict_counts["supported"],
        "jev_partially": verdict_counts["partially"],
        "jev_unsupported": verdict_counts["unsupported"],
        "jev_unjudged": verdict_counts["미판정"],
        "jev_supported_rate": supported_rate,
    }


def save_per_query_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "run_id",
        "condition",
        "retrieval_method",
        "model_key",
        "dataset",
        "qid",
        "category",
        "style",
        "query",
        "gold_ids",
        "retrieved_chunk_ids",
        "citations",
        "valid_citations",
        "hallucinated_citations",
        "extracted_refs",
        "hallucinated_refs",
        "abstain",
        "parse_success",
        "initial_parse_failed",
        "parse_retries",
        "r3_retried",
        "citation_validity",
        "citation_precision",
        "citation_recall",
        "grounded_citation_recall",
        "article_match_rate",
        "article_ctx_match_rate",
        "article_gold_match_rate",
        "hallucinated_citation_count",
        "hallucinated_article_count",
        "llm_calls",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "latency_ms",
        "cost_usd",
        "judge_verdict",
        "judge_confidence",
        "judge_reason",
        "answer",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out_row: dict[str, Any] = {}
            for k in fieldnames:
                val = r.get(k)
                if isinstance(val, (list, dict)):
                    out_row[k] = json.dumps(val, ensure_ascii=False)
                else:
                    out_row[k] = val
            writer.writerow(out_row)


def save_summary_csv(summaries: list[dict[str, Any]], csv_path: Path) -> None:
    if not summaries:
        return
    fieldnames = [
        "condition",
        "retrieval_method",
        "dataset",
        "model_key",
        "model_version",
        "display_name",
        "target_n",
        "completed_n",
        "status",
        "citation_validity",
        "citation_validity_strict_active",
        "citation_precision",
        "citation_recall",
        "grounded_citation_recall",
        "article_match_rate",
        "article_ctx_match_rate",
        "article_gold_match_rate",
        "abstain_rate",
        "initial_parse_fail_rate",
        "final_parse_fail_rate",
        "hallucinated_citation_total",
        "hallucinated_article_total",
        "r3_retry_count",
        "llm_calls",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "mean_latency_ms",
        "p95_latency_ms",
        "actual_cost_usd",
        "jev_judged_n",
        "jev_supported",
        "jev_partially",
        "jev_unsupported",
        "jev_unjudged",
        "jev_supported_rate",
        "stopped_error",
        "timestamp",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: s.get(k) for k in fieldnames})
