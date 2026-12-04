"""Embedding models (E0..E3) with disk caching by (model, sha256) and call/latency/VRAM tracking."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(vec: list[float]) -> tuple[list[float], float, bool]:
    """Returns (normalized_vec, original_norm, was_normalized)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec, 0.0, False
    if 0.999 <= norm <= 1.001:
        return vec, norm, False
    return [x / norm for x in vec], norm, True


def query_nvidia_smi_used_mib() -> float | None:
    """Queries current GPU memory used in MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0].strip()
        return float(first_line)
    except Exception:
        return None


def ensure_cuda_torch() -> Any:
    """Ensures CUDA-enabled PyTorch is imported (falls back to experiments/lora/.venv if backend/.venv is CPU-only)."""
    lora_site = ROOT_DIR / "experiments" / "lora" / ".venv" / "Lib" / "site-packages"
    if "torch" not in sys.modules and lora_site.exists():
        # Put lora_site at front only for torch/cuda packages if needed
        sys.path.insert(0, str(lora_site))
    import torch

    return torch


@dataclass
class EmbeddingRunStats:
    model_code: str
    model_name: str
    dim: int
    doc_total_requested: int = 0
    doc_cache_hits: int = 0
    doc_new_embedded: int = 0
    doc_api_or_batch_calls: int = 0
    doc_elapsed_sec: float = 0.0
    doc_ms_per_new_chunk: float = 0.0
    doc_ms_per_total_chunk: float = 0.0
    query_total_requested: int = 0
    query_cache_hits: int = 0
    query_new_embedded: int = 0
    query_api_or_batch_calls: int = 0
    query_elapsed_sec: float = 0.0
    normalized_count: int = 0
    raw_norm_min: float = 1.0
    raw_norm_max: float = 1.0
    gpu_mem_before_mib: float | None = None
    gpu_mem_peak_mib: float | None = None
    torch_cuda_peak_mib: float | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_code": self.model_code,
            "model_name": self.model_name,
            "dim": self.dim,
            "doc_total_requested": self.doc_total_requested,
            "doc_cache_hits": self.doc_cache_hits,
            "doc_new_embedded": self.doc_new_embedded,
            "doc_api_or_batch_calls": self.doc_api_or_batch_calls,
            "doc_elapsed_sec": round(self.doc_elapsed_sec, 4),
            "doc_ms_per_new_chunk": round(self.doc_ms_per_new_chunk, 3),
            "doc_ms_per_total_chunk": round(self.doc_ms_per_total_chunk, 3),
            "query_total_requested": self.query_total_requested,
            "query_cache_hits": self.query_cache_hits,
            "query_new_embedded": self.query_new_embedded,
            "query_api_or_batch_calls": self.query_api_or_batch_calls,
            "query_elapsed_sec": round(self.query_elapsed_sec, 4),
            "normalized_count": self.normalized_count,
            "raw_norm_min": round(self.raw_norm_min, 6),
            "raw_norm_max": round(self.raw_norm_max, 6),
            "gpu_mem_before_mib": self.gpu_mem_before_mib,
            "gpu_mem_peak_mib": self.gpu_mem_peak_mib,
            "torch_cuda_peak_mib": round(self.torch_cuda_peak_mib, 2) if self.torch_cuda_peak_mib is not None else None,
            "errors": self.errors,
        }


class DiskCachedEmbedder:
    """Manages disk-cached document and query embeddings for E0, E1, E2, and E3."""

    def __init__(self, model_code: str) -> None:
        self.model_code = model_code
        self.doc_cache: dict[str, list[float]] = {}
        self.query_cache: dict[str, list[float]] = {}

        if model_code == "E0":
            self.model_name = "gemini-embedding-2"
            self.dim = 768
            self.doc_cache_path = CACHE_DIR / "embeddings_E0_gemini-embedding-2_768.jsonl"
            self.query_cache_path = CACHE_DIR / "query_cache_E0_gemini-embedding-2_768.jsonl"
            # Preload existing read-only service caches
            self._load_jsonl_cache(
                ROOT_DIR / "data" / "law" / "embeddings" / "embeddings_gemini-embedding-2_768.jsonl",
                self.doc_cache,
                key_field="content_hash",
            )
            self._load_jsonl_cache(
                ROOT_DIR / "data" / "law" / "embeddings" / "query_cache_gemini-embedding-2_768.jsonl",
                self.query_cache,
                key_field="sha256",
            )
        elif model_code == "E1":
            self.model_name = "ollama/bge-m3"
            self.dim = 1024
            self.doc_cache_path = CACHE_DIR / "embeddings_E1_ollama_bge-m3_1024.jsonl"
            self.query_cache_path = CACHE_DIR / "query_cache_E1_ollama_bge-m3_1024.jsonl"
        elif model_code == "E2":
            self.model_name = "BAAI/bge-m3"
            self.dim = 1024
            self.doc_cache_path = CACHE_DIR / "embeddings_E2_hf_bge-m3_1024.jsonl"
            self.query_cache_path = CACHE_DIR / "query_cache_E2_hf_bge-m3_1024.jsonl"
        elif model_code == "E3":
            self.model_name = "intfloat/multilingual-e5-large"
            self.dim = 1024
            self.doc_cache_path = CACHE_DIR / "embeddings_E3_hf_multilingual-e5-large_1024.jsonl"
            self.query_cache_path = CACHE_DIR / "query_cache_E3_hf_multilingual-e5-large_1024.jsonl"
        else:
            raise ValueError(f"Unsupported model_code: {model_code}")

        # Load lab caches
        self._load_jsonl_cache(self.doc_cache_path, self.doc_cache, key_field="content_hash")
        self._load_jsonl_cache(self.query_cache_path, self.query_cache, key_field="sha256")

        self.stats = EmbeddingRunStats(
            model_code=self.model_code,
            model_name=self.model_name,
            dim=self.dim,
        )
        self._gemini_window: deque[tuple[float, int]] = deque()
        self._hf_model: Any = None
        self._ollama_emb: Any = None

    @staticmethod
    def _load_jsonl_cache(path: Path, target: dict[str, list[float]], key_field: str) -> None:
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                k = rec.get(key_field) or rec.get("content_hash") or rec.get("sha256")
                emb = rec.get("embedding")
                if k and isinstance(emb, list):
                    target[str(k)] = [float(x) for x in emb]
            except Exception:
                pass

    def _record_norm(self, norm: float, was_norm: bool) -> None:
        if was_norm:
            self.stats.normalized_count += 1
        if norm > 0:
            self.stats.raw_norm_min = min(self.stats.raw_norm_min, norm)
            self.stats.raw_norm_max = max(self.stats.raw_norm_max, norm)

    def _inspect_cached_norm(self, vec: list[float]) -> list[float]:
        norm_vec, orig_norm, was_norm = l2_normalize(vec)
        self._record_norm(orig_norm, was_norm)
        return norm_vec

    def _wait_gemini_rate_limit(self, batch_size: int, max_per_minute: int = 88) -> None:
        """Sliding window rate limiter keeping Gemini embedding string count <= max_per_minute per 62s."""
        now = time.time()
        window_sec = 62.0
        while self._gemini_window and (now - self._gemini_window[0][0]) >= window_sec:
            self._gemini_window.popleft()

        used_in_window = sum(cnt for _, cnt in self._gemini_window)
        if used_in_window + batch_size > max_per_minute and self._gemini_window:
            earliest_ts = self._gemini_window[0][0]
            sleep_sec = max(1.0, window_sec - (now - earliest_ts) + 1.0)
            print(
                f"[E0 RateLimiter] {used_in_window} strings sent in last 62s; sleeping {sleep_sec:.1f}s before batch of {batch_size}...",
                flush=True,
            )
            time.sleep(sleep_sec)
            now = time.time()
            while self._gemini_window and (now - self._gemini_window[0][0]) >= window_sec:
                self._gemini_window.popleft()

    def _embed_gemini_batches(
        self,
        items: list[tuple[str, str]],
        task_type: str,
        cache_file: Path,
        cache_dict: dict[str, list[float]],
        is_query: bool,
    ) -> None:
        from google import genai
        from google.genai import types
        from app.config import settings

        api_key = settings.require_gemini_api_key()
        client = genai.Client(api_key=api_key)
        model_id = settings.require_gemini_embed_model()
        api_model_id = model_id if model_id.startswith("models/") else f"models/{model_id}"

        # Create batches of max 44 items, max 8000 chars
        batches: list[list[tuple[str, str]]] = []
        cur_batch: list[tuple[str, str]] = []
        cur_chars = 0
        for h, txt in items:
            t_len = len(txt)
            if cur_batch and (len(cur_batch) >= 44 or cur_chars + t_len > 8000):
                batches.append(cur_batch)
                cur_batch = []
                cur_chars = 0
            cur_batch.append((h, txt))
            cur_chars += t_len
        if cur_batch:
            batches.append(cur_batch)

        with open(cache_file, "a", encoding="utf-8") as f_out:
            for b_idx, batch in enumerate(batches, 1):
                self._wait_gemini_rate_limit(len(batch), max_per_minute=88)
                payload = [{"parts": [{"text": txt}]} for _, txt in batch]
                t0 = time.time()
                attempt = 0
                while True:
                    attempt += 1
                    try:
                        if is_query:
                            self.stats.query_api_or_batch_calls += 1
                        else:
                            self.stats.doc_api_or_batch_calls += 1
                        res = client.models.embed_content(
                            model=api_model_id,
                            contents=payload,
                            config=types.EmbedContentConfig(
                                output_dimensionality=self.dim,
                                task_type=task_type,
                            ),
                        )
                        self._gemini_window.append((time.time(), len(batch)))
                        break
                    except Exception as exc:
                        err_str = str(exc)
                        self._gemini_window.append((time.time(), len(batch)))
                        is_daily = any(
                            tok in err_str
                            for tok in ("PerDay", "per_day", "DayPer", "daily", "Daily")
                        )
                        m_retry = re.search(r"retry in ([\d\.]+)s", err_str, re.IGNORECASE)
                        if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and not is_daily and attempt <= 3:
                            wait_s = (float(m_retry.group(1)) + 3.0) if m_retry else 63.0
                            wait_s = min(max(wait_s, 15.0), 95.0)
                            msg = f"Gemini 429 RPM rate limit on batch {b_idx}/{len(batches)} (attempt {attempt}); waiting {wait_s:.1f}s and retrying."
                            print(f"[E0] {msg}", flush=True)
                            self.stats.errors.append(msg)
                            time.sleep(wait_s)
                            continue
                        err_rec = f"Gemini embed error on batch {b_idx}/{len(batches)}: {type(exc).__name__}: {err_str[:300]}"
                        self.stats.errors.append(err_rec)
                        raise RuntimeError(err_rec) from exc

                emb_objs = getattr(res, "embeddings", [])
                if len(emb_objs) != len(batch):
                    raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(emb_objs)}")

                for (h, txt), e_obj in zip(batch, emb_objs, strict=True):
                    raw_vec = list(getattr(e_obj, "values", None) or e_obj)
                    vec, orig_norm, was_norm = l2_normalize(raw_vec)
                    self._record_norm(orig_norm, was_norm)
                    cache_dict[h] = vec
                    if is_query:
                        rec = {"sha256": h, "query": txt, "embedding": vec}
                        self.stats.query_new_embedded += 1
                    else:
                        rec = {"content_hash": h, "embedding": vec}
                        self.stats.doc_new_embedded += 1
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f_out.flush()
                elapsed_b = time.time() - t0
                print(
                    f"[E0] Batch {b_idx}/{len(batches)} ({len(batch)} items, task={task_type}) embedded in {elapsed_b:.2f}s",
                    flush=True,
                )

    def _get_ollama_embedder(self) -> Any:
        if self._ollama_emb is None:
            from langchain_ollama import OllamaEmbeddings

            base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip() or "http://localhost:11434"
            self._ollama_emb = OllamaEmbeddings(model="bge-m3", base_url=base_url)
        return self._ollama_emb

    def _get_hf_model(self) -> Any:
        if self._hf_model is None:
            torch = ensure_cuda_torch()
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            hf_token = os.environ.get("HF_TOKEN", "").strip() or None
            print(f"[{self.model_code}] Loading {self.model_name} on device={device}...", flush=True)
            self._hf_model = SentenceTransformer(self.model_name, device=device, token=hf_token)
            if device == "cuda":
                peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
                self.stats.torch_cuda_peak_mib = max(self.stats.torch_cuda_peak_mib or 0.0, peak_mib)
        return self._hf_model

    def embed_documents_with_cache(self, texts: list[str]) -> dict[str, list[float]]:
        """Ensures all texts in `texts` are embedded and returns mapping `sha256(text) -> vector`."""
        t0 = time.perf_counter()
        if self.stats.gpu_mem_before_mib is None:
            self.stats.gpu_mem_before_mib = query_nvidia_smi_used_mib()

        self.stats.doc_total_requested += len(texts)
        missing_map: dict[str, str] = {}
        for txt in texts:
            h = sha256_text(txt)
            if h in self.doc_cache:
                self.doc_cache[h] = self._inspect_cached_norm(self.doc_cache[h])
                self.stats.doc_cache_hits += 1
            elif h not in missing_map:
                missing_map[h] = txt
            else:
                # Duplicate within the same call that will be resolved once embedded
                self.stats.doc_cache_hits += 1

        missing_items = list(missing_map.items())
        if missing_items:
            t_embed_start = time.perf_counter()
            if self.model_code == "E0":
                self._embed_gemini_batches(
                    missing_items,
                    task_type="RETRIEVAL_DOCUMENT",
                    cache_file=self.doc_cache_path,
                    cache_dict=self.doc_cache,
                    is_query=False,
                )
            elif self.model_code == "E1":
                emb = self._get_ollama_embedder()
                batch_size = 64
                with open(self.doc_cache_path, "a", encoding="utf-8") as f_out:
                    for i in range(0, len(missing_items), batch_size):
                        batch = missing_items[i : i + batch_size]
                        self.stats.doc_api_or_batch_calls += 1
                        raw_vecs = emb.embed_documents([txt for _, txt in batch])
                        for (h, _), r_vec in zip(batch, raw_vecs, strict=True):
                            vec, orig_norm, was_norm = l2_normalize(list(r_vec))
                            self._record_norm(orig_norm, was_norm)
                            self.doc_cache[h] = vec
                            self.stats.doc_new_embedded += 1
                            f_out.write(json.dumps({"content_hash": h, "embedding": vec}, ensure_ascii=False) + "\n")
                        f_out.flush()
            elif self.model_code in ("E2", "E3"):
                torch = ensure_cuda_torch()
                model = self._get_hf_model()
                batch_size = 32
                with open(self.doc_cache_path, "a", encoding="utf-8") as f_out:
                    for i in range(0, len(missing_items), batch_size):
                        batch = missing_items[i : i + batch_size]
                        self.stats.doc_api_or_batch_calls += 1
                        input_texts = [
                            f"passage: {txt}" if self.model_code == "E3" else txt for _, txt in batch
                        ]
                        vecs_np = model.encode(
                            input_texts,
                            batch_size=batch_size,
                            show_progress_bar=False,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                        )
                        for (h, _), r_vec in zip(batch, vecs_np, strict=True):
                            vec, orig_norm, was_norm = l2_normalize(r_vec.tolist())
                            self._record_norm(orig_norm, was_norm)
                            self.doc_cache[h] = vec
                            self.stats.doc_new_embedded += 1
                            f_out.write(json.dumps({"content_hash": h, "embedding": vec}, ensure_ascii=False) + "\n")
                        f_out.flush()
                if torch.cuda.is_available():
                    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
                    self.stats.torch_cuda_peak_mib = max(self.stats.torch_cuda_peak_mib or 0.0, peak_mib)

            embed_elapsed = time.perf_counter() - t_embed_start
            self.stats.doc_elapsed_sec += embed_elapsed
            if self.stats.doc_new_embedded > 0:
                self.stats.doc_ms_per_new_chunk = (self.stats.doc_elapsed_sec * 1000.0) / self.stats.doc_new_embedded

        total_elapsed = time.perf_counter() - t0
        if self.stats.doc_new_embedded == 0 and self.stats.doc_elapsed_sec == 0.0:
            self.stats.doc_elapsed_sec = total_elapsed
        if self.stats.doc_total_requested > 0:
            self.stats.doc_ms_per_total_chunk = (self.stats.doc_elapsed_sec * 1000.0) / self.stats.doc_total_requested

        smi_now = query_nvidia_smi_used_mib()
        if smi_now is not None:
            self.stats.gpu_mem_peak_mib = max(self.stats.gpu_mem_peak_mib or 0.0, smi_now)

        return {sha256_text(txt): self.doc_cache[sha256_text(txt)] for txt in texts}

    def embed_queries_with_cache(self, queries: list[str]) -> dict[str, list[float]]:
        """Ensures all query strings in `queries` are embedded and returns mapping `sha256(query) -> vector`."""
        t0 = time.perf_counter()
        self.stats.query_total_requested += len(queries)
        missing_map: dict[str, str] = {}
        for q in queries:
            h = sha256_text(q)
            if h in self.query_cache:
                self.stats.query_cache_hits += 1
            elif h not in missing_map:
                missing_map[h] = q
            else:
                self.stats.query_cache_hits += 1

        missing_items = list(missing_map.items())
        if missing_items:
            if self.model_code == "E0":
                self._embed_gemini_batches(
                    missing_items,
                    task_type="RETRIEVAL_QUERY",
                    cache_file=self.query_cache_path,
                    cache_dict=self.query_cache,
                    is_query=True,
                )
            elif self.model_code == "E1":
                emb = self._get_ollama_embedder()
                batch_size = 64
                with open(self.query_cache_path, "a", encoding="utf-8") as f_out:
                    for i in range(0, len(missing_items), batch_size):
                        batch = missing_items[i : i + batch_size]
                        self.stats.query_api_or_batch_calls += 1
                        raw_vecs = emb.embed_documents([q for _, q in batch])
                        for (h, q), r_vec in zip(batch, raw_vecs, strict=True):
                            vec, orig_norm, was_norm = l2_normalize(list(r_vec))
                            self._record_norm(orig_norm, was_norm)
                            self.query_cache[h] = vec
                            self.stats.query_new_embedded += 1
                            f_out.write(
                                json.dumps({"sha256": h, "query": q, "embedding": vec}, ensure_ascii=False) + "\n"
                            )
                        f_out.flush()
            elif self.model_code in ("E2", "E3"):
                torch = ensure_cuda_torch()
                model = self._get_hf_model()
                batch_size = 32
                with open(self.query_cache_path, "a", encoding="utf-8") as f_out:
                    for i in range(0, len(missing_items), batch_size):
                        batch = missing_items[i : i + batch_size]
                        self.stats.query_api_or_batch_calls += 1
                        input_texts = [f"query: {q}" if self.model_code == "E3" else q for _, q in batch]
                        vecs_np = model.encode(
                            input_texts,
                            batch_size=batch_size,
                            show_progress_bar=False,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                        )
                        for (h, q), r_vec in zip(batch, vecs_np, strict=True):
                            vec, orig_norm, was_norm = l2_normalize(r_vec.tolist())
                            self._record_norm(orig_norm, was_norm)
                            self.query_cache[h] = vec
                            self.stats.query_new_embedded += 1
                            f_out.write(
                                json.dumps({"sha256": h, "query": q, "embedding": vec}, ensure_ascii=False) + "\n"
                            )
                        f_out.flush()
                if torch.cuda.is_available():
                    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
                    self.stats.torch_cuda_peak_mib = max(self.stats.torch_cuda_peak_mib or 0.0, peak_mib)

        self.stats.query_elapsed_sec += time.perf_counter() - t0
        smi_now = query_nvidia_smi_used_mib()
        if smi_now is not None:
            self.stats.gpu_mem_peak_mib = max(self.stats.gpu_mem_peak_mib or 0.0, smi_now)

        return {sha256_text(q): self.query_cache[sha256_text(q)] for q in queries}
