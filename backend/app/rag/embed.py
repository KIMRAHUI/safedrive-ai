import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from app.config import settings
from app.rag.scope import filter_scoped_chunks

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)


def create_batches(
    chunks: list[dict[str, Any]],
    max_items: int = 45,
    max_chars: int = 8000,
) -> list[list[dict[str, Any]]]:
    """Splits a list of chunks into batches with up to max_items chunks (default 45) and max_chars total characters (default 8000)."""
    batches: list[list[dict[str, Any]]] = []
    current_batch: list[dict[str, Any]] = []
    current_chars = 0

    for chunk in chunks:
        text = chunk.get("text", "")
        text_len = len(text)

        if current_batch and (len(current_batch) >= max_items or current_chars + text_len > max_chars):
            batches.append(current_batch)
            current_batch = []
            current_chars = 0

        current_batch.append(chunk)
        current_chars += text_len

    if current_batch:
        batches.append(current_batch)

    return batches


def normalize_vector_if_needed(vec: list[float]) -> tuple[list[float], bool]:
    """Verifies vector dimension and normalizes L2 norm if outside 0.99~1.01 range.

    Returns (vector, was_normalized).
    """
    dim = len(vec)
    if dim != settings.EMBED_DIM:
        raise ValueError(f"Vector dimension mismatch: expected {settings.EMBED_DIM}, got {dim}")

    l2_norm = math.sqrt(sum(x * x for x in vec))
    if l2_norm == 0.0:
        raise ValueError("Vector L2 norm is 0")

    if l2_norm < 0.99 or l2_norm > 1.01:
        normalized_vec = [x / l2_norm for x in vec]
        return normalized_vec, True

    return vec, False


def extract_429_info(exc: Exception) -> tuple[str, str]:
    """Extracts quota metric name and retry delay from 429 error message if available."""
    err_str = str(exc)
    metric_match = re.search(r"limit:\s*(\d+),\s*model:\s*([\w\-]+)", err_str)
    if not metric_match:
        metric_match = re.search(r"quotaMetric['\"]?:\s*['\"]?([\w\.\/\-]+)", err_str)
    
    metric_name = metric_match.group(1) if metric_match else "generativelanguage.googleapis.com/embed_content_free_tier_requests"

    retry_match = re.search(r"retry in ([\d\.\s\w]+)", err_str, re.IGNORECASE)
    if not retry_match:
        retry_match = re.search(r"retryDelay['\"]?:\s*['\"]?([\d\.\s\w]+)", err_str, re.IGNORECASE)

    retry_time = retry_match.group(1).strip() if retry_match else "unknown"
    return metric_name, retry_time


def generate_embeddings(
    chunks_file: str | Path = "data/law/chunks/law_chunks.jsonl",
    out_dir: str | Path = "data/law/embeddings",
    model: str | None = None,
    dim: int | None = None,
    inter_batch_delay: float = 31.0,
    client: Any | None = None,
) -> dict[str, Any]:
    """Generates embeddings for in-scope law chunks using Gemini API and saves to JSONL."""
    start_time = time.time()

    embed_model = model if model is not None else settings.require_gemini_embed_model()
    embed_dim = dim if dim is not None else settings.EMBED_DIM

    model_clean = embed_model.replace("models/", "")

    c_path = Path(chunks_file).resolve()
    if not c_path.exists():
        c_path = ROOT_DIR / chunks_file
    if not c_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_file}")

    out_path_dir = Path(out_dir).resolve()
    if not out_path_dir.exists():
        out_path_dir = ROOT_DIR / out_dir
    out_path_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_path_dir / f"embeddings_{model_clean}_{embed_dim}.jsonl"

    # Read all input chunks and filter to 914 in-scope chunks
    all_chunks = [json.loads(line) for line in c_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scoped_chunks = filter_scoped_chunks(all_chunks)

    # Read existing embeddings for resume capability
    existing_hashes: set[str] = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    data = json.loads(line)
                    if "content_hash" in data:
                        existing_hashes.add(data["content_hash"])
                except Exception:  # noqa: S110
                    pass

    logger.info(f"Filtered {len(scoped_chunks)} in-scope chunks. Found {len(existing_hashes)} existing embeddings.")

    # Filter scoped chunks that need embedding
    chunks_to_embed = [c for c in scoped_chunks if c["content_hash"] not in existing_hashes]

    if not chunks_to_embed:
        logger.info(f"All {len(scoped_chunks)} scoped chunks already embedded! No API calls needed.")
        elapsed = time.time() - start_time
        return {
            "model": embed_model,
            "dim": embed_dim,
            "new_embeddings": 0,
            "cumulative_embeddings": len(scoped_chunks),
            "call_count": 0,
            "normalized_count": 0,
            "elapsed_seconds": round(elapsed, 2),
            "output_file": str(out_file),
        }

    batches = create_batches(chunks_to_embed, max_items=45, max_chars=8000)
    logger.info(f"{len(chunks_to_embed)} chunks split into {len(batches)} batches (max 45 items/batch, {inter_batch_delay}s delay).")

    if client is None:
        client = genai.Client(api_key=settings.require_gemini_api_key())

    api_model_id = embed_model if embed_model.startswith("models/") else f"models/{embed_model}"

    call_count = 0
    normalized_count = 0
    new_embeddings_count = 0

    with open(out_file, "a", encoding="utf-8") as f_out:
        for b_idx, batch in enumerate(batches, 1):
            if b_idx > 1 and inter_batch_delay > 0:
                logger.info(f"Waiting {inter_batch_delay}s before batch {b_idx}/{len(batches)}...")
                time.sleep(inter_batch_delay)

            contents_payload = [{"parts": [{"text": c["text"]}]} for c in batch]
            logger.info(f"Sending batch {b_idx}/{len(batches)} ({len(batch)} chunks, {sum(len(c['text']) for c in batch)} chars)...")

            try:
                call_count += 1
                res = client.models.embed_content(
                    model=api_model_id,
                    contents=contents_payload,
                    config=types.EmbedContentConfig(
                        output_dimensionality=embed_dim,
                        task_type="RETRIEVAL_DOCUMENT",
                    ),
                )
            except Exception as exc:
                err_msg = str(exc)
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "Quota" in err_msg:
                    metric_name, retry_time = extract_429_info(exc)
                    print(f"\n[429 RATE LIMIT ERROR] Quota Metric: {metric_name} | Retry in: {retry_time}")
                    print(f"Error details: {exc}\n")
                    logger.error(f"Embedding 429 Quota Exceeded! Metric: {metric_name}, Retry in: {retry_time}")
                    raise RuntimeError(f"429 Quota Exceeded (Metric: {metric_name}, Retry in: {retry_time}). Halting without retry.") from exc
                logger.error(f"Embedding API error on batch {b_idx}: {exc}")
                raise exc

            embeddings_objs = getattr(res, "embeddings", [])
            if len(embeddings_objs) != len(batch):
                raise RuntimeError(
                    f"Batch {b_idx} returned {len(embeddings_objs)} embeddings for {len(batch)} chunks."
                )

            for chunk, emb_obj in zip(batch, embeddings_objs, strict=True):
                raw_vec = getattr(emb_obj, "values", None) or emb_obj
                vec, was_norm = normalize_vector_if_needed(list(raw_vec))
                if was_norm:
                    normalized_count += 1

                record = {
                    "content_hash": chunk["content_hash"],
                    "chunk_id": chunk["chunk_id"],
                    "embedding": vec,
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                new_embeddings_count += 1

            f_out.flush()
            logger.info(f"Batch {b_idx}/{len(batches)} complete. Saved {len(batch)} embeddings.")

    elapsed = time.time() - start_time
    # Cumulative count of scoped chunks embedded in file
    scoped_hashes = set(c["content_hash"] for c in scoped_chunks)
    file_hashes = set(json.loads(line)["content_hash"] for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip())
    cumulative_count = len(scoped_hashes & file_hashes)

    stats = {
        "model": embed_model,
        "dim": embed_dim,
        "new_embeddings": new_embeddings_count,
        "cumulative_embeddings": cumulative_count,
        "call_count": call_count,
        "normalized_count": normalized_count,
        "elapsed_seconds": round(elapsed, 2),
        "output_file": str(out_file),
    }

    logger.info(f"Embedding process complete: {stats}")
    return stats
