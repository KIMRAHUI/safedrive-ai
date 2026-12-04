import math
from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from app.rag.embed import create_batches, normalize_vector_if_needed
from app.rag.load import format_vector_str, load_kb_to_db, parse_yyyymmdd_date
from app.rag.scope import EXPECTED_SCOPED_COUNT, filter_scoped_chunks, is_in_kb_scope


def test_is_in_kb_scope():
    assert is_in_kb_scope({"law_id": "road_traffic_act", "article_no": "14"})
    assert is_in_kb_scope({"law_id": "enforcement_decree", "article_no": "93"})
    assert is_in_kb_scope({"law_id": "enforcement_decree", "article_no": "별표8"})
    assert not is_in_kb_scope({"law_id": "enforcement_decree", "article_no": "10"})
    assert is_in_kb_scope({"law_id": "enforcement_rule", "article_no": "16"})
    assert not is_in_kb_scope({"law_id": "enforcement_rule", "article_no": "46의3"})



def test_create_batches_max_items_and_chars():
    chunks = [{"text": f"Chunk {i}: " + "x" * 200, "chunk_id": f"c_{i}"} for i in range(100)]
    batches = create_batches(chunks, max_items=45, max_chars=8000)

    assert len(batches) >= 3
    for b in batches:
        assert len(b) <= 45
        assert sum(len(c["text"]) for c in b) <= 8000
    assert sum(len(b) for b in batches) == 100


def test_normalize_vector_if_needed():
    v1 = [1.0] + [0.0] * 767
    n_v1, was_norm1 = normalize_vector_if_needed(v1)
    assert not was_norm1
    assert n_v1 == v1

    v2 = [2.0] + [0.0] * 767
    n_v2, was_norm2 = normalize_vector_if_needed(v2)
    assert was_norm2
    assert math.isclose(n_v2[0], 1.0)
    assert math.isclose(math.sqrt(sum(x * x for x in n_v2)), 1.0)


def test_load_kb_to_db_preflight_check(tmp_path):
    raw_dir = tmp_path / "raw"
    chunks_dir = tmp_path / "chunks"
    embed_dir = tmp_path / "embeddings"

    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    manifest = [{"law_id": "road_traffic_act", "mst": "281875"}]
    (raw_dir / "manifest.json").write_text(json_dumps(manifest), encoding="utf-8")

    # Create dummy 909 chunks
    chunks = []
    for i in range(1, 910):
        chunks.append({
            "chunk_id": f"road_traffic_act:{i}:0:0",
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "mst": "281875",
            "article_no": str(i),
            "paragraph_no": None,
            "item_no": None,
            "title": f"제목{i}",
            "text": f"[도로교통법 제{i}조(제목{i})] 본문",
            "effective_date": "20260701",
            "promulgation_date": "20251230",
            "content_hash": f"hash_{i}",
        })

    chunks_file = chunks_dir / "law_chunks.jsonl"
    chunks_file.write_text("\n".join(json_dumps(c) for c in chunks), encoding="utf-8")

    # Embeddings file missing hash_909
    embed_file = embed_dir / "embeddings_gemini-embedding-2_768.jsonl"
    lines = [json_dumps({"content_hash": f"hash_{i}", "chunk_id": f"road_traffic_act:{i}:0:0", "embedding": [0.1] * 768}) for i in range(1, 909)]
    embed_file.write_text("\n".join(lines), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Pre-flight check failed"):
        load_kb_to_db(
            chunks_file=chunks_file,
            embeddings_file=embed_file,
            manifest_file=raw_dir / "manifest.json",
            db_url="postgresql://dummy:dummy@localhost:5432/dummy",
        )


def test_load_kb_versioning_no_change(tmp_path):
    raw_dir = tmp_path / "raw"
    chunks_dir = tmp_path / "chunks"
    embed_dir = tmp_path / "embeddings"

    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    manifest = [{"law_id": "road_traffic_act", "mst": "281875"}]
    (raw_dir / "manifest.json").write_text(json_dumps(manifest), encoding="utf-8")

    chunks = []
    lines = []
    db_rows = []
    for i in range(1, 910):
        c_id = f"road_traffic_act:{i}:0:0"
        h = f"hash_{i}"
        chunks.append({
            "chunk_id": c_id,
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "mst": "281875",
            "article_no": str(i),
            "paragraph_no": None,
            "item_no": None,
            "title": f"제목{i}",
            "text": f"[도로교통법 제{i}조(제목{i})] 본문",
            "effective_date": "20260701",
            "promulgation_date": "20251230",
            "content_hash": h,
        })
        lines.append(json_dumps({"content_hash": h, "chunk_id": c_id, "embedding": [0.1] * 768}))
        db_rows.append((c_id, h))

    chunks_file = chunks_dir / "law_chunks.jsonl"
    chunks_file.write_text("\n".join(json_dumps(c) for c in chunks), encoding="utf-8")

    embed_file = embed_dir / "embeddings_gemini-embedding-2_768.jsonl"
    embed_file.write_text("\n".join(lines), encoding="utf-8")

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_conn.__enter__.return_value = mock_conn

    # 1. MAX(version) = 2, 2. current DB rows match chunks exactly
    mock_cursor.fetchone.return_value = (2,)
    mock_cursor.fetchall.return_value = db_rows

    with patch("psycopg.connect", return_value=mock_conn):
        res = load_kb_to_db(
            chunks_file=chunks_file,
            embeddings_file=embed_file,
            manifest_file=raw_dir / "manifest.json",
            db_url="postgresql://dummy:dummy@localhost:5432/dummy",
        )

    assert res["status"] == "no_change"
    assert res["current_version"] == 2
    assert res["added"] == 0
    assert res["modified"] == 0
    assert res["removed"] == 0


def test_load_kb_versioning_add_only(tmp_path):
    raw_dir = tmp_path / "raw"
    chunks_dir = tmp_path / "chunks"
    embed_dir = tmp_path / "embeddings"

    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    manifest = [{"law_id": "road_traffic_act", "mst": "281875"}]
    (raw_dir / "manifest.json").write_text(json_dumps(manifest), encoding="utf-8")

    chunks = []
    lines = []
    db_rows = []
    for i in range(1, 910):
        c_id = f"road_traffic_act:{i}:0:0"
        h = f"hash_{i}"
        chunks.append({
            "chunk_id": c_id,
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "mst": "281875",
            "article_no": str(i),
            "paragraph_no": None,
            "item_no": None,
            "title": f"제목{i}",
            "text": f"[도로교통법 제{i}조(제목{i})] 본문",
            "effective_date": "20260701",
            "promulgation_date": "20251230",
            "content_hash": h,
        })
        lines.append(json_dumps({"content_hash": h, "chunk_id": c_id, "embedding": [0.1] * 768}))
        # DB only has chunks up to 908 (chunk 909 is added)
        if i < 909:
            db_rows.append((c_id, h))

    chunks_file = chunks_dir / "law_chunks.jsonl"
    chunks_file.write_text("\n".join(json_dumps(c) for c in chunks), encoding="utf-8")

    embed_file = embed_dir / "embeddings_gemini-embedding-2_768.jsonl"
    embed_file.write_text("\n".join(lines), encoding="utf-8")

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_conn.__enter__.return_value = mock_conn

    mock_cursor.fetchone.return_value = (2,)
    mock_cursor.fetchall.return_value = db_rows

    with patch("psycopg.connect", return_value=mock_conn):
        res = load_kb_to_db(
            chunks_file=chunks_file,
            embeddings_file=embed_file,
            manifest_file=raw_dir / "manifest.json",
            db_url="postgresql://dummy:dummy@localhost:5432/dummy",
        )

    assert res["status"] == "success"
    assert res["kb_version"] == 3
    assert res["added"] == 1
    assert res["modified"] == 0
    assert res["removed"] == 0
    assert res["added_cids"] == ["road_traffic_act:909:0:0"]


def test_load_kb_versioning_modified_and_removed(tmp_path):
    raw_dir = tmp_path / "raw"
    chunks_dir = tmp_path / "chunks"
    embed_dir = tmp_path / "embeddings"

    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    manifest = [{"law_id": "road_traffic_act", "mst": "281875"}]
    (raw_dir / "manifest.json").write_text(json_dumps(manifest), encoding="utf-8")

    chunks = []
    lines = []
    db_rows = []
    for i in range(1, 910):
        c_id = f"road_traffic_act:{i}:0:0"
        h = f"hash_{i}"
        chunks.append({
            "chunk_id": c_id,
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "mst": "281875",
            "article_no": str(i),
            "paragraph_no": None,
            "item_no": None,
            "title": f"제목{i}",
            "text": f"[도로교통법 제{i}조(제목{i})] 본문",
            "effective_date": "20260701",
            "promulgation_date": "20251230",
            "content_hash": h,
        })
        lines.append(json_dumps({"content_hash": h, "chunk_id": c_id, "embedding": [0.1] * 768}))
        if i == 1:
            # Chunk 1 has modified content hash in DB
            db_rows.append((c_id, "old_hash_1"))
        else:
            db_rows.append((c_id, h))

    # Extra row in DB that is no longer in scope -> removed
    db_rows.append(("road_traffic_act:extra:0:0", "extra_hash"))

    chunks_file = chunks_dir / "law_chunks.jsonl"
    chunks_file.write_text("\n".join(json_dumps(c) for c in chunks), encoding="utf-8")

    embed_file = embed_dir / "embeddings_gemini-embedding-2_768.jsonl"
    embed_file.write_text("\n".join(lines), encoding="utf-8")

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_conn.__enter__.return_value = mock_conn

    mock_cursor.fetchone.return_value = (2,)
    mock_cursor.fetchall.return_value = db_rows

    with patch("psycopg.connect", return_value=mock_conn):
        res = load_kb_to_db(
            chunks_file=chunks_file,
            embeddings_file=embed_file,
            manifest_file=raw_dir / "manifest.json",
            db_url="postgresql://dummy:dummy@localhost:5432/dummy",
        )

    assert res["status"] == "success"
    assert res["kb_version"] == 3
    assert res["added"] == 0
    assert res["modified"] == 1
    assert res["removed"] == 1
    assert res["modified_cids"] == ["road_traffic_act:1:0:0"]
    assert res["removed_cids"] == ["road_traffic_act:extra:0:0"]


def test_load_kb_dry_run_option(tmp_path):
    raw_dir = tmp_path / "raw"
    chunks_dir = tmp_path / "chunks"
    embed_dir = tmp_path / "embeddings"

    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    manifest = [{"law_id": "road_traffic_act", "mst": "281875"}]
    (raw_dir / "manifest.json").write_text(json_dumps(manifest), encoding="utf-8")

    chunks = []
    lines = []
    for i in range(1, 910):
        c_id = f"road_traffic_act:{i}:0:0"
        h = f"hash_{i}"
        chunks.append({
            "chunk_id": c_id,
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "mst": "281875",
            "article_no": str(i),
            "paragraph_no": None,
            "item_no": None,
            "title": f"제목{i}",
            "text": f"[도로교통법 제{i}조(제목{i})] 본문",
            "effective_date": "20260701",
            "promulgation_date": "20251230",
            "content_hash": h,
        })
        lines.append(json_dumps({"content_hash": h, "chunk_id": c_id, "embedding": [0.1] * 768}))

    chunks_file = chunks_dir / "law_chunks.jsonl"
    chunks_file.write_text("\n".join(json_dumps(c) for c in chunks), encoding="utf-8")

    embed_file = embed_dir / "embeddings_gemini-embedding-2_768.jsonl"
    embed_file.write_text("\n".join(lines), encoding="utf-8")

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_conn.__enter__.return_value = mock_conn

    # DB currently empty (version 0, 0 chunks)
    mock_cursor.fetchone.return_value = (0,)
    mock_cursor.fetchall.return_value = []

    with patch("psycopg.connect", return_value=mock_conn):
        res = load_kb_to_db(
            chunks_file=chunks_file,
            embeddings_file=embed_file,
            manifest_file=raw_dir / "manifest.json",
            db_url="postgresql://dummy:dummy@localhost:5432/dummy",
            dry_run=True,
        )

    assert res["status"] == "dry_run"
    assert res["new_version"] == 1
    assert res["added"] == 909
    assert res["dry_run"] is True


def json_dumps(obj):
    import json
    return json.dumps(obj, ensure_ascii=False)

