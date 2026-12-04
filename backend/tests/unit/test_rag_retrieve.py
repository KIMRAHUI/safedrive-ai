import pytest

from app.rag.citations import find_citing_penalties, parse_article_citations
from app.rag.retrieve import (
    build_legal_context,
    compute_rrf,
    tokenize,
    type_hybrid_search,
)


def compute_eval_metrics_for_query(
    retrieved_chunk_ids: list[str],
    gold_chunk_ids: list[str],
    ks: list[int] = (1, 3, 5, 8),
) -> tuple[dict[int, float], float]:
    """Helper to compute hit@k and MRR for a single query."""
    hits = {}
    gold_set = set(gold_chunk_ids)

    for k in ks:
        top_k = retrieved_chunk_ids[:k]
        hits[k] = 1.0 if any(cid in gold_set for cid in top_k) else 0.0

    mrr = 0.0
    for rank, cid in enumerate(retrieved_chunk_ids[:8], 1):
        if cid in gold_set:
            mrr = 1.0 / rank
            break

    return hits, mrr


def test_rrf_combination():
    vec_res = [
        {"chunk_id": "a", "content": "Doc A"},
        {"chunk_id": "b", "content": "Doc B"},
        {"chunk_id": "c", "content": "Doc C"},
    ]
    bm25_res = [
        {"chunk_id": "c", "content": "Doc C"},
        {"chunk_id": "a", "content": "Doc A"},
        {"chunk_id": "d", "content": "Doc D"},
    ]

    rrf_res = compute_rrf(vec_res, bm25_res, top_k=4, c=60)
    res_ids = [item["chunk_id"] for item in rrf_res]

    assert res_ids == ["a", "c", "b", "d"]
    score_a = 1.0 / 61.0 + 1.0 / 62.0
    assert pytest.approx(rrf_res[0]["rrf_score"], rel=1e-4) == score_a
    assert rrf_res[0]["vector_rank"] == 1
    assert rrf_res[0]["bm25_rank"] == 2


def test_tokenizer_legal_citations_and_morphemes():
    text = "도로교통법 제14조 제5항에 따른 진로변경"
    tokens = tokenize(text)

    assert "제14조" in tokens
    assert "제5항" in tokens
    assert "진로" in tokens or "진로변경" in tokens
    assert "변경" in tokens or "진로변경" in tokens


def test_parse_article_citations_patterns():
    # Test range: "제13조제1항부터 제3항" -> {(13,1), (13,2), (13,3)}
    c1 = parse_article_citations("제13조제1항부터 제3항")
    c1_int = {(int(a) if a.isdigit() else a, p) for a, p in c1}
    assert (13, 1) in c1_int
    assert (13, 2) in c1_int
    assert (13, 3) in c1_int

    # Test enumeration: "제14조제2항ㆍ제3항ㆍ제5항" -> {(14,2), (14,3), (14,5)}
    c2 = parse_article_citations("제14조제2항ㆍ제3항ㆍ제5항")
    c2_int = {(int(a) if a.isdigit() else a, p) for a, p in c2}
    assert (14, 2) in c2_int
    assert (14, 3) in c2_int
    assert (14, 5) in c2_int


def test_find_citing_penalties_with_override():
    dummy_chunks = [
        {
            "chunk_id": "road_traffic_act:156:0:1",
            "title": "벌칙",
            "content": "[도로교통법 제156조(벌칙)] 제13조제1항부터 제3항까지, 제14조제2항ㆍ제3항ㆍ제5항을 위반한 사람",
        },
        {
            "chunk_id": "road_traffic_act:160:3:0",
            "title": "과태료",
            "content": "[도로교통법 제160조(과태료)] 제13조제1항ㆍ제3항ㆍ제5항, 제14조제2항ㆍ제5항을 위반한 사실",
        },
        {
            "chunk_id": "road_traffic_act:153:2:0",
            "title": "벌칙",
            "content": "[도로교통법 제153조(벌칙)] 제13조제3항을 고의로 위반하여 운전한 사람",
        },
        {
            "chunk_id": "road_traffic_act:161:1:0",
            "title": "과태료의 부과ㆍ징수 등",
            "content": "[도로교통법 제161조(과태료의 부과ㆍ징수 등)] 제160조제1항부터 제3항까지, 제13조제3항을 위반한 경우",
        },
    ]

    res_14_5 = find_citing_penalties("14", 5, chunks_override=dummy_chunks)
    assert res_14_5 == {"road_traffic_act:156:0:1", "road_traffic_act:160:3:0"}

    res_13_3 = find_citing_penalties("13", 3, chunks_override=dummy_chunks)
    assert res_13_3 == {
        "road_traffic_act:153:2:0",
        "road_traffic_act:156:0:1",
        "road_traffic_act:160:3:0",
        "road_traffic_act:161:1:0",
    }


def test_metrics_calculation_small_dummy():
    gold = ["target_chunk"]

    retrieved_1 = ["target_chunk", "other_1", "other_2"]
    hits_1, mrr_1 = compute_eval_metrics_for_query(retrieved_1, gold)
    assert hits_1[1] == 1.0
    assert hits_1[3] == 1.0
    assert hits_1[5] == 1.0
    assert hits_1[8] == 1.0
    assert mrr_1 == 1.0

    retrieved_3 = ["other_1", "other_2", "target_chunk", "other_3"]
    hits_3, mrr_3 = compute_eval_metrics_for_query(retrieved_3, gold)
    assert hits_3[1] == 0.0
    assert hits_3[3] == 1.0
    assert hits_3[5] == 1.0
    assert hits_3[8] == 1.0
    assert pytest.approx(mrr_3) == 1.0 / 3.0

    retrieved_miss = ["other_" + str(i) for i in range(10)]
    hits_m, mrr_m = compute_eval_metrics_for_query(retrieved_miss, gold)
    assert hits_m[1] == 0.0
    assert hits_m[3] == 0.0
    assert hits_m[5] == 0.0
    assert hits_m[8] == 0.0
    assert mrr_m == 0.0


def test_search_targets_all_current_rows_across_mixed_versions():
    from unittest.mock import MagicMock, patch
    from app.rag.citations import find_citing_penalties
    from app.rag.retrieve import (
        get_bm25_index,
        get_current_chunk_count,
        reset_bm25_index,
        vector_search,
    )

    reset_bm25_index()

    mock_active_rows = [
        ("chunk_v1", "중앙선 통행 원칙"),
        ("chunk_v2", "별표8 범칙금 기준"),
    ]

    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    def execute_mock(sql, params=None):
        sql_clean = " ".join(sql.split())
        assert "kb_version = (SELECT max(version)" not in sql_clean
        assert "is_current = true" in sql_clean or "is_current = true" in sql

        if "count(*)" in sql.lower():
            mock_cur.fetchone.return_value = (2,)
        elif "title like '%벌칙%'" in sql.lower():
            mock_cur.fetchall.return_value = [
                ("road_traffic_act:156:0:1", "벌칙", "[도로교통법 제156조] 제13조제3항을 위반한 사람"),
                ("enforcement_decree:annex8:5", "별표8", "5. 중앙선 침범(제13조제3항)"),
            ]
        elif "1 - (embedding <=> %s::vector)" in sql:
            mock_cur.fetchall.return_value = [
                ("chunk_v1", "중앙선 통행 원칙", 0.9),
                ("chunk_v2", "별표8 범칙금 기준", 0.85),
            ]
        else:
            mock_cur.fetchall.return_value = mock_active_rows

    mock_cur.execute.side_effect = execute_mock

    with patch("psycopg.connect", return_value=mock_conn):
        count = get_current_chunk_count("postgresql://mock")
        assert count == 2

        idx = get_bm25_index("postgresql://mock")
        assert len(idx.chunks) == 2
        assert idx.chunk_ids == ["chunk_v1", "chunk_v2"]

        with patch("app.rag.retrieve.get_query_embedding", return_value=([0.1] * 768, True)):
            v_res = vector_search("중앙선", k=2, db_url="postgresql://mock")
            assert len(v_res) == 2
            assert [r["chunk_id"] for r in v_res] == ["chunk_v1", "chunk_v2"]

        citing = find_citing_penalties("13", 3, db_url="postgresql://mock")
        assert "road_traffic_act:156:0:1" in citing
        assert "enforcement_decree:annex8:5" in citing

    reset_bm25_index()


def test_bm25_index_count_mismatch_raises_error():
    from unittest.mock import MagicMock, patch
    from app.rag.retrieve import get_bm25_index, reset_bm25_index

    reset_bm25_index()

    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    def execute_mock(sql, params=None):
        if "count(*)" in sql.lower():
            mock_cur.fetchone.return_value = (3,)
        else:
            mock_cur.fetchall.return_value = [("c1", "text 1"), ("c2", "text 2")]

    mock_cur.execute.side_effect = execute_mock

    with patch("psycopg.connect", return_value=mock_conn):
        with pytest.raises(RuntimeError, match="BM25 index document count"):
            get_bm25_index("postgresql://mock")

    reset_bm25_index()
