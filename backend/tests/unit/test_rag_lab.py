"""Offline unit tests for eval/rag_lab pure functions (span overlap, metrics, split mapping, budget guard)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.rag_lab.budget_guard import BudgetExceededError, BudgetGuard
from eval.rag_lab.chunking import (
    GoldChunkSpan,
    build_canonical_articles,
    build_condition_documents,
    check_chunk_hit_article_paragraph,
    check_chunk_hit_span,
    classify_chunk_unit,
    intervals_overlap,
    split_header_and_body,
)
from eval.rag_lab.embedders import l2_normalize
from eval.rag_lab.retrieval_runner import (
    aggregate_query_metrics,
    check_chunk_hit_expanded_span,
    compute_metrics_from_hit_flags,
)


def _make_sample_scoped_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "road_traffic_act:19:1",
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "article_no": "19",
            "paragraph_no": 1,
            "item_no": None,
            "title": "안전거리 확보 등",
            "text": "[도로교통법 제19조(안전거리 확보 등) 제1항] 모든 차의 운전자는 같은 방향으로 가고 있는 앞차의 뒤를 따르는 경우에는 앞차가 갑자기 정지하게 되는 경우 그 앞차와의 충돌을 피할 수 있는 필요한 거리를 확보하여야 한다.",
        },
        {
            "chunk_id": "road_traffic_act:19:3",
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "article_no": "19",
            "paragraph_no": 3,
            "item_no": None,
            "title": "안전거리 확보 등",
            "text": "[도로교통법 제19조(안전거리 확보 등) 제3항] 모든 차의 운전자는 차의 진로를 변경하려는 경우에 그 변경하려는 방향으로 오고 있는 다른 차의 정상적인 통행에 장애를 줄 우려가 있을 때에는 진로를 변경하여서는 아니 된다.",
        },
        {
            "chunk_id": "road_traffic_act:19:4",
            "law_id": "road_traffic_act",
            "law_name": "도로교통법",
            "article_no": "19",
            "paragraph_no": 4,
            "item_no": None,
            "title": "안전거리 확보 등",
            "text": "[도로교통법 제19조(안전거리 확보 등) 제4항] 모든 차의 운전자는 위험방지를 위한 경우와 그 밖의 부득이한 경우가 아니면 운전하는 차를 갑자기 정지시키거나 속도를 줄이는 등의 급제동을 하여서는 아니 된다.",
        },
        {
            "chunk_id": "enforcement_decree:annex8:15",
            "law_id": "enforcement_decree",
            "law_name": "도로교통법 시행령",
            "article_no": "별표8",
            "paragraph_no": None,
            "item_no": "15",
            "title": "범칙행위 및 범칙금액표(운전자)",
            "text": "[도로교통법 시행령 별표 8 범칙행위 및 범칙금액표(운전자) 15호] 진로변경 금지 위반 (법 제19조제3항): 승합자동차등 3만원, 승용자동차등 3만원",
        },
    ]


class TestIntervalAndSpanHit:
    def test_intervals_overlap_cases(self) -> None:
        # Disjoint
        assert intervals_overlap(0, 10, 12, 20) is False
        # Touching boundary [0, 10) and [10, 20) -> half-open intervals do NOT overlap
        assert intervals_overlap(0, 10, 10, 20) is False
        # Single-char overlap
        assert intervals_overlap(0, 11, 10, 20) is True
        # Containment
        assert intervals_overlap(5, 50, 10, 20) is True

    def test_check_chunk_hit_span_and_article_paragraph(self) -> None:
        chunks = _make_sample_scoped_chunks()
        _, gold_lookup = build_canonical_articles(chunks)

        g19_3 = gold_lookup["road_traffic_act:19:3"]
        g19_1 = gold_lookup["road_traffic_act:19:1"]

        # Exact span match on 19:3
        meta_hit = {
            "law_id": "road_traffic_act",
            "article_no": "19",
            "span_start": g19_3.span_start + 5,
            "span_end": g19_3.span_end - 5,
            "covered_units": [g19_3.article_paragraph_key],
        }
        assert check_chunk_hit_span(meta_hit, ["road_traffic_act:19:3"], gold_lookup) is True
        assert check_chunk_hit_article_paragraph(meta_hit, ["road_traffic_act:19:3"], gold_lookup) is True

        # Same article (19), but only covering paragraph 1 when gold is paragraph 3
        meta_miss_para = {
            "law_id": "road_traffic_act",
            "article_no": "19",
            "span_start": g19_1.span_start,
            "span_end": g19_1.span_end,
            "covered_units": [g19_1.article_paragraph_key],
        }
        assert check_chunk_hit_span(meta_miss_para, ["road_traffic_act:19:3"], gold_lookup) is False
        assert check_chunk_hit_article_paragraph(meta_miss_para, ["road_traffic_act:19:3"], gold_lookup) is False

        # Different law/article with overlapping numeric indices must NOT hit
        meta_wrong_article = {
            "law_id": "road_traffic_act",
            "article_no": "20",
            "span_start": g19_3.span_start,
            "span_end": g19_3.span_end,
            "covered_units": [("road_traffic_act", "20", 3, None)],
        }
        assert check_chunk_hit_span(meta_wrong_article, ["road_traffic_act:19:3"], gold_lookup) is False
        assert check_chunk_hit_article_paragraph(meta_wrong_article, ["road_traffic_act:19:3"], gold_lookup) is False

    def test_check_chunk_hit_expanded_span_for_c4(self) -> None:
        chunks = _make_sample_scoped_chunks()
        articles, gold_lookup = build_canonical_articles(chunks)
        c4_docs = build_condition_documents("C4", chunks, articles, gold_lookup)

        # In C4, chunk 19:3 has neighbors 19:1 (prev) and 19:4 (next) appended
        doc_19_3 = next(d for d in c4_docs if d.metadata["base_chunk_id"] == "road_traffic_act:19:3")
        # Primary span only covers 19:3, not 19:4
        assert check_chunk_hit_span(doc_19_3.metadata, ["road_traffic_act:19:4"], gold_lookup) is False
        # Expanded span covers 19:1 through 19:4
        assert check_chunk_hit_expanded_span(doc_19_3.metadata, ["road_traffic_act:19:4"], gold_lookup) is True


class TestMetricsCalculation:
    def test_compute_metrics_from_hit_flags(self) -> None:
        m_rank1 = compute_metrics_from_hit_flags([True, False, False, False, False, False, False, False])
        assert m_rank1 == {"hit@1": 1.0, "hit@3": 1.0, "hit@5": 1.0, "hit@8": 1.0, "MRR": 1.0}

        m_rank3 = compute_metrics_from_hit_flags([False, False, True, False, True, False, False, False])
        assert m_rank3["hit@1"] == 0.0
        assert m_rank3["hit@3"] == 1.0
        assert m_rank3["hit@5"] == 1.0
        assert math.isclose(m_rank3["MRR"], 1.0 / 3.0, rel_tol=1e-6)

        m_rank6 = compute_metrics_from_hit_flags([False, False, False, False, False, True, False, False])
        assert m_rank6["hit@3"] == 0.0
        assert m_rank6["hit@5"] == 0.0
        assert m_rank6["hit@8"] == 1.0
        assert math.isclose(m_rank6["MRR"], 1.0 / 6.0, rel_tol=1e-6)

        m_miss = compute_metrics_from_hit_flags([False] * 8)
        assert m_miss == {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "hit@8": 0.0, "MRR": 0.0}

    def test_aggregate_query_metrics(self) -> None:
        rows = [
            {"span_hit@1": 1.0, "span_hit@3": 1.0, "span_hit@5": 1.0, "span_hit@8": 1.0, "span_MRR": 1.0},
            {"span_hit@1": 0.0, "span_hit@3": 1.0, "span_hit@5": 1.0, "span_hit@8": 1.0, "span_MRR": 0.5},
            {"span_hit@1": 0.0, "span_hit@3": 0.0, "span_hit@5": 0.0, "span_hit@8": 0.0, "span_MRR": 0.0},
            {"span_hit@1": 0.0, "span_hit@3": 0.0, "span_hit@5": 1.0, "span_hit@8": 1.0, "span_MRR": 0.25},
        ]
        agg = aggregate_query_metrics(rows, prefix="span")
        assert agg["count"] == 4
        assert agg["hit@1"] == 0.25
        assert agg["hit@3"] == 0.5
        assert agg["hit@5"] == 0.75
        assert agg["hit@8"] == 0.75
        assert agg["MRR"] == 0.4375


class TestChunkingAndSplitMapping:
    def test_split_header_and_classify_unit(self) -> None:
        chunks = _make_sample_scoped_chunks()
        h, b = split_header_and_body(chunks[0]["text"])
        assert h == "[도로교통법 제19조(안전거리 확보 등) 제1항]"
        assert b.startswith("모든 차의 운전자는")
        assert classify_chunk_unit(chunks[0]) == "hang"
        assert classify_chunk_unit(chunks[3]) == "annex8"

    def test_canonical_article_spans_are_disjoint_and_ordered(self) -> None:
        chunks = _make_sample_scoped_chunks()
        articles, gold_lookup = build_canonical_articles(chunks)
        art19 = articles[("road_traffic_act", "19")]
        assert len(art19.chunk_spans) == 3
        for idx, sp in enumerate(art19.chunk_spans):
            assert 0 <= sp.span_start < sp.span_end <= len(art19.full_text)
            if idx > 0:
                prev = art19.chunk_spans[idx - 1]
                assert prev.span_end < sp.span_start
                assert not intervals_overlap(prev.span_start, prev.span_end, sp.span_start, sp.span_end)

    def test_recursive_splitter_mapping_preserves_gold_coverage(self) -> None:
        chunks = _make_sample_scoped_chunks()
        articles, gold_lookup = build_canonical_articles(chunks)
        docs_c1 = build_condition_documents("C1_o30", chunks, articles, gold_lookup)
        assert len(docs_c1) >= 2
        # Every gold chunk in sample must be hit by at least one split document in C1_o30
        for gid in gold_lookup:
            assert any(check_chunk_hit_span(d.metadata, [gid], gold_lookup) for d in docs_c1)
            assert any(check_chunk_hit_article_paragraph(d.metadata, [gid], gold_lookup) for d in docs_c1)

        docs_c5 = build_condition_documents("C5", chunks, articles, gold_lookup)
        assert len(docs_c5) == len(chunks)
        for d in docs_c5:
            assert not d.page_content.startswith("[도로교통법")


class TestBudgetGuardAndNormalization:
    def test_budget_guard_enforces_call_and_usd_limits(self) -> None:
        guard = BudgetGuard(max_budget_usd=0.05, max_calls=2)
        assert guard.remaining_calls == 2
        assert math.isclose(guard.remaining_budget_usd, 0.05)

        guard.record_call(cost_usd=0.02, label="test_call_1", calls=1)
        assert guard.used_calls == 1
        assert guard.remaining_calls == 1
        assert math.isclose(guard.remaining_budget_usd, 0.03)

        # Exceeding USD budget on 2nd call raises BudgetExceededError
        with pytest.raises(BudgetExceededError, match="budget exceeded"):
            guard.check_can_call(estimated_cost_usd=0.04, calls=1)

        # Within USD budget on 2nd call succeeds
        guard.record_call(cost_usd=0.02, label="test_call_2", calls=1)
        assert guard.used_calls == 2
        assert guard.remaining_calls == 0

        # Exceeding max_calls on 3rd call raises BudgetExceededError
        with pytest.raises(BudgetExceededError, match="call limit exceeded"):
            guard.record_call(cost_usd=0.0, label="test_call_3", calls=1)

        # Default Stage 1 guard (0 calls, $0.00 budget) blocks any paid LLM call immediately
        zero_guard = BudgetGuard(max_budget_usd=0.0, max_calls=0)
        with pytest.raises(BudgetExceededError):
            zero_guard.record_call(cost_usd=0.0, calls=1)

    def test_l2_normalize(self) -> None:
        vec, orig_norm, was_norm = l2_normalize([3.0, 4.0])
        assert math.isclose(orig_norm, 5.0)
        assert was_norm is True
        assert math.isclose(math.sqrt(sum(x * x for x in vec)), 1.0)

        unit_vec, orig_norm2, was_norm2 = l2_normalize([0.6, 0.8])
        assert math.isclose(orig_norm2, 1.0)
        assert was_norm2 is False
        assert unit_vec == [0.6, 0.8]


class TestStage2PureFunctions:
    def test_prompt_hashes_and_files_exist(self) -> None:
        from eval.rag_lab.rag_metrics import compute_prompt_hash, get_all_prompt_hashes

        hashes = get_all_prompt_hashes()
        assert "rag_r2_system.md" in hashes
        assert "rag_r3_retry.md" in hashes
        assert "rag_r0_closed_book.md" in hashes
        for name, info in hashes.items():
            assert len(info["sha256"]) == 64
            assert len(info["md5"]) == 32
            assert int(info["lines"]) > 0
            single = compute_prompt_hash(info["path"])
            assert single["sha256"] == info["sha256"]

    def test_parse_rag_json_response_variants(self) -> None:
        from eval.rag_lab.rag_metrics import parse_rag_json_response

        # 1. Standard JSON string
        parsed, err = parse_rag_json_response(
            '{"answer": "도로교통법 제14조 제5항 위반입니다.", "citations": ["road_traffic_act:14:5:0", "road_traffic_act:14:5:0"], "abstain": false}'
        )
        assert err is None
        assert parsed is not None
        assert parsed["citations"] == ["road_traffic_act:14:5:0"]
        assert parsed["abstain"] is False

        # 2. Content block list from langchain-google-genai
        block_list = [
            {
                "type": "text",
                "text": '```json\n{"answer": "근거 없음", "citations": [], "abstain": true}\n```',
                "extras": {"signature": "abc"},
            }
        ]
        parsed2, err2 = parse_rag_json_response(block_list)
        assert err2 is None
        assert parsed2 == {"answer": "근거 없음", "citations": [], "abstain": True}

        # 3. <think> block stripping
        with_think = '<think>Thinking...</think>\n{"answer": "제19조 제3항", "citations": ["road_traffic_act:19:3:0"], "abstain": false}'
        parsed3, err3 = parse_rag_json_response(with_think)
        assert err3 is None
        assert parsed3 is not None
        assert parsed3["citations"] == ["road_traffic_act:19:3:0"]

        # 4. Invalid JSON or missing keys
        parsed_bad, err_bad = parse_rag_json_response('{"answer": "only answer"}')
        assert parsed_bad is None
        assert err_bad == "missing_keys:citations,abstain"

    def test_extract_law_references_korean_patterns(self) -> None:
        from eval.rag_lab.rag_metrics import extract_law_references

        text = (
            "도로교통법 제14조(차로의 설치 등) 제5항 및 제13조의2 제1항에 따르며, "
            "근거 법조문은 도로교통법 제13조제1항부터 제3항까지 및 제5항, 시행령 별표 8입니다."
        )
        refs = extract_law_references(text)
        assert ("14", 5) in refs
        assert ("13의2", 1) in refs
        assert ("13", 1) in refs
        assert ("13", 2) in refs
        assert ("13", 3) in refs
        assert ("13", 5) in refs
        assert ("별표8", None) in refs

    def test_verify_citations_and_evaluate_single_rag_output(self) -> None:
        from eval.rag_lab.rag_metrics import (
            compute_paired_win_loss_tie,
            evaluate_single_rag_output,
            verify_citations_and_references,
        )

        chunks = _make_sample_scoped_chunks()
        articles, gold_lookup = build_canonical_articles(chunks)
        docs_c0 = build_condition_documents("C0", chunks, articles, gold_lookup)
        chunk_lookup = {d.metadata["chunk_id"]: {**d.metadata, "content": d.page_content} for d in docs_c0}

        retrieved = [
            chunk_lookup["road_traffic_act:19:1"],
            chunk_lookup["road_traffic_act:19:3"],
        ]

        # Valid citation + valid article ref
        good_parsed = {
            "answer": "도로교통법 제19조 제1항에 따라 안전거리를 확보해야 합니다.",
            "citations": ["road_traffic_act:19:1"],
            "abstain": False,
        }
        ver_good = verify_citations_and_references(parsed=good_parsed, retrieved_chunks=retrieved)
        assert ver_good["passed"] is True
        assert ver_good["hallucinated_citations"] == []
        assert ver_good["hallucinated_refs"] == []

        metrics_good = evaluate_single_rag_output(
            parsed=good_parsed,
            retrieved_chunks=retrieved,
            gold_ids=["road_traffic_act:19:1"],
            gold_spans=gold_lookup,  # type: ignore[arg-type]
            gold_chunks=[chunk_lookup["road_traffic_act:19:1"]],
            chunk_lookup=chunk_lookup,
        )
        assert math.isclose(metrics_good["citation_validity"], 1.0)
        assert math.isclose(metrics_good["citation_precision"], 1.0)
        assert math.isclose(metrics_good["citation_recall"], 1.0)
        assert math.isclose(metrics_good["article_match_rate"], 1.0)

        # Hallucinated citation + hallucinated article ref
        bad_parsed = {
            "answer": "도로교통법 제99조 제2항에 따라 처벌됩니다.",
            "citations": ["road_traffic_act:99:2"],
            "abstain": False,
        }
        ver_bad = verify_citations_and_references(parsed=bad_parsed, retrieved_chunks=retrieved)
        assert ver_bad["passed"] is False
        assert ver_bad["hallucinated_citations"] == ["road_traffic_act:99:2"]
        assert ver_bad["hallucinated_refs"] == ["99:2"]

        metrics_bad = evaluate_single_rag_output(
            parsed=bad_parsed,
            retrieved_chunks=retrieved,
            gold_ids=["road_traffic_act:19:1"],
            gold_spans=gold_lookup,  # type: ignore[arg-type]
            gold_chunks=[chunk_lookup["road_traffic_act:19:1"]],
            chunk_lookup=chunk_lookup,
        )
        assert math.isclose(metrics_bad["citation_validity"], 0.0)
        assert math.isclose(metrics_bad["citation_recall"], 0.0)
        assert metrics_bad["hallucinated_citation_count"] == 1
        assert metrics_bad["hallucinated_article_count"] == 1

        paired = compute_paired_win_loss_tie(
            [{"qid": "q1", "citation_recall": 1.0}, {"qid": "q2", "citation_recall": 0.0}],
            [{"qid": "q1", "citation_recall": 0.0}, {"qid": "q2", "citation_recall": 0.0}],
            metric_key="citation_recall",
        )
        assert paired == {"n_paired": 2, "metric": "citation_recall", "a_wins": 1, "b_wins": 0, "ties": 1}

    def test_langgraph_r3_retry_and_jev_schema_validation_offline(self) -> None:
        from eval.rag_lab.rag_graph import RAGGraphState, build_rag_langgraph
        from eval.rag_lab.run_jev_judge import build_jev_payload, validate_jev_response_schema

        chunks = _make_sample_scoped_chunks()
        articles, gold_lookup = build_canonical_articles(chunks)
        docs_c0 = build_condition_documents("C0", chunks, articles, gold_lookup)
        chunk_lookup = {d.metadata["chunk_id"]: {**d.metadata, "content": d.page_content} for d in docs_c0}

        def fake_retriever(qid: str, method: str, top_k: int):
            return [chunk_lookup["road_traffic_act:19:1"]]

        call_counter = {"count": 0}

        def fake_generator(state: RAGGraphState, is_r3_retry: bool):
            call_counter["count"] += 1
            if not is_r3_retry:
                # First call returns a hallucinated chunk_id to trigger R3 retry
                return {
                    "raw_response": '{"answer": "제19조 제1항", "citations": ["hallucinated:99:1"], "abstain": false}',
                    "parsed_response": {
                        "answer": "제19조 제1항",
                        "citations": ["hallucinated:99:1"],
                        "abstain": False,
                    },
                    "parse_error": None,
                    "parse_retries": 0,
                    "initial_parse_failed": False,
                    "llm_calls": 1,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "reasoning_tokens": 0,
                    "total_tokens": 120,
                    "latency_ms": 50.0,
                    "cost_usd": 0.0,
                    "ratelimit_headers": {},
                    "error": None,
                }
            # Second call (R3 retry) fixes the citation
            return {
                "raw_response": '{"answer": "도로교통법 제19조 제1항", "citations": ["road_traffic_act:19:1"], "abstain": false}',
                "parsed_response": {
                    "answer": "도로교통법 제19조 제1항",
                    "citations": ["road_traffic_act:19:1"],
                    "abstain": False,
                },
                "parse_error": None,
                "parse_retries": 0,
                "initial_parse_failed": False,
                "llm_calls": 1,
                "input_tokens": 130,
                "output_tokens": 25,
                "reasoning_tokens": 0,
                "total_tokens": 155,
                "latency_ms": 60.0,
                "cost_usd": 0.0,
                "ratelimit_headers": {},
                "error": None,
            }

        graph = build_rag_langgraph(
            retriever_fn=fake_retriever,
            generator_fn=fake_generator,
            judge_fn=None,
            gold_spans_by_id=gold_lookup,
            chunk_lookup=chunk_lookup,
        )
        final_state = graph.invoke(
            {
                "run_id": "test_r3",
                "condition": "R3",
                "retrieval_method": "hybrid",
                "model_key": "fake",
                "dataset": "v2",
                "qid": "q1",
                "query": "앞차와의 안전거리 기준은?",
                "gold_ids": ["road_traffic_act:19:1"],
                "top_k": 5,
                "judge_enabled": False,
            }
        )
        assert call_counter["count"] == 2
        assert final_state["r3_retried"] is True
        assert final_state["verification"]["passed"] is True
        assert final_state["llm_calls"] == 2
        assert math.isclose(final_state["metrics"]["citation_validity"], 1.0)
        assert math.isclose(final_state["metrics"]["citation_recall"], 1.0)

        payload = build_jev_payload(
            query="앞차와의 안전거리 기준은?",
            retrieved_chunks=[chunk_lookup["road_traffic_act:19:1"]],
            answer="도로교통법 제19조 제1항",
            citations=["road_traffic_act:19:1"],
            abstain=False,
        )
        assert payload["questions"]["faithfulness"]["type"] == "choice"
        ok, err = validate_jev_response_schema(
            {
                "model": "jev-latest",
                "answers": {
                    "faithfulness": {
                        "type": "choice",
                        "choice": "supported",
                        "confidence": 0.96,
                        "probabilities": {"supported": 0.96, "partially": 0.03, "unsupported": 0.01},
                    }
                },
                "usage": {"input_tokens": 150, "output_tokens": 10},
            }
        )
        assert ok is True
        assert err is None

    def test_compute_abstention_metrics(self) -> None:
        from eval.rag_lab.rag_metrics import compute_abstention_metrics

        empty = compute_abstention_metrics([])
        assert empty["count"] == 0
        assert empty["abstention_accuracy"] == 0.0

        rows = [
            {
                "abstain": True,
                "hallucinated_citation_count": 0,
                "latency_ms": 1000.0,
                "input_tokens": 500,
                "output_tokens": 50,
                "reasoning_tokens": 10,
                "total_tokens": 550,
            },
            {
                "abstain": False,
                "hallucinated_citation_count": 1,
                "latency_ms": 1500.0,
                "input_tokens": 600,
                "output_tokens": 80,
                "reasoning_tokens": 20,
                "total_tokens": 680,
            },
        ]
        res = compute_abstention_metrics(rows)
        assert res["count"] == 2
        assert res["abstain_count"] == 1
        assert res["non_abstain_count"] == 1
        assert math.isclose(res["abstention_accuracy"], 0.5)
        assert res["hallucinated_citation_total"] == 1
        assert math.isclose(res["mean_latency_ms"], 1250.0)
        assert res["total_tokens"] == 1230
        assert res["reasoning_tokens"] == 30

