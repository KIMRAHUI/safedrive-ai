import re
from pathlib import Path

import pytest

from app.rag.annex import parse_annex_8
from app.rag.citations import find_citing_penalties, parse_article_citations


def test_annex_8_parsing():
    decree_file = Path(__file__).resolve().parent.parent.parent.parent / "data" / "law" / "raw" / "enforcement_decree.json"
    if not decree_file.exists():
        pytest.skip("enforcement_decree.json not found")

    chunks, stats = parse_annex_8(decree_file)

    # 1. 항목 수: 91 items + 1 remarks chunk = 92 chunks
    assert stats["total_parsed_items"] == 91
    assert stats["total_chunks"] == 92
    assert len(chunks) == 92

    # 2. chunk_id 중복 없음
    chunk_ids = [c["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    # 3. 모든 항목에 근거 법조문이 있는지 (없으면 그 항목 목록 출력)
    items_without_basis = stats["items_without_basis"]
    print(f"\n[TEST INFO] Items without legal basis in Annex 8: {items_without_basis}")
    # Raw table has 4 deleted items ('17', '18', '28', '38') without legal basis
    assert items_without_basis == ["17", "18", "28", "38"]

    # All other 87 items must have legal basis
    items_with_basis = [c for c in chunks if c["item_no"] not in items_without_basis and c["item_no"] != "비고"]
    assert len(items_with_basis) == 87
    for c in items_with_basis:
        assert "/ 근거 법조문: 도로교통법 제" in c["text"]

    # 4. 아래 [확인]의 두 항목
    # 4.1 "중앙선"이 들어간 청크 (항목 5)
    c_center = [c for c in chunks if "중앙선" in c["text"]]
    assert len(c_center) == 1
    assert c_center[0]["chunk_id"] == "enforcement_decree:annex8:5"
    assert "5. 중앙선 침범, 통행구분 위반" in c_center[0]["text"]
    assert "근거 법조문: 도로교통법 제13조제1항부터 제3항까지 및 제5항" in c_center[0]["text"]

    # 4.2 "진로"가 들어간 청크 (항목 45, 47, 52)
    c_lane = [c for c in chunks if "진로" in c["text"].split("/")[0]]
    lane_ids = {c["chunk_id"] for c in c_lane}
    assert "enforcement_decree:annex8:45" in lane_ids
    assert "enforcement_decree:annex8:47" in lane_ids
    assert "enforcement_decree:annex8:52" in lane_ids

    c_45 = [c for c in chunks if c["chunk_id"] == "enforcement_decree:annex8:45"][0]
    assert "45. 차로통행 준수의무 위반, 지정차로 통행 위반, 차로 너비보다넓은 차 통행 금지 위반(진로변경 금지 장소에서의 진로변경을 포함한다)" in c_45["text"]
    assert "근거 법조문: 도로교통법 제14조제2항·제3항·제5항" in c_45["text"]


def test_annex_8_citations_and_penalties():
    decree_file = Path(__file__).resolve().parent.parent.parent.parent / "data" / "law" / "raw" / "enforcement_decree.json"
    if not decree_file.exists():
        pytest.skip("enforcement_decree.json not found")

    chunks, _ = parse_annex_8(decree_file)

    # find_citing_penalties with chunks_override
    penalties_13_3 = find_citing_penalties("13", 3, chunks_override=chunks)
    assert "enforcement_decree:annex8:5" in penalties_13_3

    penalties_14_5 = find_citing_penalties("14", 5, chunks_override=chunks)
    assert "enforcement_decree:annex8:45" in penalties_14_5


def test_parse_article_citations_expanded_formats():
    assert parse_article_citations("제13조제3항") == {("13", 3)}
    assert parse_article_citations("제14조제2항·제3항·제5항") == {("14", 2), ("14", 3), ("14", 5)}
    assert parse_article_citations("제14조제2항ㆍ제3항ㆍ제5항") == {("14", 2), ("14", 3), ("14", 5)}
    assert parse_article_citations("제53조제1항·제2항, 제53조의5") == {("53", 1), ("53", 2), ("53의5", None)}
    assert parse_article_citations("제13조제1항부터 제3항까지 및 제5항") == {("13", 1), ("13", 2), ("13", 3), ("13", 5)}
    assert parse_article_citations("제39조제1항 및 제4항부터 제6항까지") == {("39", 1), ("39", 4), ("39", 5), ("39", 6)}
    assert parse_article_citations("제27조제3항부터 제5항까지 및 같은 조제6항제1호ㆍ제2호") == {("27", 3), ("27", 4), ("27", 5), ("27", 6)}
    assert parse_article_citations("제37조제1항제1호ㆍ제3호 및 같은 조제2항") == {("37", 1), ("37", 2)}
    assert parse_article_citations("제21조제1항·제3항, 제60조제2항") == {("21", 1), ("21", 3), ("60", 2)}
    assert parse_article_citations("제43조") == {("43", None)}
    assert parse_article_citations("제15조의2제3항") == {("15의2", 3)}
