import json
import re
from pathlib import Path

import pytest

from app.rag.chunker import clean_text, parse_paragraph_no


def test_clean_text_preserves_numbers():
    # Test Bug 1 fix: leading digits like 75 in "⑤ 75세 이상인 사람으로서 ..." are preserved
    raw = "⑤ 75세 이상인 사람으로서 교통안전교육을 받아야 하는 사람이 제73조제5항에 따라 ... <개정 2014.12.30>"
    text, note = clean_text(raw, "제73조(교통안전교육)", "⑤")
    assert text.startswith("75세 이상인 사람으로서")
    assert note == "<개정 2014.12.30>"


def test_chunk_sample_law(tmp_path):
    fixture_path = Path(__file__).resolve().parent.parent / "fixtures" / "law_sample.json"
    assert fixture_path.exists()

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    (raw_dir / "road_traffic_act.json").write_text(
        fixture_path.read_text(encoding="utf-8"), encoding="utf-8"
    )

    manifest = [
        {
            "law_id": "road_traffic_act",
            "law_name": "도로교통법 샘플",
            "mst": "999999",
            "effective_date": "20260101",
            "promulgation_date": "20251231",
            "fetched_at": "2026-10-08T00:00:00Z",
            "sha256": "dummy_sha256",
        }
    ]
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    out_file = tmp_path / "chunks.jsonl"

    from app.rag.chunker import chunk_laws
    stats = chunk_laws(raw_dir=raw_dir, out_file=out_file)

    chunks = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Uniqueness check
    chunk_ids = [c["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    # Skips check
    assert stats["skipped"]["jeonmun"] >= 1
    assert stats["skipped"]["deleted"] >= 1

    # Check branch article 5의2 chunk header formatting (제5조의2)
    branch_chunks = [c for c in chunks if c["article_no"] == "5의2"]
    assert len(branch_chunks) == 1
    assert branch_chunks[0]["chunk_id"] == "road_traffic_act:5의2:1:0"
    assert branch_chunks[0]["text"].startswith("[도로교통법 샘플 제5조의2(가지번호 조문) 제1항]")
    assert branch_chunks[0]["amend_note"] == "<신설 2022.1.11>"

    # Check article 2 (no paragraphs -> paragraph_no is None, header is [도로교통법 샘플 제2조(정의) 제1호])
    art2_chunks = [c for c in chunks if c["article_no"] == "2"]
    assert len(art2_chunks) == 6
    for c in art2_chunks:
        assert c["paragraph_no"] is None
        assert "제2조(정의)" in c["text"]
        assert "항" not in c["text"].split("]")[0]


def test_road_traffic_act_article_14_paragraph_5():
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    raw_path = repo_root / "data" / "law" / "raw" / "road_traffic_act.json"
    if not raw_path.exists():
        pytest.skip("data/law/raw/road_traffic_act.json does not exist")

    chunks_file = repo_root / "data" / "law" / "chunks" / "law_chunks.jsonl"
    if not chunks_file.exists():
        from app.rag.chunker import chunk_laws
        chunk_laws()

    chunks = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    target = [c for c in chunks if c["law_id"] == "road_traffic_act" and c["article_no"] == "14" and c["paragraph_no"] == 5]
    assert len(target) == 1

    expected_text = "[도로교통법 제14조(차로의 설치 등) 제5항] 차마의 운전자는 안전표지가 설치되어 특별히 진로 변경이 금지된 곳에서는 차마의 진로를 변경하여서는 아니 된다. 다만, 도로의 파손이나 도로공사 등으로 인하여 장애물이 있는 경우에는 그러하지 아니하다."
    assert target[0]["text"] == expected_text


def test_full_law_chunk_verification():
    """Exhaustive verification test across all 3 law files when data/law/raw exists."""
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    raw_dir = repo_root / "data" / "law" / "raw"
    if not (raw_dir / "road_traffic_act.json").exists():
        pytest.skip("data/law/raw files do not exist")

    chunks_file = repo_root / "data" / "law" / "chunks" / "law_chunks.jsonl"
    if not chunks_file.exists():
        from app.rag.chunker import chunk_laws
        chunk_laws()

    chunks = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunk_dict = {c["chunk_id"]: c for c in chunks}

    # Test b: No '[[' or "['" in any chunk text
    for c in chunks:
        assert "[[" not in c["text"]
        assert "['" not in c["text"]

    # Test c: No '제\d+의\d+조' in any chunk header tag
    for c in chunks:
        tag = c["text"].split("]")[0]
        assert not re.search(r"제\d+의\d+조", tag)

    # Test d: Null paragraph chunks have paragraph_no as None and no '항' in header tag
    for c in chunks:
        if c["paragraph_no"] is None:
            tag = c["text"].split("]")[0]
            assert not re.search(r"제\d+항", tag)

    # Test a: All raw paragraphs start correctly
    targets = [
        ("road_traffic_act", "road_traffic_act.json"),
        ("enforcement_decree", "enforcement_decree.json"),
        ("enforcement_rule", "enforcement_rule.json"),
    ]
    for law_id, fname in targets:
        law_data = json.loads((raw_dir / fname).read_text(encoding="utf-8"))
        unit_list = law_data.get("법령", {}).get("조문", {}).get("조문단위", [])
        for u in unit_list:
            if not isinstance(u, dict) or u.get("조문여부") != "조문":
                continue
            raw_art = str(u.get("조문번호", "")).strip()
            br = str(u.get("조문가지번호", "")).strip()
            art_no = f"{raw_art}의{br}" if br and br != "0" else raw_art
            title = str(u.get("조문제목", "")).strip()
            header = f"제{art_no}조({title})" if title else f"제{art_no}조"
            paras = u.get("항")
            if not paras:
                continue
            if isinstance(paras, dict):
                paras = [paras]
            if not isinstance(paras, list):
                continue
            valid_paras = [p for p in paras if isinstance(p, dict) and str(p.get("항번호", "")).strip()]
            for p_idx, p in enumerate(valid_paras, 1):
                p_num_str = str(p.get("항번호", "")).strip()
                raw_p_text = str(p.get("항내용", "")).strip()
                if not raw_p_text:
                    continue
                cleaned_p, _ = clean_text(raw_p_text, header, p_num_str)
                if cleaned_p in ("삭제", "삭제.") or cleaned_p.startswith("삭제 "):
                    continue

                p_no = parse_paragraph_no(p, p_idx)
                cid = f"{law_id}:{art_no}:{p_no}:0"
                chunk = chunk_dict.get(cid)
                if not chunk:
                    continue
                body = chunk["text"].split("]", 1)[1].strip()
                assert body.startswith(cleaned_p)

    # Test e: Specific required prefix matches
    def find_chunk(l_id, a_no, p_no, i_no):
        matches = [
            c for c in chunks
            if c["law_id"] == l_id and str(c["article_no"]) == str(a_no) and c["paragraph_no"] == p_no and (i_no is None or str(c["item_no"]) == str(i_no))
        ]
        return matches[0] if matches else None

    # e1: 도로교통법 제73조 제5항
    c1 = find_chunk("road_traffic_act", "73", 5, None)
    assert c1 is not None
    assert c1["text"].startswith("[도로교통법 제73조(교통안전교육) 제5항] 75세 이상인 사람으로서")
    assert "\n1. 노화와 안전운전에 관한 사항\n2. 약물과 운전에 관한 사항" in c1["text"]

    # e2: 시행규칙 제46조의3 제2항
    c2 = find_chunk("enforcement_rule", "46의3", 2, None)
    assert c2 is not None
    assert c2["text"].startswith("[도로교통법 시행규칙 제46조의3(75세 이상인 사람에 대한 교통안전교육) 제2항] 75세 이상인 사람에 대한 교통안전교육의")

    # e3: 도로교통법 제2조 제1호
    c3 = find_chunk("road_traffic_act", "2", None, "1")
    assert c3 is not None
    assert c3["text"].startswith('[도로교통법 제2조(정의) 제1호] 이 법에서 사용하는 용어의 뜻은 다음과 같다. "도로"란')

    # 3.a: 도로교통법 제5조의2 청크 text가 "[도로교통법 제5조의2(모범운전자연합회)] 모범운전자들의"로 시작한다.
    c_branch = find_chunk("road_traffic_act", "5의2", 0, 0) or find_chunk("road_traffic_act", "5의2", None, None)
    assert c_branch is not None
    assert c_branch["text"].startswith("[도로교통법 제5조의2(모범운전자연합회)] 모범운전자들의")

    # 3.b: 어떤 청크의 본문도 자기 조문의 머리(제N조 또는 제N조의M + 괄호 제목)로 시작하지 않는다.
    for c in chunks:
        body = c["text"].split("]", 1)[1].strip()
        assert not re.match(r"^제\d+조(의\d+)?\(", body), f"Header not stripped in chunk {c['chunk_id']}: {body[:40]}"
