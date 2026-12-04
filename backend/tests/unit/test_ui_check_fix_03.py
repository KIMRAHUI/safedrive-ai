from app.services.draft import DraftInput, build_draft_title, replace_placeholders


def _make_draft_input(road_address: str) -> DraftInput:
    return DraftInput(
        violation_type="center_line",
        occurred_at="2026-12-01T08:30:00",
        location={"road_address": road_address},
        plate_number="99허9999",
        evidence=[{"file_name": "증거1.jpg", "time_sec": 0.0, "source": "ai"}],
    )


def test_location_suffix_title_and_body_cases():
    template = "2026년 12월 01일 08시 30분경 [장소] 부근에서 [차량번호] 차량의 위반이 있었습니다."

    # 1. "서울시청 인근" -> no "부근" duplication
    title_in = build_draft_title({"road_address": "서울시청 인근"}, "center_line")
    body_in = replace_placeholders(template, _make_draft_input("서울시청 인근"))
    assert title_in == "서울시청 인근 중앙선 침범 의심 신고"
    assert "인근 부근" not in title_in
    assert "서울시청 인근에서 99허9999" in body_in
    assert "인근 부근" not in body_in

    # 2. "서울시청 부근" -> single "부근"
    title_bu = build_draft_title({"road_address": "서울시청 부근"}, "center_line")
    body_bu = replace_placeholders(template, _make_draft_input("서울시청 부근"))
    assert title_bu == "서울시청 부근 중앙선 침범 의심 신고"
    assert "부근 부근" not in title_bu
    assert "서울시청 부근에서 99허9999" in body_bu
    assert "부근 부근" not in body_bu

    # 3. "서울시청" -> appends "부근"
    title_plain = build_draft_title({"road_address": "서울시청"}, "center_line")
    body_plain = replace_placeholders(template, _make_draft_input("서울시청"))
    assert title_plain == "서울시청 부근 중앙선 침범 의심 신고"
    assert "서울시청 부근에서 99허9999" in body_plain

    # 4. "중앙로 100 인근" -> no "부근" duplication
    title_road_in = build_draft_title({"road_address": "중앙로 100 인근"}, "center_line")
    body_road_in = replace_placeholders(template, _make_draft_input("중앙로 100 인근"))
    assert title_road_in == "중앙로 100 인근 중앙선 침범 의심 신고"
    assert "인근 부근" not in title_road_in
    assert "중앙로 100 인근에서 99허9999" in body_road_in
    assert "인근 부근" not in body_road_in

    # 5. "중앙로 100" -> road address preserves "부근"
    title_road = build_draft_title({"road_address": "중앙로 100"}, "center_line")
    body_road = replace_placeholders(template, _make_draft_input("중앙로 100"))
    assert title_road == "중앙로 100 부근 중앙선 침범 의심 신고"
    assert "중앙로 100 부근에서 99허9999" in body_road


def test_other_location_qualifiers_avoid_redundant_vicinity():
    for loc in ("광화문 사거리", "서울시청 앞", "강남역 근처"):
        title = build_draft_title({"road_address": loc}, "center_line")
        body = replace_placeholders("[장소] 부근에서 확인되었습니다.", _make_draft_input(loc))
        assert title == f"{loc} 중앙선 침범 의심 신고"
        assert f"{loc} 부근" not in title
        assert body == f"{loc}에서 확인되었습니다."
