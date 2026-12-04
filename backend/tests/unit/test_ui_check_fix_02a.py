from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.config import settings
from app.deps import get_current_user_id, get_repository
from app.main import app
from app.services.draft import to_evidence_refs


def test_to_evidence_refs_snapped_grid_and_boundaries() -> None:
    """0.5초 격자 스냅(최대 ±0.25초)은 ai로, 이웃 격자 및 비추천 시각은 user로 분류해야 한다."""
    # 추천 1.25 -> 격자 1.0 또는 1.5 (정확히 0.25 차이) -> 둘 다 ai
    refs_mid = to_evidence_refs([1.0, 1.5], recommended_times=[1.25])
    assert [r["source"] for r in refs_mid] == ["ai", "ai"]

    # 추천 1.7 -> 가장 가까운 격자 1.5 (0.2 차이) -> ai, 이웃 격자 2.0 (0.3 차이) -> user
    refs_17 = to_evidence_refs([1.5, 2.0], recommended_times=[1.7])
    assert [r["source"] for r in refs_17] == ["ai", "user"]

    # 비추천 프레임 및 경계값(0.25 vs 0.26)
    refs_boundary = to_evidence_refs([1.25, 1.26, 3.0], recommended_times=[1.0])
    assert [r["source"] for r in refs_boundary] == ["ai", "user", "user"]


def test_me_daily_remaining_calculation(monkeypatch) -> None:
    """GET /me가 DAILY_ANALYSIS_LIMIT - count_user_daily_analyses로 daily_remaining을 계산해야 한다."""
    monkeypatch.setattr(settings, "DAILY_ANALYSIS_LIMIT", 10)

    fake_repo = MagicMock()
    fake_repo.get_user_by_id.return_value = {
        "id": "u-test-1",
        "provider": "kakao",
        "nickname": "테스터",
    }

    app.dependency_overrides[get_current_user_id] = lambda: "u-test-1"
    app.dependency_overrides[get_repository] = lambda: fake_repo
    try:
        client = TestClient(app)

        fake_repo.count_user_daily_analyses.return_value = 0
        r0 = client.get("/me")
        assert r0.status_code == 200
        assert r0.json()["daily_remaining"] == 10

        fake_repo.count_user_daily_analyses.return_value = 1
        r1 = client.get("/me")
        assert r1.status_code == 200
        assert r1.json()["daily_remaining"] == 9

        fake_repo.count_user_daily_analyses.return_value = 12
        r2 = client.get("/me")
        assert r2.status_code == 200
        assert r2.json()["daily_remaining"] == 0
    finally:
        app.dependency_overrides.clear()
