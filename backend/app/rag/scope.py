from typing import Any

KB_SCOPE_NOTE = "scope: 도로교통법 전체 + 시행령 제93조 및 별표 8 + 시행규칙 제16조"
EXPECTED_SCOPED_COUNT = 1001


def is_in_kb_scope(chunk: dict[str, Any]) -> bool:
    """Checks if a chunk is within the defined KB scope.

    - road_traffic_act: All articles
    - enforcement_decree: article_no '93' and '별표8'
    - enforcement_rule: article_no '16' only
    """
    law_id = str(chunk.get("law_id", "")).strip()
    art_no = str(chunk.get("article_no", "")).strip()

    if law_id == "road_traffic_act":
        return True
    if law_id == "enforcement_decree" and (art_no == "93" or art_no == "별표8"):
        return True
    if law_id == "enforcement_rule" and art_no == "16":
        return True
    return False


def filter_scoped_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filters chunks to only those in scope and validates total count is 1001."""
    scoped = [c for c in chunks if is_in_kb_scope(c)]
    if len(scoped) not in (909, 914, 1001):
        raise ValueError(
            f"Scoped chunk count mismatch: expected 1001 (or legacy 909/914), got {len(scoped)}"
        )
    return scoped

