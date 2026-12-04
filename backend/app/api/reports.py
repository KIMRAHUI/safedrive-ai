import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.db.repository import AnalysisRepository
from app.deps import get_current_user_id, get_repository

logger = logging.getLogger(__name__)

router = APIRouter()



def _format_report_item(row: dict[str, Any]) -> dict[str, Any]:
    """DB 행에서 final(없으면 draft)의 title, body, legal_basis, checklist를 최상위로 올리고 draft, final 제거."""
    item = dict(row)
    final_data = item.pop("final", None)
    draft_data = item.pop("draft", None)

    source = {}
    if isinstance(final_data, dict) and (final_data.get("title") or final_data.get("body")):
        source = final_data
    elif isinstance(draft_data, dict):
        source = draft_data
    elif isinstance(final_data, dict):
        source = final_data

    item["title"] = source.get("title", "")
    item["body"] = source.get("body", "")
    item["legal_basis"] = source.get("legal_basis", [])
    item["checklist"] = source.get("checklist", [])

    occ = item.get("occurred_at")
    if hasattr(occ, "isoformat"):
        item["occurred_at"] = occ.isoformat()

    return item


@router.get("")
async def get_reports(
    page: int = Query(1, ge=1, description="페이지 번호"),
    limit: int = Query(10, ge=1, le=100, description="페이지당 개수"),
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """내 신고 이력 목록 조회 (SPEC 13)."""
    offset = (page - 1) * limit
    items, total = repo.list_reports(user_id=user_id, limit=limit, offset=offset)

    return {
        "items": [_format_report_item(r) for r in items],
        "total": total,
        "page": page,
        "limit": limit,
    }


@router.get("/{report_id}")
async def get_report_detail(
    report_id: str,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """신고 이력 상세 조회."""
    report = repo.get_report(report_id) or repo.get_report_by_analysis(report_id)
    if not report or report.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "REPORT_NOT_FOUND", "message": "신고 이력을 찾을 수 없습니다."},
        )

    return _format_report_item(report)


@router.delete("/{report_id}")
async def delete_report(
    report_id: str,
    user_id: str = Depends(get_current_user_id),
    repo: AnalysisRepository = Depends(get_repository),
) -> dict[str, Any]:
    """내 신고 이력 삭제: analyses 행 삭제로 reports 연쇄 삭제 (SPEC 13)."""
    deleted = repo.delete_report_or_analysis(report_id, user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "REPORT_NOT_FOUND", "message": "신고 이력을 찾을 수 없습니다."},
        )

    return {"status": "deleted"}

