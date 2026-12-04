import operator
from typing import Annotated, Any, Literal, Optional, TypedDict


from app.domain.violation_types import ViolationTypeCode


class Detection(TypedDict):
    violation_type: Literal["lane_change", "center_line", "none"]
    start_time: str                  # MM:SS.s
    end_time: str
    confidence: float                # 0.5 기준으로만 사용
    vehicle_box: list[int]           # [ymin, xmin, ymax, xmax] 0-1000 정규화
    lane_marking: Literal["white_solid", "yellow_center", "other", "unknown"]
    rationale: str


class EvidenceRef(TypedDict):
    file_name: str                   # 증거1.jpg ...
    time_sec: float
    source: Literal["ai", "user"]    # AI 추천 장면을 그대로 골랐는가
    path: Optional[str]              # 세션 임시 경로. finalize에서 삭제


class Intake(TypedDict):
    occurred_at: str                 # ISO, 한국 시간
    location: dict[str, Any]         # road_address, jibun_address, place_name, lat, lng
    plate_number: Optional[str]
    extra_note: Optional[str]
    description: Optional[str]       # T19-5: 복합 위반용 설명 (extra_note와 호환)


class AnalysisState(TypedDict):
    analysis_id: str
    user_id: str
    video_path: Optional[str]        # build_evidence 뒤 삭제하고 None
    video_meta: dict[str, Any]       # 길이, 해상도, fps, file_size_mb
    violation_type: ViolationTypeCode   # 문진 1번 (SPEC 14-6-1: 6개 유형)
    report_mode: Optional[Literal["single", "multi"]]   # T19-5: 단일(기본) | 복합 위반
    detections: list[Detection]
    ai_candidate: Optional[Detection]   # confidence 0.5 이상 중 최고. 없으면 None
    ai_status: Optional[str]            # running, ok, unavailable
    video_model_used: Optional[str]     # 판정한 모델(폴백 포함). 둘 다 실패하면 None
    candidate_frames: list[dict[str, Any]]        # {index, t_sec, path} 타임라인용
    recommended_times: list[float]      # AI 추천 장면 시각(ai_candidate 구간의 시작·중간·끝). 없으면 []
    intake: Optional[Intake]
    evidence_mode: Optional[Literal["photos4", "video_photos3"]]   # T19-4: photos4 또는 video_photos3
    evidence_video_path: Optional[str]                            # T19-4: 영상 모드 시 보관 경로
    evidence_expires_at: Optional[str]                            # T19-4: 확정 시각 + 30분
    evidence: list[EvidenceRef]         # 사용자가 고른 1~4장
    observation: Optional[dict[str, Any]]         # 9-1 규칙(고른 장면이 AI 구간 ±1초와 겹칠 때만)
    legal_bundle: Optional[dict[str, Any]]        # build_legal_context 결과
    kb_version: Optional[int]
    draft: Optional[dict[str, Any]]               # DraftReport 또는 검증 완료 draft
    interim_draft: Optional[dict[str, Any]]       # 검증 전 임시 draft
    generation_attempts: int            # 이번 초안의 시도 횟수(재생성 포함, 다시 추천받기마다 0으로)
    regenerate_count: int               # 다시 추천받기 사용 횟수(1회 무료, 14-6)
    review_action: Optional[Literal["approve", "edit", "regenerate", "abort"]]
    final_draft: Optional[dict[str, Any]]
    events: Annotated[list[dict[str, Any]], operator.add]   # SSE 진행 이벤트
    error: Optional[str]
    analysis_cache: Optional[str]       # 데모/테스트용 사전 분석 캐시 경로
    out_dir: Optional[str]              # 결과 리포트 저장 대상 디렉토리 (테스트/지정용)
