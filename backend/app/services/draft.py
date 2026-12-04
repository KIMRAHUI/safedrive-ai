import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import settings
from app.domain.terms import (
    FORBIDDEN_DISPOSITION_TERMS,
    PHONE_REGEX,
    RRN_REGEX,
    check_extra_note_issues,
)
from app.domain.violation_types import (
    VIOLATION_BASIS_MAP,
    VIOLATION_TYPES,
    ViolationTypeCode,
    get_basis_chunk_ids,
    get_violation_type,
    is_ai_supported,
    is_valid_violation_type,
)
from app.observability import extract_genai_usage, trace_generation
from app.rag.retrieve import build_legal_context, get_chunk_by_id

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Pydantic Data Models (SPEC 9-1 & 14-6)
# ---------------------------------------------------------

class LocationInfo(BaseModel):
    road_address: str | None = None
    jibun_address: str | None = None
    place_name: str | None = None


class IntakeInfo(BaseModel):
    violation_type: ViolationTypeCode
    occurred_at: str
    location: LocationInfo | dict[str, Any]
    plate_number: str | None = None
    extra_note: str | None = None


class EvidenceScene(BaseModel):
    file_name: str
    time_sec: float
    source: Literal["ai", "user"] = "ai"


class ObservationInfo(BaseModel):
    start_time: str
    end_time: str
    lane_marking: str
    rationale: str


class DraftInput(BaseModel):
    intake: IntakeInfo | dict[str, Any] | None = None
    violation_type: str | None = None
    occurred_at: str | None = None
    location: LocationInfo | dict[str, Any] | None = None
    plate_number: str | None = None
    extra_note: str | None = None
    description: str | None = None
    report_mode: str = "single"

    evidence: list[EvidenceScene | dict[str, Any]] = Field(default_factory=list)
    observation: ObservationInfo | dict[str, Any] | None = None
    evidence_mode: str = "photos4"

    @model_validator(mode="after")
    def validate_has_violation_type(self) -> "DraftInput":
        vt = None
        if self.intake:
            if isinstance(self.intake, dict):
                vt = self.intake.get("violation_type")
            elif hasattr(self.intake, "violation_type"):
                vt = self.intake.violation_type
        if not vt:
            vt = self.violation_type
        if not vt:
            raise ValueError("violation_type이 지정되지 않았습니다.")
        return self

    def get_report_mode(self) -> str:
        if self.report_mode:
            return self.report_mode
        if self.intake:
            if isinstance(self.intake, dict):
                rm = self.intake.get("report_mode")
                if rm:
                    return rm
            elif hasattr(self.intake, "report_mode"):
                rm = getattr(self.intake, "report_mode")
                if rm:
                    return rm
        return "single"

    def get_violation_type(self) -> str:
        vt = None
        if self.intake:
            if isinstance(self.intake, dict):
                vt = self.intake.get("violation_type")
            elif hasattr(self.intake, "violation_type"):
                vt = self.intake.violation_type
        if not vt:
            vt = self.violation_type
        if not vt:
            raise ValueError("violation_type이 지정되지 않았습니다.")
        return vt

    def get_occurred_at(self) -> str:
        if self.intake:
            if isinstance(self.intake, dict):
                return self.intake.get("occurred_at", "")
            return self.intake.occurred_at
        return self.occurred_at or ""

    def get_location(self) -> dict[str, Any]:
        loc = None
        if self.intake:
            if isinstance(self.intake, dict):
                loc = self.intake.get("location")
            else:
                loc = self.intake.location
        elif self.location:
            loc = self.location

        if loc is None:
            return {}
        if hasattr(loc, "model_dump"):
            return loc.model_dump()
        if isinstance(loc, dict):
            return loc
        return {}

    def get_plate_number(self) -> str | None:
        if self.intake:
            if isinstance(self.intake, dict):
                return self.intake.get("plate_number")
            return self.intake.plate_number
        return self.plate_number

    def get_extra_note(self) -> str | None:
        if self.intake:
            if isinstance(self.intake, dict):
                return self.intake.get("extra_note") or self.intake.get("description")
            return getattr(self.intake, "extra_note", None) or getattr(self.intake, "description", None)
        return self.extra_note or self.description

    def get_evidence(self) -> list[EvidenceScene]:
        res = []
        for ev in self.evidence:
            if isinstance(ev, EvidenceScene):
                res.append(ev)
            elif isinstance(ev, dict):
                res.append(EvidenceScene(**ev))
        return res


class BasisReasonItem(BaseModel):
    chunk_id: str = Field(description="관련 조항 chunk_id")
    reason: str = Field(description="이 사안과 관련된 이유 한 문장")


class GeminiDraftSchema(BaseModel):
    title: str = Field(default="", description="초안 제목")
    body: str = Field(description="초안 본문 (4문단, 200~900자)")
    basis_chunk_ids: list[str] = Field(description="선택된 근거 chunk_id 목록")
    basis_reasons: list[BasisReasonItem] = Field(description="chunk_id별 관련 이유 한 문장 목록")


class DraftLLMOutput(BaseModel):
    title: str = Field(default="", description="초안 제목 (코드가 덮어씀)")
    body: str = Field(description="초안 본문 (4문단, 200~900자)")
    basis_chunk_ids: list[str] = Field(description="선택된 근거 chunk_id 목록 (관련 조항 후보 중에서만 선택)")
    basis_reasons: dict[str, str] = Field(default_factory=dict, description="chunk_id별 관련 이유 한 문장 매핑")
    checklist: list[str] = Field(default_factory=list, description="점검 항목 추가 안내")

    @field_validator("basis_reasons", mode="before")
    @classmethod
    def convert_reasons_to_dict(cls, v: Any) -> Any:
        if isinstance(v, list):
            res = {}
            for item in v:
                if isinstance(item, dict):
                    res[item.get("chunk_id", "")] = item.get("reason", "")
                elif hasattr(item, "chunk_id"):
                    res[item.chunk_id] = getattr(item, "reason", "")
            return res
        return v


class LegalBasis(BaseModel):
    chunk_id: str
    citation: str
    summary: str


class CitationCheck(BaseModel):
    passed: bool
    attempts: int
    issues: list[str]
    fallback_used: bool
    first_attempt_issues: list[str] = Field(default_factory=list)


class DraftReport(BaseModel):
    title: str
    body: str
    legal_basis: list[LegalBasis]
    evidence_refs: list[str]
    checklist: list[str]
    model: str
    prompt_version: str
    kb_version: int
    citation_check: CitationCheck
    report_mode: str = "single"


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------

def parse_time_to_seconds(val: str | float | int) -> float:
    """Converts MM:SS.s or SS.s string/number to seconds."""
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    parts = s.split(":")
    if len(parts) == 2:
        return float(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    return float(s)


def format_time_sec(sec: float) -> str:
    """Formats seconds into MM:SS.s format."""
    total_seconds = max(0.0, float(sec))
    mins = int(total_seconds // 60)
    secs = total_seconds % 60
    return f"{mins:02d}:{secs:04.1f}"


KST = ZoneInfo("Asia/Seoul")


def format_occurred_at_str(val: str) -> str:
    """Formats ISO datetime string to Korean date/time string in Asia/Seoul."""
    try:
        dt = datetime.fromisoformat(str(val).strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=KST)
        else:
            dt = dt.astimezone(KST)
        return dt.strftime("%Y년 %m월 %d일 %H시 %M분")
    except Exception:
        return str(val)


LOCATION_QUALIFIED_SUFFIXES = (
    "인근",
    "부근",
    "근처",
    "앞",
    "주변",
    "일대",
    "사거리",
    "교차로",
    "삼거리",
    "오거리",
    "네거리",
)


def _with_vicinity(addr: str) -> str:
    """Appends ' 부근' unless the address already ends with a location qualifier."""
    cleaned = addr.strip()
    if not cleaned:
        return ""
    if cleaned.endswith(LOCATION_QUALIFIED_SUFFIXES):
        return cleaned
    return f"{cleaned} 부근"


def _format_title_with_location(clean_road: str, tail: str) -> str:
    """Formats '{road} [부근] {tail}' within 60 chars without duplicating location suffixes."""
    connector = " " if clean_road.endswith(LOCATION_QUALIFIED_SUFFIXES) else " 부근 "
    suffix = f"{connector}{tail}"
    max_road_len = 60 - len(suffix)
    if len(clean_road) > max_road_len:
        clean_road = clean_road[:max_road_len]
    return f"{clean_road}{suffix}"


def format_location_str(loc: dict[str, Any]) -> str:
    """Formats location into '도로명 부근 (장소명)' without duplicating location qualifiers."""
    road = loc.get("road_address")
    jibun = loc.get("jibun_address")
    place = loc.get("place_name")

    addr = _with_vicinity(str(road or jibun or ""))
    if place:
        place_str = str(place).strip()
        addr = f"{addr} ({place_str})" if addr else _with_vicinity(place_str)
    return addr or "확인 필요"


def clean_chunk_id(cid: str) -> str:
    """행 id 접미사 (':v1', ':v2' 등)를 제거하여 순수 chunk_id를 반환합니다."""
    return re.sub(r":v\d+$", "", cid.strip())


def is_same_chunk_id(cid1: str, cid2: str) -> bool:
    """chunk_id 동일성 비교 (버전 접미사 및 항 단위 :0 일치 허용)."""
    c1 = clean_chunk_id(cid1)
    c2 = clean_chunk_id(cid2)
    if c1 == c2:
        return True
    if c1.endswith(":0") and c1[:-2] == c2:
        return True
    if c2.endswith(":0") and c2[:-2] == c1:
        return True
    return False


def build_draft_title(
    location: dict[str, Any] | LocationInfo | None,
    violation_type: str,
    report_mode: str = "single",
) -> str:
    """SPEC 9-1, 14-6-1, T19-5: 제목은 코드가 만든다: '{장소 문구} 부근 {유형명} 의심 신고' (최대 60자).

    - multi: road가 있으면 '{clean_road} 부근 교통법규 위반 의심 차량 신고', 없으면 '교통법규 위반 의심 차량 신고'
    - other: road가 있으면 '{clean_road} 부근 교통법규 위반 차량 신고', 없으면 '교통법규 위반 차량 신고'
    - 그 외 5종: '{clean_road} 부근 {draft_title_name} 의심 신고' (최대 60자 이내)
    """
    if location is None:
        loc_dict = {}
    elif hasattr(location, "model_dump"):
        loc_dict = location.model_dump()
    elif isinstance(location, dict):
        loc_dict = location
    else:
        loc_dict = {}

    road = loc_dict.get("road_address") or loc_dict.get("jibun_address") or loc_dict.get("place_name")

    if report_mode == "multi":
        if road:
            clean_road = str(road).strip()
            return _format_title_with_location(clean_road, "교통법규 위반 의심 차량 신고")
        return "교통법규 위반 의심 차량 신고"

    if violation_type == "other":
        if road:
            clean_road = str(road).strip()
            return _format_title_with_location(clean_road, "교통법규 위반 차량 신고")
        return "교통법규 위반 차량 신고"

    clean_road = str(road or "현장 도로").strip()
    info = VIOLATION_TYPES.get(violation_type)
    type_name = info.draft_title_name if info else violation_type
    return _format_title_with_location(clean_road, f"{type_name} 의심 신고")


def get_max_kb_version(db_url: str | None = None) -> int:
    """Queries max version from safedrive.kb_versions for reporting purposes."""
    import psycopg
    target_db_url = db_url if db_url is not None else settings.DATABASE_URL
    try:
        conn = psycopg.connect(target_db_url, connect_timeout=10, gssencmode="disable")
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(MAX(version), 1) FROM safedrive.kb_versions;")
                row = cur.fetchone()
                val = row[0] if row else 1
        conn.close()
        return val
    except Exception:
        return 2


# ---------------------------------------------------------
# Core Draft Services
# ---------------------------------------------------------

def select_observation(
    analysis: Any,
    evidence: list[EvidenceScene | dict[str, Any]],
) -> dict[str, Any] | None:
    """Selects observation if best detection (confidence >= 0.5) is within ±1s of any evidence time."""
    if not analysis:
        return None

    if isinstance(analysis, dict):
        detections = analysis.get("detections")
        if detections is None and "analysis" in analysis:
            detections = analysis["analysis"].get("detections", [])
        if detections is None and "start_time" in analysis:
            detections = [analysis]
    elif hasattr(analysis, "detections"):
        detections = analysis.detections
    elif hasattr(analysis, "start_time"):
        detections = [analysis]
    else:
        return None

    if not detections:
        return None

    valid_dets = []
    for d in detections:
        conf = d.get("confidence", 0.0) if isinstance(d, dict) else getattr(d, "confidence", 0.0)
        v_type = d.get("violation_type", "") if isinstance(d, dict) else getattr(d, "violation_type", "")
        if conf >= 0.5 and v_type != "none":
            valid_dets.append((conf, d))

    if not valid_dets:
        return None

    _, best_det = max(valid_dets, key=lambda item: item[0])

    if isinstance(best_det, dict):
        s_time_val = best_det.get("start_time")
        e_time_val = best_det.get("end_time")
        lane_marking = best_det.get("lane_marking", "")
        rationale = best_det.get("rationale", "")
    else:
        s_time_val = getattr(best_det, "start_time", "")
        e_time_val = getattr(best_det, "end_time", "")
        lane_marking = getattr(best_det, "lane_marking", "")
        rationale = getattr(best_det, "rationale", "")

    s_sec = parse_time_to_seconds(s_time_val)
    e_sec = parse_time_to_seconds(e_time_val)

    range_start = s_sec - 1.0
    range_end = e_sec + 1.0

    ev_times = []
    for ev in evidence:
        if isinstance(ev, EvidenceScene):
            ev_times.append(ev.time_sec)
        elif isinstance(ev, dict) and "time_sec" in ev:
            ev_times.append(float(ev["time_sec"]))

    if any(range_start <= t <= range_end for t in ev_times):
        return {
            "start_time": s_time_val,
            "end_time": e_time_val,
            "lane_marking": lane_marking,
            "rationale": rationale,
        }

    return None


def format_citation(chunk: dict[str, Any] | str) -> str:
    """Formats legal citation string using chunk metadata (e.g. '도로교통법 제14조 제5항')."""
    if isinstance(chunk, str):
        cid = chunk
        meta: dict[str, Any] = {"chunk_id": cid}
    else:
        meta = chunk
        cid = meta.get("chunk_id", "")

    parts = cid.split(":") if cid else []

    law_name = meta.get("law_name")
    if not law_name and parts:
        law_id = parts[0]
        law_map = {
            "road_traffic_act": "도로교통법",
            "enforcement_decree": "도로교통법 시행령",
            "enforcement_rule": "도로교통법 시행규칙",
        }
        law_name = law_map.get(law_id, law_id)
    if not law_name:
        law_name = "도로교통법"

    article_no = meta.get("article_no") or (parts[1] if len(parts) > 1 else "")
    paragraph_no = meta.get("paragraph_no")
    if paragraph_no is None and len(parts) > 2 and parts[2].isdigit() and int(parts[2]) > 0:
        paragraph_no = int(parts[2])

    item_no = meta.get("item_no")
    if not item_no and len(parts) > 3 and parts[3] not in ("0", ""):
        item_no = parts[3]

    if article_no == "별표8":
        return f"{law_name} 별표 8"

    if "의" in str(article_no):
        main_art, sub_art = str(article_no).split("의", 1)
        art_str = f"제{main_art}조의{sub_art}"
    else:
        art_str = f"제{article_no}조" if article_no else ""

    para_str = f" 제{paragraph_no}항" if paragraph_no and int(paragraph_no) > 0 else ""
    item_str = f" 제{item_no}호" if item_no and str(item_no) not in ("0", "None", "") else ""

    return f"{law_name} {art_str}{para_str}{item_str}".strip()


def build_candidates(bundle: dict[str, Any], violation_type: str) -> list[dict[str, Any]]:
    """Builds filtered statutory candidates excluding penalties and annex 8, marking statutory basis as required."""
    basis_chunks = bundle.get("basis", [])
    related_chunks = bundle.get("related", [])
    penalties_chunks = bundle.get("penalties", [])

    penalty_ids = {clean_chunk_id(c["chunk_id"]) for c in penalties_chunks}
    penalty_keywords = ["벌칙", "과태료", "범칙"]

    required_cid = VIOLATION_BASIS_MAP.get(violation_type)

    raw_candidates = basis_chunks + related_chunks
    if not raw_candidates and "chunks" in bundle:
        raw_candidates = bundle.get("chunks", [])
    candidates: list[dict[str, Any]] = []
    seen_cids = set()

    for c in raw_candidates:
        cid = clean_chunk_id(c["chunk_id"])
        if cid in seen_cids:
            continue
        seen_cids.add(cid)

        if cid in penalty_ids:
            continue
        if cid.startswith("enforcement_decree:annex8:") or c.get("article_no") == "별표8":
            continue

        title = c.get("title", "")
        if any(kw in title for kw in penalty_keywords):
            continue

        art_no = c.get("article_no") or (cid.split(":")[1] if len(cid.split(":")) > 1 else "")
        if art_no in ("153", "154", "155", "156", "157", "158", "159", "160", "161", "별표8"):
            continue

        is_req = is_same_chunk_id(cid, required_cid) if required_cid else False
        citation = format_citation(c)

        candidates.append({
            "chunk_id": cid,
            "citation": citation,
            "content": c.get("content", ""),
            "title": title,
            "article_no": art_no,
            "paragraph_no": c.get("paragraph_no"),
            "item_no": c.get("item_no"),
            "is_required": is_req,
        })

    candidates.sort(key=lambda item: 0 if item["is_required"] else 1)
    return candidates


def validate_draft(
    llm_output: DraftLLMOutput,
    draft_input: DraftInput,
    candidates: list[dict[str, Any]],
) -> list[str]:
    """Validates draft against SPEC 9-3 rules (1 to 5). Returns list of failure issues."""
    issues: list[str] = []
    v_type = draft_input.get_violation_type()
    rep_mode = draft_input.get_report_mode()

    # SPEC 9-1: 제목은 코드가 만든다. 모델 제목은 무시하고 항상 코드가 생성한 제목 사용.
    orig_title = llm_output.title or ""
    code_title = build_draft_title(draft_input.get_location(), v_type, report_mode=rep_mode)
    llm_output.title = code_title

    # -----------------------------------------------------
    # Rule 1 & Rule 2: basis_chunk_ids and citation validation
    # -----------------------------------------------------
    candidate_map = {clean_chunk_id(c["chunk_id"]): c for c in candidates}
    body = llm_output.body
    citation_pattern = re.compile(r"제\s*(\d+)조(?:의(\d+))?(?:\s*제\s*(\d+)\s*항)?")

    if v_type == "other":
        if rep_mode == "multi":
            # T19-5: multi 모드:
            # 1. "법령 근거 불가" 두 검사를 건너뜀
            # 2. 인용이 0건이어도 오류로 보지 않음 (검색 결과 빈약 대비)
            # 3. 후보 밖 인용 거부만 적용 (Rule 2)
            cleaned_basis_ids = []
            for raw_cid in (llm_output.basis_chunk_ids or []):
                cid = clean_chunk_id(raw_cid)
                matched_cand = next(
                    (cand_cid for cand_cid in candidate_map if is_same_chunk_id(cand_cid, cid)),
                    None,
                )
                if not matched_cand:
                    issues.append(f"후보 밖 근거 조항({raw_cid})은 허용되지 않습니다.")
                else:
                    cleaned_basis_ids.append(matched_cand)
            llm_output.basis_chunk_ids = cleaned_basis_ids

            # 본문 조항 인용이 있을 경우 후보 밖 인용인지 검사
            for m in citation_pattern.finditer(body):
                matched_text = m.group(0)
                main_a = m.group(1)
                sub_a = m.group(2)
                art = f"{main_a}의{sub_a}" if sub_a else main_a

                is_in_cand = False
                for cid_key, c_val in candidate_map.items():
                    c_art = str(c_val.get("article_no", ""))
                    if c_art == art or f":{art}:" in cid_key:
                        is_in_cand = True
                        break
                if not is_in_cand:
                    issues.append(f"후보 밖 조문({matched_text})이 본문에 인용되었습니다.")
        else:
            if llm_output.basis_chunk_ids:
                issues.append("그 밖의 위반(other) 유형은 법령 근거를 가질 수 없습니다.")
            llm_output.basis_chunk_ids = []

            if citation_pattern.search(body):
                issues.append("그 밖의 위반(other) 유형 본문에는 법령 조항을 인용할 수 없습니다.")
    elif not is_ai_supported(v_type):
        expected_cids = get_basis_chunk_ids(v_type)
        if not llm_output.basis_chunk_ids:
            issues.append("근거 조항(basis_chunk_ids)이 비어 있습니다.")

        cleaned_basis_ids = []
        for raw_cid in llm_output.basis_chunk_ids:
            cid = clean_chunk_id(raw_cid)
            matched_exp = next((exp for exp in expected_cids if is_same_chunk_id(exp, cid)), None)
            if not matched_exp:
                issues.append(f"허용되지 않은 근거 조항({raw_cid})이 포함되었습니다.")
            else:
                cid = clean_chunk_id(matched_exp)
            cleaned_basis_ids.append(cid)
        llm_output.basis_chunk_ids = cleaned_basis_ids

        for exp_cid in expected_cids:
            if not any(is_same_chunk_id(cid, exp_cid) for cid in cleaned_basis_ids):
                issues.append(f"필수 근거 조문({exp_cid})이 누락되었습니다.")

        # Citation matching in body
        body_citations = []
        for m in citation_pattern.finditer(body):
            main_a = m.group(1)
            sub_a = m.group(2)
            para_a = m.group(3)
            art = f"{main_a}의{sub_a}" if sub_a else main_a
            body_citations.append((art, para_a))

        valid_articles = set()
        valid_art_para = set()
        for exp_cid in expected_cids:
            parts = exp_cid.split(":")
            if len(parts) >= 2:
                art = parts[1]
                p_str = parts[2] if len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) > 0 else None
                valid_articles.add(art)
                valid_art_para.add((art, p_str))

        for body_art, body_para in body_citations:
            art_display = f"제{body_art.split('의')[0]}조의{body_art.split('의')[1]}" if "의" in body_art else f"제{body_art}조"
            if body_art not in valid_articles:
                issues.append(f"본문에 선택되지 않은 조항({art_display})이 언급되었습니다.")
            elif body_para:
                matched_paras = [p for a, p in valid_art_para if a == body_art]
                if body_para not in matched_paras and None not in matched_paras:
                    issues.append(f"본문의 조항 표기({art_display} 제{body_para}항)가 선택된 근거 조항과 일치하지 않습니다.")
    else:
        # AI 지원 유형 (lane_change, center_line)
        if not llm_output.basis_chunk_ids:
            issues.append("근거 조항(basis_chunk_ids)이 비어 있습니다.")

        cleaned_basis_ids = []
        for raw_cid in llm_output.basis_chunk_ids:
            cid = clean_chunk_id(raw_cid)
            matched_cand = candidate_map.get(cid)
            if not matched_cand:
                for k, c in candidate_map.items():
                    if is_same_chunk_id(k, cid):
                        matched_cand = c
                        cid = k
                        break
            if not matched_cand:
                issues.append(f"허용되지 않은 근거 조항({raw_cid})이 포함되었습니다.")
            else:
                if (
                    matched_cand["chunk_id"].startswith("enforcement_decree:annex8:")
                    or matched_cand.get("article_no") == "별표8"
                    or any(kw in matched_cand.get("title", "") for kw in ["벌칙", "과태료", "범칙"])
                ):
                    issues.append(f"벌칙 또는 별표 8 조항({matched_cand['chunk_id']})이 근거로 포함되었습니다.")
            cleaned_basis_ids.append(cid)

        llm_output.basis_chunk_ids = cleaned_basis_ids

        required_cid = VIOLATION_BASIS_MAP.get(v_type)
        if required_cid and not any(is_same_chunk_id(cid, required_cid) for cid in cleaned_basis_ids):
            issues.append(f"필수 근거 조문({required_cid})이 누락되었습니다.")

        # Citation matching in body
        body_citations = []
        for m in citation_pattern.finditer(body):
            main_a = m.group(1)
            sub_a = m.group(2)
            para_a = m.group(3)
            art = f"{main_a}의{sub_a}" if sub_a else main_a
            body_citations.append((art, para_a))

        valid_articles = set()
        valid_art_para = set()
        for cid in llm_output.basis_chunk_ids:
            cand = candidate_map.get(cid)
            if not cand:
                for k, c in candidate_map.items():
                    if is_same_chunk_id(k, cid):
                        cand = c
                        break
            if cand:
                art = str(cand.get("article_no") or cid.split(":")[1])
                p_val = cand.get("paragraph_no")
                if p_val is None and len(cid.split(":")) >= 3 and cid.split(":")[2].isdigit() and int(cid.split(":")[2]) > 0:
                    p_val = int(cid.split(":")[2])
                p_str = str(p_val) if p_val is not None else None
                valid_articles.add(art)
                valid_art_para.add((art, p_str))

        for body_art, body_para in body_citations:
            art_display = f"제{body_art.split('의')[0]}조의{body_art.split('의')[1]}" if "의" in body_art else f"제{body_art}조"
            if body_art not in valid_articles:
                issues.append(f"본문에 선택되지 않은 조항({art_display})이 언급되었습니다.")
            elif body_para:
                matched_paras = [p for a, p in valid_art_para if a == body_art]
                if body_para not in matched_paras and None not in matched_paras:
                    issues.append(f"본문의 조항 표기({art_display} 제{body_para}항)가 선택된 근거 조항과 일치하지 않습니다.")

    # -----------------------------------------------------
    # Rule 3: Date, location, and plate number
    # -----------------------------------------------------
    # Date check
    occ_str = draft_input.get_occurred_at()
    if occ_str:
        # Check basic date presence (e.g. year/month/time)
        try:
            dt = datetime.fromisoformat(occ_str)
            dt_parts = [str(dt.year), f"{dt.month}월", f"{dt.day}일"]
            has_date = (
                all(p in body for p in dt_parts)
                or dt.strftime("%Y-%m-%d") in body
                or dt.strftime("%m월 %d일") in body
                or dt.strftime("%H:%M") in body
                or f"{dt.hour}시" in body
            )
        except Exception:
            has_date = (occ_str[:10] in body) or (occ_str in body)

        if not has_date:
            issues.append("발생 일시 정보가 본문에 명시되지 않았습니다.")

    # Location check
    loc = draft_input.get_location()
    road = loc.get("road_address")
    jibun = loc.get("jibun_address")
    place = loc.get("place_name")

    has_loc = False
    if "[장소]" in body:
        has_loc = True
    elif road and any(part in body for part in road.split()[-2:]):
        has_loc = True
    elif jibun and any(part in body for part in jibun.split()[-2:]):
        has_loc = True
    elif place and place in body:
        has_loc = True

    if not has_loc and (road or jibun or place):
        issues.append("발생 장소 정보가 본문에 명시되지 않았습니다.")

    # Plate number check
    plate = draft_input.get_plate_number()
    clean_expected = plate.replace(" ", "") if plate else ""

    if plate and plate.strip():
        if "[차량번호]" not in body and plate.strip() not in body:
            issues.append(f"입력된 차량번호({plate.strip()})가 본문에 없습니다.")
    else:
        if "[차량번호 입력]" not in body:
            issues.append("차량번호가 없을 때 필요한 '[차량번호 입력]' 문구가 본문에 없습니다.")

    # License plate regex to detect unmasked / hallucinated vehicle plates
    # 새 규칙: 본문에 자리표시가 아닌 차량번호 형식(\d{2,3}[가-힣]\s*\d{4})이 나오면 실패.
    korean_plate_pattern = re.compile(r"(?<!\d)\d{2,3}[가-힣]\s*\d{4}(?!\d)")
    found_plates = korean_plate_pattern.findall(body)
    if "[장소]" in body or "[차량번호]" in body or not plate:
        if found_plates:
            issues.append(f"본문에 마스킹되지 않은 임의의 차량번호 형식('{found_plates[0]}')이 포함되어 있습니다.")
    else:
        for fp in found_plates:
            clean_fp = fp.replace(" ", "")
            if clean_fp != clean_expected:
                issues.append(f"입력되지 않은 임의의 차량번호({fp})가 본문에 포함되었습니다.")

    # -----------------------------------------------------
    # Rule 4: Forbidden words, judgments, and colloquial endings
    # -----------------------------------------------------
    full_text = f"{llm_output.title} {body}"
    pii_check_text = f"{orig_title} {full_text}"
    # 구어 검사와 판단 표현 검사는 큰따옴표("…" 또는 “…”) 안의 텍스트를 뺀 뒤에 수행 (SPEC 9-3 8번)
    text_without_quotes = re.sub(r'["“][^"”]*["”]', "", full_text)

    # 개인정보(휴대폰·전화번호, 주민등록번호) 패턴 검사 (SPEC 8-4, 따옴표 인용 포함, 번호 원문 미노출)
    if PHONE_REGEX.search(pii_check_text):
        issues.append("본문에 전화번호 형식의 개인정보가 포함되어 있습니다.")
    if RRN_REGEX.search(pii_check_text):
        issues.append("본문에 주민등록번호 형식의 개인정보가 포함되어 있습니다.")

    # 처분·금액 표현과 차량번호 검사는 큰따옴표 인용 안에도 적용 (full_text 대상)
    for term in FORBIDDEN_DISPOSITION_TERMS:
        if term in full_text:
            issues.append(f"금지된 단정·처분 표현('{term}')이 포함되어 있습니다.")

    amount_match = re.search(r"\d+[\d,]*\s*(?:만\s*)?원", full_text)
    if amount_match:
        issues.append(f"금지된 금액 표현('{amount_match.group(0)}')이 포함되어 있습니다.")

    # 구어 검사와 판단 표현 검사만 인용을 제외하고 검사 (text_without_quotes 대상)
    judgment_terms = [
        "판단되",
        "확인되었습니다",
        "저해",
        "유발할",
        "위험한 주행",
    ]
    for term in judgment_terms:
        if term in text_without_quotes:
            issues.append(f"금지된 판단·평가 표현('{term}')이 포함되어 있습니다.")

    colloquial_endings = ["했어요", "이었어요", "였어요"]
    for ending in colloquial_endings:
        if ending in text_without_quotes:
            issues.append(f"금지된 구어 어미('{ending}')가 포함되어 있습니다.")

    # -----------------------------------------------------
    # Rule 5: Length and Paragraph requirements
    # -----------------------------------------------------
    if not llm_output.title or len(llm_output.title) > 60:
        issues.append(f"제목 길이가 60자를 초과했습니다({len(llm_output.title) if llm_output.title else 0}자).")

    body_len = len(body)
    if body_len < 200:
        issues.append(f"본문 길이가 너무 짧습니다({body_len}자 < 200자).")
    elif body_len > 900:
        issues.append(f"본문 길이가 너무 깁니다({body_len}자 > 900자).")

    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", body.strip()) if p.strip()]
    if len(paragraphs) != 4:
        issues.append(f"본문의 문단 수가 4개가 아닙니다({len(paragraphs)}개). 빈 줄로 구분된 정확히 4개의 문단이어야 합니다.")

    # -----------------------------------------------------
    # Rule 6: Verbatim chunk copy check (50+ characters)
    # -----------------------------------------------------
    norm_body = re.sub(r"\s+", " ", body).strip()
    for c in candidates:
        cand_content = c.get("content") or c.get("text") or ""
        norm_cand = re.sub(r"\s+", " ", cand_content).strip()
        if len(norm_cand) < 50:
            continue

        copied_snippet = None
        for i in range(len(norm_cand) - 50 + 1):
            window = norm_cand[i : i + 50]
            if window in norm_body:
                copied_snippet = window
                break

        if copied_snippet:
            cid = c.get("chunk_id", "알 수 없음")
            issues.append(
                f"후보 조항({cid})의 원문이 50자 이상 본문에 그대로 복사되었습니다('{copied_snippet}')."
            )

    # -----------------------------------------------------
    # Rule 7: Video time check (본문에 영상 시각 금지)
    # -----------------------------------------------------
    time_match = re.search(r"\d{1,2}:\d{2}(?:\.\d+)?", body)
    if time_match:
        issues.append(
            f"본문에 영상 시각('{time_match.group(0)}')이 포함되어 있습니다. 본문에는 영상 시각을 쓸 수 없습니다."
        )

    # -----------------------------------------------------
    # Rule 8: Evidence citations and evidence_mode check (v7)
    # -----------------------------------------------------
    ev_list = draft_input.get_evidence()
    ev_mode = getattr(draft_input, "evidence_mode", "photos4") or "photos4"
    if ev_list:
        cited_nums = set(re.findall(r"증거\s*(\d+)(?:\.jpg)?", body))
        expected_nums = {str(i + 1) for i in range(len(ev_list))}
        if len(cited_nums) != len(ev_list) or cited_nums != expected_nums:
            issues.append(
                f"본문에 인용된 증거 사진 개수({len(cited_nums)}개)가 선택된 장면 수({len(ev_list)}개)와 일치하지 않습니다."
            )

    if ev_mode == "video_photos3":
        if "영상" not in body:
            issues.append("영상 모드(video_photos3)에서는 본문에 '영상'이 언급되어야 합니다.")
    elif ev_mode == "photos4":
        if "영상" in body:
            issues.append("사진 모드(photos4)에서는 본문에 '영상'을 언급할 수 없습니다.")

    return issues


CHIP_MAP = {
    "방향지시등을 켜지 않았어요": "위반 의심 차량은 방향지시등을 켜지 않은 상태였습니다.",
    "터널 안 실선 구간이었어요": "터널 안 실선 구간이었습니다.",
    "교차로 앞 실선 구간이었어요": "교차로 앞 실선 구간이었습니다.",
    "갑자기 끼어들어 급제동했어요": "위반 의심 차량이 갑자기 끼어들어 신고자 차량이 급제동했습니다.",
    "앞차를 추월하려고 넘어왔어요": "위반 의심 차량이 앞차를 추월하려고 중앙선을 넘어왔습니다.",
    "중앙선을 넘어 유턴했어요": "위반 의심 차량이 중앙선을 넘어 유턴했습니다.",
    "중앙선을 넘어 좌회전했어요": "위반 의심 차량이 중앙선을 넘어 좌회전했습니다.",
    "마주 오던 차와 부딪힐 뻔했어요": "마주 오던 차량과 부딪힐 뻔한 상황이었습니다.",
    # SPEC 14-6-1 추가 6개 칩
    "방향지시등을 켜지 않고 차로를 바꿨어요": "위반 의심 차량은 방향지시등을 켜지 않은 채 차로를 변경했습니다.",
    "방향지시등 없이 끼어들었어요": "위반 의심 차량이 방향지시등 없이 끼어들었습니다.",
    "밤인데 등을 모두 끈 채 달렸어요": "위반 의심 차량은 야간에 등화를 모두 소등한 상태로 운행했습니다.",
    "미등이 꺼져 있어 잘 보이지 않았어요": "위반 의심 차량의 미등이 꺼져 있어 식별이 어려운 상태였습니다.",
    "화물차가 1차로로 계속 달렸어요": "화물차가 고속도로 1차로로 계속 주행했습니다.",
    "1차로에서 비켜 주지 않고 계속 달렸어요": "1차로에서 주행 차로로 비켜 주지 않고 계속 운행했습니다.",
}


def format_extra_note_for_prompt(extra: str | None) -> str | None:
    """Converts preset example chips to literary sentences, keeping custom text unchanged."""
    if not extra:
        return None
    trimmed = extra.strip()
    return CHIP_MAP.get(trimmed, extra)


DISPOSITION_TERMS = FORBIDDEN_DISPOSITION_TERMS


def is_risky_extra_note(text: str | None) -> bool:
    """Checks if extra_note contains forbidden disposition terms, amounts, plates, or profanity."""
    return bool(check_extra_note_issues(text, chip_map=CHIP_MAP))


def build_template_draft(
    draft_input: DraftInput,
    candidates: list[dict[str, Any]],
) -> DraftLLMOutput:
    """Deterministic fallback template compliant with SPEC 9-4, 14-6-1, using only fixed sentences."""
    v_type = draft_input.get_violation_type()
    v_info = VIOLATION_TYPES.get(v_type)

    if v_type == "other":
        basis_chunk_ids = []
        basis_reasons = {}
        citation_str = ""
        summary = ""
    elif not is_ai_supported(v_type):
        expected_cids = get_basis_chunk_ids(v_type)
        basis_chunk_ids = [clean_chunk_id(cid) for cid in expected_cids]
        summary = v_info.summary_in_template if v_info else ""
        basis_reasons = {cid: summary for cid in basis_chunk_ids}

        # citation_str 구성
        if candidates:
            cand_citations = [
                c["citation"]
                for c in candidates
                if any(is_same_chunk_id(c.get("chunk_id", ""), exp) for exp in expected_cids)
            ]
            if cand_citations:
                citation_str = ", ".join(cand_citations)
            else:
                citation_str = ", ".join(format_citation(cid) for cid in expected_cids)
        else:
            if v_type == "turn_signal":
                citation_str = "도로교통법 제38조 제1항"
            elif v_type == "night_lights":
                citation_str = "도로교통법 제37조 제1항"
            elif v_type == "highway_lane":
                citation_str = "도로교통법 제60조 제1항, 도로교통법 시행규칙 제39조 제1항"
            else:
                citation_str = ", ".join(format_citation(cid) for cid in expected_cids)
    else:
        # AI 지원 유형 (lane_change, center_line)
        required_cid = VIOLATION_BASIS_MAP.get(v_type)
        primary_cand = next((c for c in candidates if is_same_chunk_id(c.get("chunk_id", ""), required_cid)), None) if required_cid else None
        if not primary_cand and candidates:
            primary_cand = candidates[0]

        if primary_cand:
            basis_chunk_ids = [clean_chunk_id(primary_cand["chunk_id"])]
            citation_str = primary_cand["citation"]
        else:
            basis_chunk_ids = [required_cid] if required_cid else []
            citation_str = format_citation(required_cid) if required_cid else ""

        v_info = VIOLATION_TYPES.get(v_type)
        summary = (v_info.summary_in_template if v_info else "") or "이 조항은 도로 내 안전하고 원활한 통행을 도모하기 위한 규정입니다."
        basis_reasons = {cid: summary for cid in basis_chunk_ids}

    # 1문단: 일시, 장소, 추가 설명
    loc = draft_input.get_location()
    loc_str = format_location_str(loc)

    occ = draft_input.get_occurred_at()
    dt_str = format_occurred_at_str(occ)

    extra = draft_input.get_extra_note()
    template_checklist: list[str] = []
    extra_sentence = ""

    if extra and extra.strip():
        extra_val = extra.strip()
        if extra_val in CHIP_MAP:
            extra_sentence = " " + CHIP_MAP[extra_val]
        else:
            issues = check_extra_note_issues(extra_val, chip_map=CHIP_MAP)
            if issues:
                extra_sentence = ""
                template_checklist.append("추가 설명은 초안에 넣지 않았습니다. 필요하면 직접 덧붙여 주세요.")
                if "disposition" in issues:
                    template_checklist.append("추가 설명에 처분·금액 표현이 있어 초안에 옮기지 않았습니다")
                if "profanity" in issues:
                    template_checklist.append("추가 설명에 부적절한 표현이 있어 초안에 옮기지 않았습니다")
            else:
                extra_sentence = f' 신고자 설명: "{extra_val}"'
    else:
        extra_sentence = ""

    p1 = f"{dt_str}경 {loc_str}에서 있었던 교통법규 위반 의심 상황을 신고합니다.{extra_sentence}"

    # 2문단: 증거 장면 파일 이름 및 유형 문구 (본문에 영상 시각 금지)
    ev_mode = getattr(draft_input, "evidence_mode", "photos4") or "photos4"
    ev_list = draft_input.get_evidence()
    if ev_list:
        ev_names = ", ".join(ev.file_name for ev in ev_list)
    else:
        ev_names = "증거1.jpg"

    type_phrase = v_info.phrase_in_template if v_info else "교통법규에 부합하지 않는 방식으로 운행하는"
    if ev_mode == "video_photos3":
        p2 = f"첨부한 영상과 {ev_names}에서 {type_phrase} 것으로 보이는 장면이 있습니다."
    else:
        p2 = f"첨부한 {ev_names}에서 {type_phrase} 것으로 보이는 장면이 있습니다."

    # 3문단: 관련 조항 및 요지 (other 유형은 조문 인용 없이 일반 안전운전 안내 문장)
    if v_type == "other":
        p3 = "해당 도로는 모든 운전자가 안전하게 통행할 수 있도록 교통법규를 준수해야 하는 곳입니다. 원활한 교통 흐름과 안전을 위해 제반 규정을 준수하며 안전하게 운행하여야 합니다."
    else:
        p3 = f"관련 조항은 {citation_str}입니다. {summary}"

    # 4문단: 차량번호 및 확인 요청
    plate = draft_input.get_plate_number()
    plate_str = plate.strip() if plate and plate.strip() else "[차량번호 입력]"
    n_ev = len(ev_list)
    if ev_mode == "video_photos3":
        p4 = f"위반 의심 차량의 번호는 {plate_str}입니다. 첨부한 영상 1개와 증거 사진 {n_ev}장을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    else:
        p4 = f"위반 의심 차량의 번호는 {plate_str}입니다. 첨부한 증거 사진 {n_ev}장을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."

    body = f"{p1}\n\n{p2}\n\n{p3}\n\n{p4}"

    rep_mode = draft_input.get_report_mode()
    title = build_draft_title(loc, v_type, report_mode=rep_mode)

    return DraftLLMOutput(
        title=title,
        body=body,
        basis_chunk_ids=basis_chunk_ids,
        basis_reasons=basis_reasons,
        checklist=template_checklist,
    )


# ---------------------------------------------------------
# Draft Generation Orchestrator
# ---------------------------------------------------------

DEFAULT_CHECKLIST = [
    "위반 차량의 번호판이 증거 사진에서 명확하게 식별되는지 확인하셨나요?",
    "발생 일시와 위치가 실제 상황과 정확히 일치하는지 확인하셨나요?",
    "단정적인 처벌 요구 문구 대신 객관적 사실 위주로 작성되었는지 확인하셨나요?",
    "신고 접수 전 증거 사진을 다운로드하여 보관하셨나요?",
]


def build_draft_prompt(
    draft_input: DraftInput,
    candidates: list[dict[str, Any]],
    prev_issues: list[str] | None = None,
    prompt_version: str | None = None,
) -> str:
    ver = prompt_version or settings.DRAFT_PROMPT_VERSION
    rep_mode = draft_input.get_report_mode()
    if rep_mode == "multi":
        prompt_template_path = ROOT_DIR / "backend" / "app" / "graph" / "prompts" / "draft_v7_multi.md"
        if not prompt_template_path.exists():
            prompt_template_path = ROOT_DIR / "backend" / "app" / "graph" / "prompts" / f"draft_{ver}.md"
    else:
        prompt_template_path = ROOT_DIR / "backend" / "app" / "graph" / "prompts" / f"draft_{ver}.md"
        if not prompt_template_path.exists():
            prompt_template_path = ROOT_DIR / "backend" / "app" / "graph" / "prompts" / "draft_v1.md"
    prompt_template = prompt_template_path.read_text(encoding="utf-8")

    v_type = draft_input.get_violation_type()
    v_info = VIOLATION_TYPES.get(v_type)
    type_desc = "복합 위반 (신고자 설명 기반)" if rep_mode == "multi" else (v_info.prompt_desc if v_info else v_type)
    extra = draft_input.get_extra_note()
    if is_risky_extra_note(extra):
        prompt_extra = None
    else:
        prompt_extra = format_extra_note_for_prompt(extra)

    if ver in ("v1", "v2", "v3", "v4"):
        loc_str = format_location_str(draft_input.get_location())
        plate_str = draft_input.get_plate_number() or "없음 ([차량번호 입력] 사용)"
    else:
        loc_str = "[장소]"
        plate_str = "[차량번호]" if draft_input.get_plate_number() else "없음 ([차량번호 입력] 사용)"
        if prompt_extra:
            prompt_extra = re.sub(r"(?<!\d)\d{2,3}[가-힣]\s*\d{4}(?!\d)", "[차량번호]", prompt_extra)

    occ_str = format_occurred_at_str(draft_input.get_occurred_at())

    intake_block = (
        f"- 위반 유형: {type_desc}\n"
        f"- 발생 일시: {occ_str} ({draft_input.get_occurred_at()})\n"
        f"- 발생 장소: {loc_str}\n"
        f"- 차량번호: {plate_str}\n"
        f"- 추가 설명: {prompt_extra or '없음'}"
    )

    ev_mode = getattr(draft_input, "evidence_mode", "photos4") or "photos4"
    mode_kr = "영상 1개 + 사진 3장 (영상 모드)" if ev_mode == "video_photos3" else "사진 4장 (사진 모드)"
    ev_items = [f"- 모드: {mode_kr}"]
    for ev in draft_input.get_evidence():
        s_kr = "AI 추천" if ev.source == "ai" else "사용자 선택"
        ev_items.append(f"- {ev.file_name} ({format_time_sec(ev.time_sec)}, {s_kr})")
    evidence_block = "\n".join(ev_items) if ev_items else "없음"

    observation = draft_input.observation
    if observation:
        if hasattr(observation, "model_dump"):
            obs_dict = observation.model_dump()
        elif isinstance(observation, dict):
            obs_dict = observation
        else:
            obs_dict = dict(observation)
        observation_block = (
            f"- 구간: {obs_dict.get('start_time')} ~ {obs_dict.get('end_time')}\n"
            f"- 식별 차선: {obs_dict.get('lane_marking')}\n"
            f"- 관찰 내용: {obs_dict.get('rationale')}"
        )
    else:
        observation_block = "없음"

    legal_items = []
    for c in candidates:
        req_tag = " (필수)" if c["is_required"] else ""
        content_preview = c["content"].replace("\n", " ")[:150]
        legal_items.append(f"- [{c['chunk_id']}] {c['citation']}{req_tag}: {content_preview}")
    legal_block = "\n".join(legal_items)

    if prev_issues:
        retry_block = "이전 초안의 문제:\n" + "\n".join(f"- {i}" for i in prev_issues) + "\n위 문제를 반드시 수정하여 다시 작성하세요.\n\n"
    else:
        retry_block = ""

    return prompt_template.format(
        retry_block=retry_block,
        intake_block=intake_block,
        evidence_block=evidence_block,
        observation_block=observation_block,
        legal_block=legal_block,
    )


def call_draft_model(
    prompt_text: str,
    client: Any | None = None,
    model_name: str | None = None,
) -> DraftLLMOutput:
    if client is None:
        api_key = settings.require_gemini_api_key()
        client = genai.Client(api_key=api_key)
    target_model = model_name or settings.require_gemini_draft_model()

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GeminiDraftSchema,
        http_options=types.HttpOptions(timeout=60000),
    )
    with trace_generation(
        name="call_draft_model",
        model=target_model,
        input_data={"prompt": prompt_text},
    ) as gen_trace:
        response = client.models.generate_content(
            model=target_model,
            contents=prompt_text,
            config=config,
        )
        resp_text = getattr(response, "text", None) or ""
        parsed_data = json.loads(resp_text)
        result = DraftLLMOutput(**parsed_data)
        gen_trace.record_success(
            output=result.model_dump(),
            usage=extract_genai_usage(response),
        )
        return result


def replace_placeholders(
    text: str,
    draft_input: DraftInput,
) -> str:
    """Replaces [장소] and [차량번호] placeholders with actual values, avoiding duplicate '부근'."""
    if not text:
        return text

    actual_loc = format_location_str(draft_input.get_location())
    # Handle [장소] 부근 first so it doesn't become '... 부근 부근' or '... 인근 부근'
    text = text.replace("[장소] 부근", actual_loc)
    text = text.replace("[장소]", actual_loc)
    text = re.sub(r"(인근|부근|근처|앞|주변|일대|사거리|교차로|삼거리|오거리|네거리)(\s*부근)+", r"\1", text)

    plate = draft_input.get_plate_number()
    actual_plate = plate.strip() if plate and plate.strip() else "[차량번호 입력]"
    text = text.replace("[차량번호]", actual_plate)
    return text


def assemble_draft_report(
    llm_out: DraftLLMOutput,
    draft_input: DraftInput,
    candidates: list[dict[str, Any]],
    attempts_num: int,
    passed_val: bool,
    issues_list: list[str],
    fallback_val: bool,
    first_issues: list[str] | None = None,
    model_name: str | None = None,
    prompt_version: str | None = None,
    kb_version: int | None = None,
) -> DraftReport:
    chosen_legal: list[LegalBasis] = []
    cand_map = {clean_chunk_id(c["chunk_id"]): c for c in candidates}
    for raw_cid in llm_out.basis_chunk_ids:
        cid = clean_chunk_id(raw_cid)
        matched_cand = cand_map.get(cid)
        if not matched_cand:
            for k, c in cand_map.items():
                if is_same_chunk_id(k, cid):
                    matched_cand = c
                    cid = k
                    break
        cit = matched_cand["citation"] if matched_cand else format_citation(cid)
        raw_reason = llm_out.basis_reasons.get(cid) or llm_out.basis_reasons.get(raw_cid) or "관련 법령 통행 규정입니다."
        reason = replace_placeholders(raw_reason, draft_input)
        chosen_legal.append(LegalBasis(chunk_id=cid, citation=cit, summary=reason))

    ev_refs = [f"{ev.file_name} ({format_time_sec(ev.time_sec)})" for ev in draft_input.get_evidence()]

    checklist_items = list(DEFAULT_CHECKLIST)
    if getattr(llm_out, "checklist", None):
        for item in llm_out.checklist:
            if item not in checklist_items:
                checklist_items.append(item)

    extra = draft_input.get_extra_note()
    extra_issues = check_extra_note_issues(extra, chip_map=CHIP_MAP)
    if "disposition" in extra_issues:
        risky_msg = "추가 설명에 처분·금액 표현이 있어 초안에 옮기지 않았습니다"
        if risky_msg not in checklist_items:
            checklist_items.append(risky_msg)
    if "profanity" in extra_issues:
        profanity_msg = "추가 설명에 부적절한 표현이 있어 초안에 옮기지 않았습니다"
        if profanity_msg not in checklist_items:
            checklist_items.append(profanity_msg)

    model_used = "template" if fallback_val else (model_name or settings.require_gemini_draft_model())
    p_ver = prompt_version or settings.DRAFT_PROMPT_VERSION
    k_ver = kb_version if kb_version is not None else 2

    # SPEC 9-1: 제목은 코드가 만든다.
    rep_mode = draft_input.get_report_mode()
    code_title = build_draft_title(draft_input.get_location(), draft_input.get_violation_type(), report_mode=rep_mode)
    final_body = replace_placeholders(llm_out.body, draft_input)

    return DraftReport(
        title=code_title,
        body=final_body,
        legal_basis=chosen_legal,
        evidence_refs=ev_refs,
        checklist=checklist_items,
        model=model_used,
        prompt_version=p_ver,
        kb_version=k_ver,
        citation_check=CitationCheck(
            passed=passed_val,
            attempts=attempts_num,
            issues=issues_list,
            fallback_used=fallback_val,
            first_attempt_issues=first_issues or [],
        ),
        report_mode=rep_mode,
    )


def to_evidence_refs(
    times: list[float],
    recommended_times: list[float] | None = None,
) -> list[dict[str, Any]]:
    rec_times = recommended_times or []
    refs = []
    for idx, t in enumerate(times):
        # 프론트가 0.5초 격자로 스냅할 때 최대 오차는 ±0.25초이므로 부동소수점 오차를 감안해 0.25 + 1e-6까지 AI 추천으로 인정
        is_ai = any(abs(float(t) - float(rt)) <= 0.25 + 1e-6 for rt in rec_times)
        refs.append({
            "file_name": f"증거{idx + 1}.jpg",
            "time_sec": round(float(t), 2),
            "source": "ai" if is_ai else "user",
            "path": None,
        })
    return refs


def generate_draft(
    draft_input: DraftInput,
    analysis: Any | None = None,
    client: Any | None = None,
    db_url: str | None = None,
) -> DraftReport:
    """Generates draft report following SPEC 9-1 ~ 9-4 with validation and retry loop."""
    kb_version = get_max_kb_version(db_url=db_url)
    model_name = settings.require_gemini_draft_model()
    prompt_version = settings.DRAFT_PROMPT_VERSION

    # 1. Observation extraction
    if draft_input.observation:
        observation = draft_input.observation
    elif analysis is not None:
        observation = select_observation(analysis, draft_input.get_evidence())
        draft_input.observation = observation
    else:
        observation = None

    # 2. Legal context bundle and candidate building
    v_type = draft_input.get_violation_type()
    v_info = VIOLATION_TYPES.get(v_type)
    type_desc = v_info.prompt_desc if v_info else v_type
    extra = draft_input.get_extra_note()
    clean_extra = extra if (extra and not is_risky_extra_note(extra)) else ""
    query = f"{type_desc} {clean_extra}".strip() if clean_extra else type_desc

    bundle = build_legal_context(query, violation_type=v_type, db_url=db_url, client=client)
    candidates = build_candidates(bundle, violation_type=v_type)

    # 3. LLM Generation and Retry Loop
    if client is None:
        api_key = settings.require_gemini_api_key()
        client = genai.Client(api_key=api_key)

    attempts = 0
    issues: list[str] = []
    first_issues: list[str] = []
    llm_output: DraftLLMOutput | None = None

    for attempt_idx in range(1, 3):
        attempts = attempt_idx
        prompt_text = build_draft_prompt(
            draft_input=draft_input,
            candidates=candidates,
            prev_issues=issues if attempt_idx > 1 else None,
            prompt_version=prompt_version,
        )

        try:
            llm_output = call_draft_model(
                prompt_text=prompt_text,
                client=client,
                model_name=model_name,
            )

            issues = validate_draft(llm_output, draft_input, candidates)
            if attempt_idx == 1 and issues:
                first_issues = list(issues)

            if not issues:
                return assemble_draft_report(
                    llm_out=llm_output,
                    draft_input=draft_input,
                    candidates=candidates,
                    attempts_num=attempts,
                    passed_val=True,
                    issues_list=[],
                    fallback_val=False,
                    first_issues=first_issues,
                    model_name=model_name,
                    prompt_version=prompt_version,
                    kb_version=kb_version,
                )
            print(f"[INFO] Draft validation attempt {attempt_idx} failed ({len(issues)} issues): {issues}")
            logger.warning(f"Draft validation attempt {attempt_idx} failed with {len(issues)} issues: {issues}")

        except Exception as exc:
            err_str = str(exc)
            logger.error(f"Gemini API error during draft generation (attempt {attempt_idx}): {err_str}")

            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            is_429 = code in (429, "429") or "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
            if is_429:
                logger.error("429 Rate limit encountered. Immediately using template fallback.")
                template_out = build_template_draft(draft_input, candidates)
                return assemble_draft_report(
                    llm_out=template_out,
                    draft_input=draft_input,
                    candidates=candidates,
                    attempts_num=attempts,
                    passed_val=False,
                    issues_list=[f"Gemini API 429 Quota Exceeded: {err_str}"],
                    fallback_val=True,
                    first_issues=first_issues,
                    model_name=model_name,
                    prompt_version=prompt_version,
                    kb_version=kb_version,
                )

            # 503 or Timeout: retry 1 time
            is_retryable = (
                isinstance(exc, (TimeoutError, httpx.TimeoutException))
                or code in (503, "503", 504, "504")
                or any(w in err_str for w in ["503", "UNAVAILABLE", "timeout", "Timeout"])
            )
            if attempt_idx == 1 and is_retryable:
                issues = [f"Transient error ({err_str}). Retrying once."]
                first_issues = list(issues)
                continue
            else:
                template_out = build_template_draft(draft_input, candidates)
                return assemble_draft_report(
                    llm_out=template_out,
                    draft_input=draft_input,
                    candidates=candidates,
                    attempts_num=attempts,
                    passed_val=False,
                    issues_list=[f"Gemini API Error: {err_str}"] + issues,
                    fallback_val=True,
                    first_issues=first_issues,
                    model_name=model_name,
                    prompt_version=prompt_version,
                    kb_version=kb_version,
                )

    # If both attempts failed validation:
    logger.warning("Both LLM generation attempts failed validation. Falling back to template draft.")
    template_out = build_template_draft(draft_input, candidates)
    return assemble_draft_report(
        llm_out=template_out,
        draft_input=draft_input,
        candidates=candidates,
        attempts_num=attempts,
        passed_val=False,
        issues_list=issues,
        fallback_val=True,
        first_issues=first_issues,
        model_name=model_name,
        prompt_version=prompt_version,
        kb_version=kb_version,
    )
