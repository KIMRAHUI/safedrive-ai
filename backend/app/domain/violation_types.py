from dataclasses import dataclass, field
from typing import Any, Literal

ViolationTypeCode = Literal[
    "lane_change",
    "center_line",
    "turn_signal",
    "night_lights",
    "highway_lane",
    "other",
]


@dataclass(frozen=True)
class ViolationTypeInfo:
    code: ViolationTypeCode
    display_name: str
    ai_supported: bool
    basis_chunk_ids: list[str]
    draft_title_name: str
    phrase_in_template: str
    summary_in_template: str
    prompt_desc: str
    chips: list[tuple[str, str]] = field(default_factory=list)


VIOLATION_TYPES: dict[ViolationTypeCode, ViolationTypeInfo] = {
    "lane_change": ViolationTypeInfo(
        code="lane_change",
        display_name="진로변경 위반",
        ai_supported=True,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        draft_title_name="차로 변경 위반",
        phrase_in_template="진로변경이 제한된 구간에서 차로를 변경하는",
        summary_in_template="이 조항은 안전표지로 진로변경이 금지된 곳에서 진로를 변경하지 않도록 정하고 있습니다.",
        prompt_desc="진로변경 위반(실선 차로변경)",
        chips=[
            ("방향지시등을 켜지 않았어요", "위반 의심 차량은 방향지시등을 켜지 않은 상태였습니다."),
            ("터널 안 실선 구간이었어요", "터널 안 실선 구간이었습니다."),
            ("교차로 앞 실선 구간이었어요", "교차로 앞 실선 구간이었습니다."),
            ("갑자기 끼어들어 급제동했어요", "위반 의심 차량이 갑자기 끼어들어 신고자 차량이 급제동했습니다."),
        ],
    ),
    "center_line": ViolationTypeInfo(
        code="center_line",
        display_name="중앙선 침범",
        ai_supported=True,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        draft_title_name="중앙선 침범",
        phrase_in_template="중앙선을 넘어 진행하는",
        summary_in_template="이 조항은 차마가 도로 중앙(중앙선)의 우측 부분을 통행하도록 정하고 있습니다.",
        prompt_desc="중앙선 침범",
        chips=[
            ("앞차를 추월하려고 넘어왔어요", "위반 의심 차량이 앞차를 추월하려고 중앙선을 넘어왔습니다."),
            ("중앙선을 넘어 유턴했어요", "위반 의심 차량이 중앙선을 넘어 유턴했습니다."),
            ("중앙선을 넘어 좌회전했어요", "위반 의심 차량이 중앙선을 넘어 좌회전했습니다."),
            ("마주 오던 차와 부딪힐 뻔했어요", "마주 오던 차량과 부딪힐 뻔한 상황이었습니다."),
        ],
    ),
    "turn_signal": ViolationTypeInfo(
        code="turn_signal",
        display_name="방향지시등 미점등",
        ai_supported=False,
        basis_chunk_ids=["road_traffic_act:38:1:0"],
        draft_title_name="방향지시등 미점등 진로변경",
        phrase_in_template="방향지시등을 켜지 않고 진로를 변경하는",
        summary_in_template="이 조항은 좌회전·우회전·유턴 또는 진로를 변경할 때 방향지시등 등으로 신호를 하도록 정하고 있습니다.",
        prompt_desc="방향지시등 미점등",
        chips=[
            ("방향지시등을 켜지 않고 차로를 바꿨어요", "위반 의심 차량은 방향지시등을 켜지 않은 채 차로를 변경했습니다."),
            ("방향지시등 없이 끼어들었어요", "위반 의심 차량이 방향지시등 없이 끼어들었습니다."),
        ],
    ),
    "night_lights": ViolationTypeInfo(
        code="night_lights",
        display_name="야간 등화 미점등",
        ai_supported=False,
        basis_chunk_ids=["road_traffic_act:37:1:0"],
        draft_title_name="야간 등화 미점등 운행",
        phrase_in_template="야간에 전조등이나 미등 등 등화를 켜지 않고 운행하는",
        summary_in_template="이 조항은 밤에 도로에서 차를 운행할 때 전조등·차폭등·미등 등의 등화를 켜도록 정하고 있습니다.",
        prompt_desc="야간 등화 미점등",
        chips=[
            ("밤인데 등을 모두 끈 채 달렸어요", "위반 의심 차량은 야간에 등화를 모두 소등한 상태로 운행했습니다."),
            ("미등이 꺼져 있어 잘 보이지 않았어요", "위반 의심 차량의 미등이 꺼져 있어 식별이 어려운 상태였습니다."),
        ],
    ),
    "highway_lane": ViolationTypeInfo(
        code="highway_lane",
        display_name="고속도로 지정차로 위반",
        ai_supported=False,
        basis_chunk_ids=["road_traffic_act:60:1:0", "enforcement_rule:39:1:0"],
        draft_title_name="고속도로 지정차로 위반",
        phrase_in_template="고속도로에서 지정된 차로를 준수하지 않고 통행하는",
        summary_in_template="이 조항은 고속도로에서 차종별로 정해진 지정차로에 따라 통행하도록 정하고 있습니다.",
        prompt_desc="고속도로 지정차로 위반",
        chips=[
            ("화물차가 1차로로 계속 달렸어요", "화물차가 고속도로 1차로로 계속 주행했습니다."),
            ("1차로에서 비켜 주지 않고 계속 달렸어요", "1차로에서 주행 차로로 비켜 주지 않고 계속 운행했습니다."),
        ],
    ),
    "other": ViolationTypeInfo(
        code="other",
        display_name="그 밖의 위반",
        ai_supported=False,
        basis_chunk_ids=[],
        draft_title_name="교통법규 위반 차량 신고",
        phrase_in_template="교통법규에 부합하지 않는 방식으로 운행하는",
        summary_in_template="",
        prompt_desc="그 밖의 위반",
        chips=[],
    ),
}


VIOLATION_BASIS_MAP: dict[str, str] = {
    code: info.basis_chunk_ids[0]
    for code, info in VIOLATION_TYPES.items()
    if info.basis_chunk_ids
}


def get_all_violation_types() -> list[ViolationTypeInfo]:
    return list(VIOLATION_TYPES.values())


def get_all_violation_codes() -> list[ViolationTypeCode]:
    return list(VIOLATION_TYPES.keys())


def get_violation_type(code: str) -> ViolationTypeInfo:
    if code not in VIOLATION_TYPES:
        raise ValueError(f"Unknown violation type: {code}")
    return VIOLATION_TYPES[code]  # type: ignore[index]


def is_valid_violation_type(code: str | None) -> bool:
    if not code:
        return False
    return code in VIOLATION_TYPES


def is_ai_supported(code: str | None) -> bool:
    if not code or code not in VIOLATION_TYPES:
        return False
    return VIOLATION_TYPES[code].ai_supported  # type: ignore[index]


def get_basis_chunk_ids(code: str) -> list[str]:
    if code not in VIOLATION_TYPES:
        return []
    return VIOLATION_TYPES[code].basis_chunk_ids  # type: ignore[index]


def get_violation_types_public_payload() -> list[dict[str, Any]]:
    """화면용 공개 위반 유형 목록 반환 (SPEC 14-6-1, 순서는 표 순서)."""
    return [
        {
            "code": info.code,
            "display_name": info.display_name,
            "ai_supported": info.ai_supported,
            "chips": [c[0] for c in info.chips],
        }
        for info in get_all_violation_types()
    ]

