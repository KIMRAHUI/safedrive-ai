import re

# 1. 처분·단정 표현 (SPEC 9-3 Rule 4 및 draft.py 공통 상수)
FORBIDDEN_DISPOSITION_TERMS: list[str] = [
    "벌금",
    "범칙금",
    "과태료",
    "벌점",
    "처벌",
    "위반하였습니다",
    "위반했습니다",
    "침범하였습니다",
    "침범했습니다",
    "명백",
]

# 2. 욕설 키워드 (정규화 후 매칭)
# 단독 "꺼져" 제외 -> "꺼지세요/꺼져라/꺼져버려" 형태만
# 단독 "새끼" 제외 -> "개새끼", "새끼야" 형태만
# "씹" 단독 제외 -> "씹새", "씹할" 형태만
PROFANITY_WORDS: list[str] = [
    "시발",
    "씨발",
    "시이발",
    "씨이발",
    "시일발",
    "개새끼",
    "새끼야",
    "병신",
    "지랄",
    "존나",
    "졸라",
    "미친놈",
    "미친년",
    "입닥쳐",
    "닥쳐라",
    "닥치세요",
    "꺼지세요",
    "꺼져라",
    "꺼져버려",
    "좆",
    "ㅈ같",
    "엿먹",
    "씹새",
    "씹할",
]

# 3. 초성 줄임말
PROFANITY_INITIALS: list[str] = [
    "ㅅㅂ",
    "ㅆㅂ",
    "ㅂㅅ",
    "ㅈㄹ",
    "ㅈㄴ",
    "ㄲㅈ",
    "ㅁㅊㄴ",
]

# 4. '출발'을 뜻하거나 안전한 관용어 (판정 전 제외)
SAFE_EXCLUSION_WORDS: list[str] = [
    "시발점",
    "시발역",
    "시발지",
    "시발차",
    "졸라매",
    "졸라맸",
    "졸라맨",
]

AMOUNT_REGEX = re.compile(r"\d+[\d,]*\s*(?:만\s*)?원")
PLATE_REGEX = re.compile(r"(?<!\d)\d{2,3}[가-힣]\s*\d{4}(?!\d)")
PHONE_REGEX = re.compile(
    r"(?<!\d)(?:010[-\s]?\d{4}[-\s]?\d{4}|01[16789][-\s]?\d{3,4}[-\s]?\d{4}|(?:02|0[3-6][1-5]|070)[-\s]\d{3,4}[-\s]\d{4})(?!\d)"
)
RRN_REGEX = re.compile(r"(?<!\d)\d{6}\s*-\s*\d{7}(?!\d)")


def contains_personal_info(text: str) -> bool:
    """텍스트에 휴대폰 번호, 일반 전화번호, 주민등록번호 패턴이 포함되어 있는지 판정 (SPEC 8-4)."""
    if not text:
        return False
    if bool(PHONE_REGEX.search(text)):
        return True
    if bool(RRN_REGEX.search(text)):
        return True
    return False


def normalize_for_profanity(text: str) -> str:
    """공백, 점, 특수문자를 제거하고 숫자 혼용(1->이 등)을 한글로 환원."""
    # 시발점 등 정상 단어 사전 제거
    cleaned = text
    for safe_word in SAFE_EXCLUSION_WORDS:
        cleaned = cleaned.replace(safe_word, "")

    num_map = {
        "1": "이",
    }
    chars = []
    for ch in cleaned:
        if ch in num_map:
            chars.append(num_map[ch])
        elif ch.isalnum() or ("가" <= ch <= "힣") or ("ㄱ" <= ch <= "ㅣ"):
            chars.append(ch)

    normalized = "".join(chars).lower()
    # 영문/한글/자모/숫자 외의 기호나 밑줄 등 제거
    normalized = re.sub(r"[^\w가-힣ㄱ-ㅎㅏ-ㅣ]", "", normalized)
    normalized = normalized.replace("_", "")
    return normalized


def contains_profanity(text: str) -> bool:
    """텍스트에 흔한 욕설이나 초성 줄임말이 포함되어 있는지 판정."""
    if not text:
        return False
    norm = normalize_for_profanity(text)
    for word in PROFANITY_WORDS:
        if word in norm:
            return True
    for init in PROFANITY_INITIALS:
        if init in norm:
            return True
    return False


def contains_disposition_or_amount(text: str) -> bool:
    """처분·단정 표현, 금액 표현, 차량번호 모양, 개인정보(전화번호·주민등록번호)가 포함되어 있는지 판정."""
    if not text:
        return False
    if any(term in text for term in FORBIDDEN_DISPOSITION_TERMS):
        return True
    if bool(AMOUNT_REGEX.search(text)):
        return True
    if bool(PLATE_REGEX.search(text)):
        return True
    if contains_personal_info(text):
        return True
    return False


def check_extra_note_issues(text: str | None, chip_map: dict[str, str] | None = None) -> list[str]:
    """추가 설명에 포함된 위험 요소 목록 반환 ('disposition', 'profanity')."""
    if not text or not text.strip():
        return []
    val = text.strip()
    if chip_map and val in chip_map:
        return []

    issues = []
    if contains_disposition_or_amount(val):
        issues.append("disposition")
    if contains_profanity(val):
        issues.append("profanity")
    return issues
