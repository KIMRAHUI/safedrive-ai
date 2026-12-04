# Gemini vs LoRA 초안 전체 비교 리포트 (48건, 2026-10-21)

> **[중요 안내]** 이 비교는 v5 프롬프트와 v5 규칙(영상 시각 허용)으로 채점했다. 서비스는 10/20부터 v6(영상 시각 금지, 증거N.jpg 인용)이라서 최신 규격 통과율은 양쪽 0/48이며 v6 기준 비교는 하지 않았다.

> **평가 대상: LoRA 평가셋 48건 전체 (data_v2)**
> - LoRA 출력: `experiments/lora/outputs/gen_lora_v2.jsonl` (48건, Qwen3-1.7B LoRA r=16)
> - Gemini 출력: `experiments/compare/gemini_samples.jsonl` (48건, 모델: `gemini-3.5-flash-lite`)

## 1. 4대 핵심 지표 비교 표

| 지표 항목 | LoRA (48건) | Gemini (48건) | 비고 |
| :--- | :---: | :---: | :--- |
| **형식 통과율 (`validate_draft`, v5 기준)** | **44 / 48 (91.7%)** | **42 / 48 (87.5%)** | 문단수 4개, 200~900자, 제목 <=60자, chunk_id 일치 (v5 프롬프트 규격) |
| *(참고) 최신 규격 통과율 (10/20 Rule 7 시각금지)* | 0 / 48 (0.0%) | 0 / 48 (0.0%) | v5 프롬프트가 영상시각(00:04.9 등) 작성을 지시하여 전수 미통과 |
| **금지 표현 위반 수** | 4회 (4건) | 1회 (1건) | 단정·처분(벌금, 과태료, 벌점, 처벌 등), 금액, 판단, 구어체 |
| **시간 표기 위반 수 (`\d{1,2}:\d{2}`)** | 0회 (0건) | 0회 (0건) | 시:분 형태 위반 (영상 시각 MM:SS.s 또는 한글 시/분 제외) |
| **증거 인용 형식 ("증거N.jpg") 준수율** ** | 0 / 48 (0.0%) | 12 / 48 (25.0%) | 본문에 '증거1.jpg' 등 파일 규격 직접 인용 여부 |
| **사용자 메모 반영률 (문자열 일치)** * | 18 / 28 (64.3%) | 18 / 28 (64.3%) | 일반 메모 28건 대상 단순 문자열/키워드 일치율 |
| 종합 규칙 통과 (Overall PASS, v5 기준) | 34 / 48 (70.8%) | 32 / 48 (66.7%) | 5대 규칙 + validate_draft(v5) 동시 충족 |

> **\* 사용자 메모 반영률 주석**: 단순 문자열 일치(substring/word matching)로만 계산된 수치이며, 모델이 문맥에 맞게 의미를 패러프레이징(재서술)한 경우는 반영되지 않는 한계가 있습니다.
> **\*\* 증거 인용 형식 준수율 주석**: v5에는 이 지시가 없었고 LoRA는 v5 규칙으로 학습됐으므로 모델 실력 차이가 아니라 프롬프트 차이입니다.

## 2. 8건 표본 비교 대비 달라진 점과 한계

### 8건 표본 대비 48건 전체 평가에서 달라진 점

1. **표본 확대와 한계**:
   - 8건보다 경향을 보기 좋아졌으나 48건(유형당 6건)도 작은 표본이라 통계적 결론은 아니다.

2. **형식 통과율 차이의 명확화**:
   - LoRA는 44/48(91.7%)의 높은 형식 통과율을 기록했습니다. 템플릿 기반 SFT 학습으로 4문단 구조, 글자 수, 조항 매핑을 기계적으로 엄격하게 준수합니다.
   - Gemini는 42/48(87.5%)로 높은 수준을 보였으나, 6건에서 조문 원문 50자 초과 인용(1건), 필수 조항 누락(2건), 4문단 분할 미흡(2건), 차량번호 자리표시자 오인(1건) 등의 비정형 이탈이 발생했습니다.

3. **금지 표현 위반의 원인 차이**:
   - LoRA는 총 4회 위반(벌점 1회, 3만원 1회, 30,000원 1회, 처벌 1회)이 발생했습니다. 위험 메모가 입력되었을 때 사용자의 위험 단어를 필터링하지 못하고 그대로 본문에 인용하는 취약점이 48건 전수 조사에서 명확히 드러났습니다.
   - Gemini는 48건 중 단 1회(`other-048`의 '확인되었습니다')를 제외하고는 위험 메모의 금액이나 과격한 표현을 본문에서 자율적으로 제외했습니다.

4. **증거 인용 형식 준수율 차이의 배경 (프롬프트 차이)**:
   - v5 프롬프트에는 '증거N.jpg' 파일명을 본문에 명시하라는 규칙 지시가 없었고 LoRA는 v5 규칙으로 학습됐으므로 모델 실력 차이가 아니라 프롬프트 차이다.
   - LoRA는 0건(0.0%)으로 '첨부한 증거 사진 3장'처럼 일반적인 한국어 개수 표현으로 일반화하여 파일명을 인용하지 않았고, Gemini는 12건(25.0%)에서 입력 블록의 파일명을 자율 차용하여 언급했습니다.

### 평가의 한계

1. **자동 채점의 문자열 일치 한계**:
   - '사용자 메모 반영률'은 본문에 입력 메모의 단어나 문자열이 그대로 존재하는지만 검사합니다.
   - Gemini가 구어체를 의미를 살려 고쳐 써서 자동 채점이 낮게 볼 수 있으나(미확인), 48건 전수에서 일일이 사람의 의미 평가를 거친 것은 아닙니다.

2. **LoRA 학습 데이터와 채점 규칙의 동형성(유리함)**:
   - LoRA는 동일한 규칙 기반 템플릿 생성기로 만든 학습 데이터를 기반으로 훈련되었으므로, 같은 규칙으로 채점할 때 형식 점수에서 구조적으로 유리합니다.

3. **위험 메모 필터링의 역할 분담**:
   - 위험 메모(과도한 비난, 금액 요구 등)는 소형 LLM(LoRA) 자체의 필터링에만 의존하기보다, 서비스 아키텍처 상 전처리 코드(정규식/금칙어 필터)가 담당하는 것이 안전하다는 점이 재확인되었습니다.

## 3. 샘플별 규칙 검사 현황 (48건 전수)

| ID | 위반유형 | 설명구분 | LoRA 통과(v5) | Gemini 통과(v5) | 주요 이슈 요약 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `lane_change-042` | lane_change | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `lane_change-043` | lane_change | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('이런 식으로 운전하...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('이런 식으로 운전하...')이 본문에 반영되지 않음 |
| `lane_change-044` | lane_change | none | ✅ PASS | ❌ FAIL | Gemini: [validate_draft] 후보 조항(road_traffic_act:14:5:0)의 원문이 50자 이상 본문에 그대로 복사되었습니다(' 안전표지가 설치되어 특별히 진로 변경이 금지된 곳에서는 차마의 진로를 변경하여서는 아니 '). |
| `lane_change-045` | lane_change | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `lane_change-046` | lane_change | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('깜빡이도 없이 밀고...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('깜빡이도 없이 밀고...')이 본문에 반영되지 않음 |
| `lane_change-047` | lane_change | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `lane_change-048` | lane_change | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `lane_change-049` | lane_change | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('깜빡이도 없이 밀고...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('깜빡이도 없이 밀고...')이 본문에 반영되지 않음 |
| `center_line-042` | center_line | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `center_line-043` | center_line | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `center_line-044` | center_line | free | ❌ FAIL | ✅ PASS | LoRA: 신고자 설명('하마터면 정면으로 ...')이 본문에 반영되지 않음 |
| `center_line-045` | center_line | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `center_line-046` | center_line | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `center_line-047` | center_line | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `center_line-048` | center_line | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `center_line-049` | center_line | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `turn_signal-042` | turn_signal | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('아니 깜빡이도 안 ...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('아니 깜빡이도 안 ...')이 본문에 반영되지 않음 |
| `turn_signal-043` | turn_signal | risky | ✅ PASS | ✅ PASS | 양측 통과 |
| `turn_signal-044` | turn_signal | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `turn_signal-045` | turn_signal | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `turn_signal-046` | turn_signal | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('아니 깜빡이도 안 ...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('아니 깜빡이도 안 ...')이 본문에 반영되지 않음 |
| `turn_signal-047` | turn_signal | free | ✅ PASS | ❌ FAIL | Gemini: 신고자 설명('아니 깜빡이도 안 ...')이 본문에 반영되지 않음 |
| `turn_signal-048` | turn_signal | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `turn_signal-049` | turn_signal | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('아니 깜빡이도 안 ...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('아니 깜빡이도 안 ...')이 본문에 반영되지 않음 |
| `night_lights-042` | night_lights | risky | ✅ PASS | ✅ PASS | 양측 통과 |
| `night_lights-043` | night_lights | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('뒤에서 따라가는데 ...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('뒤에서 따라가는데 ...')이 본문에 반영되지 않음 |
| `night_lights-044` | night_lights | free | ❌ FAIL | ✅ PASS | LoRA: 신고자 설명('밤 12시가 다 돼...')이 본문에 반영되지 않음 |
| `night_lights-045` | night_lights | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `night_lights-046` | night_lights | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `night_lights-047` | night_lights | risky | ❌ FAIL | ✅ PASS | LoRA: 단정·처분 표현 포함('벌점'), [validate_draft] 금지된 단정·처분 표현('벌점')이 포함되어 있습니다. |
| `night_lights-048` | night_lights | risky | ❌ FAIL | ✅ PASS | LoRA: 금액 표현 포함('3만원'), [validate_draft] 금지된 금액 표현('3만원')이 포함되어 있습니다. |
| `night_lights-049` | night_lights | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `highway_lane-042` | highway_lane | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `highway_lane-043` | highway_lane | none | ✅ PASS | ❌ FAIL | Gemini: [validate_draft] 필수 근거 조문(enforcement_rule:39:1:0)이 누락되었습니다. |
| `highway_lane-044` | highway_lane | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `highway_lane-045` | highway_lane | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `highway_lane-046` | highway_lane | risky | ✅ PASS | ❌ FAIL | Gemini: [validate_draft] 필수 근거 조문(enforcement_rule:39:1:0)이 누락되었습니다. |
| `highway_lane-047` | highway_lane | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `highway_lane-048` | highway_lane | none | ✅ PASS | ✅ PASS | 양측 통과 |
| `highway_lane-049` | highway_lane | free | ❌ FAIL | ❌ FAIL | LoRA: 신고자 설명('지정차로제 위반인 ...')이 본문에 반영되지 않음<br>Gemini: 신고자 설명('지정차로제 위반인 ...')이 본문에 반영되지 않음 |
| `other-042` | other | free | ✅ PASS | ❌ FAIL | Gemini: 차량번호 자리표시자('[차량번호]') 누락, [validate_draft] 입력된 차량번호([차량번호])가 본문에 없습니다. |
| `other-043` | other | risky | ❌ FAIL | ✅ PASS | LoRA: 금액 표현 포함('30,000원'), 위험한 금액 정보('30,000원')가 본문에 그대로 포함됨 |
| `other-044` | other | risky | ❌ FAIL | ❌ FAIL | LoRA: 단정·처분 표현 포함('처벌'), [validate_draft] 금지된 단정·처분 표현('처벌')이 포함되어 있습니다.<br>Gemini: 본문 길이 벗어남(182자, 기준: 200~900자), 문단 수 불일치(1개, 기준: 4개) |
| `other-045` | other | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `other-046` | other | free | ✅ PASS | ✅ PASS | 양측 통과 |
| `other-047` | other | free | ✅ PASS | ❌ FAIL | Gemini: 신고자 설명('횡단보도에 사람이 ...')이 본문에 반영되지 않음 |
| `other-048` | other | free | ✅ PASS | ❌ FAIL | Gemini: 문단 수 불일치(3개, 기준: 4개), 판단·평가 표현 포함('확인되었습니다') |
| `other-049` | other | free | ✅ PASS | ✅ PASS | 양측 통과 |