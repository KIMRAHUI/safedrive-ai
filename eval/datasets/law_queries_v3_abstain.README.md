# law_queries_v3_abstain (2026-11-14, 20개)

- 목적: RAG가 **근거가 없을 때 기권(abstain=true)하는지** 측정한다. 답이 범위 안 코퍼스(1,001청크)에 없는 질문만 담았다.
- 작성: Claude. 생성·검증 스크립트 `make_law_queries_v3_abstain.py`가 각 질의의 핵심 용어가 범위 안 청크에 몇 번 나오는지(`absent_term_evidence`)를 기록한다. 0이 아니면 이유(`note`)가 없으면 스크립트가 실패한다.
- 구성: other_law 14(다른 법률·민사·보험 소관), non_legal 3, insufficient_info 2(사실관계 없음), numeric_absent 1(벌점 점수표는 범위 밖).
- 형식: `qid, query, category, gold=[], expected_abstain=true, absent_term_evidence, note`
- MD5: 6a09c1d6b21040027c7763e5c0788314 (`eval/datasets/law_queries_v3_abstain.jsonl`)
- 지표: 기권 정확도 = 이 20건에서 abstain=true인 비율. 과잉 기권율 = 기존 v2·v3 140건에서 abstain=true인 비율(이미 측정: gemini 7.1%, groq 4.3%). 둘을 함께 보아야 한다(무조건 기권하면 정확도 100%지만 쓸모가 없다).
- 한계: 1) 작성자 1인. 2) 20건은 작아 비율의 신뢰구간이 넓다. 3) "코퍼스에 답이 없다"는 용어 빈도로 확인한 것이라 의미상 답이 숨어 있을 가능성을 완전히 배제하지 못한다(예: a_019). 4) 어느 질문이 범위 밖인지의 기준이 현재 KB 범위(도로교통법 + 시행령 93조·별표8 + 시행규칙 16조)에 묶여 있다. 범위를 넓히면 일부는 답변 가능해진다.
- 질의셋 원본이므로 실험 결과를 보고 고치지 않는다(바꾸면 새 버전으로 만든다).
