# law_queries_v3 (2026-11-14, 100개)

- 작성: Claude. 검색 결과를 보기 **전에** 법령 원문(`data/law/chunks/law_chunks.jsonl`)의 조·항·호 내용을 읽고 정답 청크 id를 정했다. 검색 실험 결과를 보고 질의나 정답을 고치지 않는다(읽기 전용).
- 생성 스크립트: `eval/datasets/make_law_queries_v3.py` (정답 id가 실제 청크에 있는지, v1·v2와 질의 문장이 겹치지 않는지 검사한다).
- 형식은 v2와 같다: `qid, query, violation_type, category, gold[]`. 추가 필드 `style`.
- 정답 개수: 1개 88, 2개 10, 3개 2. 정답이 여러 개인 질의는 "그중 하나라도" 상위 k에 있으면 hit.
- 분류(18): penalty 10, parking 9, overtaking 8, pedestrian 7, driver_duty 7, lane_change 6, center_line 6, distance 6, definition 6, signal 5, intersection 5, school_zone 4, reckless 4, drunk_license 4, highway 4, hard 4, accident 3, railroad 2.
- 문체(style): formal 34(조문 표현을 많이 닮음), colloquial 28(신고자 구어), situation 21(상황 서술), keyword 17(키워드형).
- 의도: v1·v2(40개)는 진로변경·중앙선 위주였다. v3는 도로교통법 전체와 시행령 별표 8(범칙금)을 폭넓게 덮어, 청킹·임베딩 비교가 두 유형에만 맞춰지는 것을 막는다.

## 한계 (결과 해석 때 반드시 언급)
1. 작성자가 한 명(Claude)이고 v1·v2도 같은 작성자다. 질의 문체가 비슷할 수 있다.
2. `formal` 질의는 조문 어휘를 닮아 쉽게 맞는다. 성능은 style별로 나눠서 보고한다.
3. 정답은 "그 조문이 질의에 답한다"는 판단이다. 같은 내용이 다른 조문에도 있으면(예: 156조와 157조의 같은 벌칙 문구) 놓칠 수 있어 일부는 정답을 2개로 넓혔다.
4. v3_017(황색 신호)은 신호 의무 조항(제5조 제1항)을 정답으로 뒀지만 황색 신호의 구체 규정은 범위 밖 법령(시행규칙)에 있다. 이 질의의 hit는 참고만 한다.
5. 100개로도 분류별 표본은 2~10개라 분류별 차이는 통계적으로 약하다.
- 파일 MD5: 2a8706401fb39b7d5654761b34f2929d
