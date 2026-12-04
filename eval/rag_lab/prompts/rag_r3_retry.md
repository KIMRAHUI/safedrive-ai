이전 답변에서 인용 검증(verify_citations)이 실패했습니다.
실패 사유: {failure_reason}

허용된 컨텍스트 chunk_id 목록: {allowed_chunk_ids}

반드시 아래 규칙을 지켜 JSON을 다시 생성하십시오:
1. 컨텍스트에 없는 내용은 절대 쓰지 마십시오.
2. `"citations"` 배열에는 반드시 위 [허용된 컨텍스트 chunk_id 목록]에 실제로 존재하는 `chunk_id`만 넣으십시오.
3. `"answer"` 본문에도 컨텍스트에 실제로 존재하는 조문 번호(제N조, 제M항, 제K호)만 언급하십시오.
4. 만약 허용된 컨텍스트만으로 질문에 답할 근거가 부족하다면 `"abstain": true`, `"citations": []`로 출력하십시오.
5. 마크다운 코드블록 없이 오직 아래 JSON 형식으로만 응답하십시오:
{"answer": "수정된 한국어 답변", "citations": ["허용된_chunk_id"], "abstain": false}
