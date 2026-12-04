#!/usr/bin/env python3
"""검색 품질 점검 스크립트: 복합 위반 대표 설명 10개에 대해 상위 5개 법령 청크를 검색하고

결과를 docs/test/multi_retrieval_check_20261022.md 표로 기록합니다.
(주의: 정답 판정이나 정확도%를 임의로 부여하지 않고, 검색된 실제 청크 목록만 기록)
"""

import sys
import re
from pathlib import Path

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.retrieve import hybrid_search
from app.services.draft import format_citation

SAMPLE_QUERIES = [
    "터널 안에서 실선을 넘어 앞차를 추월하고 방향지시등도 켜지 않았어요",
    "적색 신호인데 멈추지 않고 그대로 교차로를 통과해서 신호를 위반했습니다",
    "골목길에서 역주행으로 들어와서 마주 오던 보행자를 칠 뻔했습니다",
    "고속도로 1차로에서 제한속도 이하로 계속 정속 주행하면서 뒤차 주행을 방해했습니다",
    "어린이보호구역에서 규정 속도를 크게 초과하여 과속으로 질주했습니다",
    "횡단보도를 건너는 보행자가 있는데 일시정지하지 않고 그대로 우회전하여 지나갔습니다",
    "야간에 전조등과 미등을 모두 끈 스텔스 상태로 어두운 도로를 위험하게 운전했습니다",
    "중앙선을 침범하여 불법 유턴을 한 뒤 바로 다른 골목으로 급하게 끼어들었습니다",
    "소화전 바로 앞 주정차 금지 구역에 차를 세워두고 비상등만 켠 채 자리를 비웠습니다",
    "운전 중에 스마트폰으로 영상을 시청하면서 차선을 계속 밟고 비틀거리며 주행했습니다",
]


def run_multi_retrieval_check() -> None:
    results_md = []
    results_md.append("# 복합 위반 법령 검색 품질 점검 결과 (2026-10-22)\n")
    results_md.append("본 문서는 `report_mode == 'multi'` 환경에서 사용자가 입력한 대표 설명 10개를 대상으로 하이브리드 검색(BM25 + Dense RRF)을 수행했을 때 검색된 상위 5개 청크 목록을 기록한 결과 표입니다.\n")
    results_md.append("> [!NOTE]\n> 정답 판정 및 정확도(%)는 인위적으로 산출하지 않으며, 실제 법령 DB(1,001행)에서 추출된 상위 5개 조문 정보를 그대로 기록합니다.\n\n")

    for idx, query in enumerate(SAMPLE_QUERIES, start=1):
        print(f"[{idx}/10] Query: {query}")
        chunks = hybrid_search(query, top_k=5, candidates=15)

        results_md.append(f"### 질의 {idx}. \"{query}\"\n")
        results_md.append("| 순위 | 청크 ID | 조문 인용 표기 | 조문 내용 발췌 |")
        results_md.append("|:---:|:---|:---|:---|")

        if not chunks:
            results_md.append("| - | (검색 결과 없음) | - | - |")
        else:
            for rank, c in enumerate(chunks, start=1):
                cid = c.get("chunk_id", "")
                cit = format_citation(cid)
                content = c.get("content", "").replace("\n", " ").strip()

                # content에서 앞 대괄호 헤더 정리
                m = re.match(r"^\[(.*?)\]\s*(.*)", content)
                if m:
                    heading, body_part = m.group(1), m.group(2)
                    cit_display = f"{cit} ({heading})" if cit not in heading else heading
                    content_snippet = body_part[:70] + "..." if len(body_part) > 70 else body_part
                else:
                    cit_display = cit
                    content_snippet = content[:70] + "..." if len(content) > 70 else content

                # escape markdown pipe
                cit_display = cit_display.replace("|", "/")
                content_snippet = content_snippet.replace("|", "/")
                results_md.append(f"| {rank} | `{cid}` | {cit_display} | {content_snippet} |")

        results_md.append("\n")

    out_file = Path(__file__).resolve().parent.parent / "docs" / "test" / "multi_retrieval_check_20261022.md"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(results_md), encoding="utf-8")
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    run_multi_retrieval_check()
