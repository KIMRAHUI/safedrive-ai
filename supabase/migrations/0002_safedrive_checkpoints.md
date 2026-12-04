# 0002 LangGraph 체크포인트 테이블 (2026-10-12)

SQL 파일이 아니라 기록입니다. 테이블은 `langgraph-checkpoint-postgres==3.1.2`의 `PostgresSaver.setup()`이 만들었습니다(라이브러리 내부 마이그레이션). 같은 DB를 새로 만들 때는 아래 순서를 따릅니다.

## 만든 것
- 스키마: `safedrive` (다른 서비스와 같은 DB를 쓰므로 public에 만들지 않음)
- 테이블 4개: `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`
- RLS: 4개 모두 `ENABLE ROW LEVEL SECURITY`, 정책 없음(백엔드 서버 연결로만 접근). 0001의 law_chunks·kb_versions와 같은 방식.

## 재현 방법
1. 사전 확인: `select table_schema, table_name from information_schema.tables where table_name like 'checkpoint%';` 결과에 safedrive가 없어야 함.
2. `uv run --directory backend python -m app.cli checkpoint-setup`
   - 모든 연결에서 `search_path=safedrive`가 되도록 연결 옵션과 연결 콜백(`SET search_path = safedrive`)을 함께 씀(`backend/app/graph/checkpointer.py`). Supabase 세션 풀러에서도 적용됨을 `SHOW search_path`로 확인함.
   - 실행 전후 테이블 목록을 출력하고, 새 테이블이 safedrive에만 생겼는지 확인한 뒤 RLS를 켬.
3. 2026-10-12 실행 결과: 사전 확인 시 모든 스키마에 checkpoint* 테이블 없음 → 실행 후 safedrive에 4개, RLS 4개 모두 true. public 변화 없음(에이전트 보고 기준. Claude 작업 환경에서는 DB 호스트에 직접 접속할 수 없어 출력 원문으로 확인).

## 운영 규칙
- 체크포인트에는 문진 답(차량번호 등)이 들어 있다. 그래프가 끝나면 호출하는 쪽에서 `delete_thread(thread_id)`로 지운다(`app.graph.checkpointer.delete_thread_checkpoints`). 데모에서 삭제 후 남은 행 0 확인.
- 24시간 넘게 멈춰 있는 thread 정리는 T13 정리 작업에서 한다.
- 지우는 방법(되돌릴 때): `drop table safedrive.checkpoint_writes, safedrive.checkpoint_blobs, safedrive.checkpoints, safedrive.checkpoint_migrations;` (사용자 확인 후에만)
