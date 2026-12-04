-- SafeDrive AI: 분석·신고 기록 테이블 (2026-10-12, T10)
-- 기존 Supabase 프로젝트를 함께 쓰므로 전용 스키마 safedrive 안에만 만든다. public과 기존 테이블은 건드리지 않는다.
-- 영상·사진은 저장하지 않는다(SPEC 12). 문진 답 중 차량번호는 확정 초안(reports.final) 안에만 남는다.

create table if not exists safedrive.analyses (
  id               uuid primary key default gen_random_uuid(),
  user_id          uuid not null,                  -- Supabase auth 사용자 id (T11에서 JWT로 확인)
  violation_type   text not null check (violation_type in ('lane_change','center_line')),
  status           text not null default 'queued'
                   check (status in ('queued','running','awaiting_inputs','drafting','awaiting_review',
                                     'completed','aborted','failed','expired')),
  occurred_at      timestamptz,                    -- 문진 2번
  address_road     text,                           -- 문진 3번
  address_jibun    text,
  place_name       text,
  location_lat     numeric check (location_lat between 33 and 39),
  location_lng     numeric check (location_lng between 124 and 132),
  video_meta       jsonb,                          -- 길이, 해상도, fps
  video_model_used text,                           -- 판정한 영상 모델(폴백 포함), 둘 다 실패면 null
  ai_candidate     jsonb,                          -- AI 추천 1건(구간, 차선, 확신도, 근거). 없으면 null
  regenerate_count int not null default 0 check (regenerate_count between 0 and 1),
  error_code       text,
  created_at       timestamptz not null default now(),
  updated_at       timestamptz not null default now()
);
create index if not exists analyses_user_created_idx on safedrive.analyses (user_id, created_at desc);

create table if not exists safedrive.reports (
  id             uuid primary key default gen_random_uuid(),
  analysis_id    uuid not null unique references safedrive.analyses(id) on delete cascade,
  user_id        uuid not null,
  draft          jsonb not null,                   -- 생성된 초안(DraftReport: 본문, 관련 조항, 검증 결과, 모델, 프롬프트 버전)
  final          jsonb not null,                   -- 사용자가 확정한 본문(수정했다면 수정본)
  edited         boolean not null default false,   -- 사용자가 직접 수정했는가
  kb_version     int,
  created_at     timestamptz not null default now()
);
create index if not exists reports_user_created_idx on safedrive.reports (user_id, created_at desc);

create table if not exists safedrive.feedback (
  id          uuid primary key default gen_random_uuid(),
  report_id   uuid not null references safedrive.reports(id) on delete cascade,
  rating      smallint check (rating between 1 and 5),
  comment     text check (char_length(comment) <= 500),
  created_at  timestamptz not null default now()
);

-- 백엔드 서버 연결로만 접근한다(프론트에서 직접 조회하지 않음). RLS를 켜고 정책은 만들지 않는다.
alter table safedrive.analyses enable row level security;
alter table safedrive.reports  enable row level security;
alter table safedrive.feedback enable row level security;
