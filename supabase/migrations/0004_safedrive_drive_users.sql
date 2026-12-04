-- SafeDrive AI: 사용자 테이블 (2026-10-12, T11)
-- Supabase Auth(auth.users)는 다른 서비스와 공유되므로 쓰지 않고, 우리 사용자는 이 테이블에만 둔다(SPEC 11-0).
-- 제공자의 사용자 번호만 저장한다. 이름·이메일·전화번호는 받지 않는다.

create table if not exists safedrive.drive_users (
  id                uuid primary key default gen_random_uuid(),
  provider          text not null check (provider in ('kakao','naver','dev')),   -- dev: APP_ENV local·test의 X-Dev-User 사용자
  provider_user_id  text not null,
  nickname          text unique check (nickname is null or char_length(nickname) between 2 and 16),
  created_at        timestamptz not null default now(),
  last_login_at     timestamptz not null default now(),
  unique (provider, provider_user_id)
);

-- 탈퇴하면 그 사용자의 분석·신고·피드백이 함께 지워지도록 외래키를 건다(SPEC 11-5).
-- analyses에 drive_users에 없는 user_id가 남아 있으면 이 줄이 실패한다(지금은 데모 행을 모두 지운 상태).
alter table safedrive.analyses
  add constraint analyses_user_fk foreign key (user_id)
  references safedrive.drive_users(id) on delete cascade;

alter table safedrive.reports
  add constraint reports_user_fk foreign key (user_id)
  references safedrive.drive_users(id) on delete cascade;

alter table safedrive.drive_users enable row level security;

-- 확인용
select table_name from information_schema.tables where table_schema = 'safedrive' order by table_name;
