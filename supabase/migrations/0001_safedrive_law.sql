-- SafeDrive AI: 법령 지식베이스 테이블 (2026-10-08)
-- 기존 Supabase 프로젝트를 함께 쓰므로 전용 스키마 safedrive 안에만 만든다.
-- public 스키마와 기존 테이블은 건드리지 않는다.

create extension if not exists vector with schema extensions;

create schema if not exists safedrive;

create table if not exists safedrive.kb_versions (
  version      int primary key,
  label        text,                               -- 예: kb_20261008
  created_at   timestamptz not null default now(),
  source_msts  jsonb,
  added        int,
  modified     int,
  removed      int,
  note         text
);

create table if not exists safedrive.law_chunks (
  id                 text primary key,             -- chunk_id + ':v' + kb_version, 예: road_traffic_act:14:5:0:v1
  chunk_id           text not null,                -- 예: road_traffic_act:14:5:0
  law_id             text not null,
  law_name           text not null,
  mst                text not null,
  article_no         text not null,                -- 가지번호 때문에 text ("46의3")
  paragraph_no       int,                          -- 항이 없으면 null
  item_no            text,                         -- 호가 없으면 null ("7의2" 가능)
  title              text,
  content            text not null,
  effective_date     date,
  promulgation_date  date,
  content_hash       text not null,
  kb_version         int not null references safedrive.kb_versions(version),
  is_current         boolean not null default true,
  embedding          vector(768)
);

create index if not exists law_chunks_embedding_hnsw
  on safedrive.law_chunks using hnsw (embedding vector_cosine_ops);

create unique index if not exists law_chunks_one_current
  on safedrive.law_chunks (chunk_id) where is_current;

-- 백엔드(직접 DB 연결)로만 접근한다. RLS를 켜고 정책은 두지 않는다.
alter table safedrive.kb_versions enable row level security;
alter table safedrive.law_chunks enable row level security;
