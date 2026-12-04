-- SafeDrive AI: 범위 밖 위반 유형 지원을 위한 analyses.violation_type 제약조건 변경 (2026-10-15, T15-A)
-- SPEC 14-6-1: lane_change, center_line 외에 turn_signal, night_lights, highway_lane, other 4개 유형 추가

alter table safedrive.analyses
  drop constraint if exists analyses_violation_type_check;

alter table safedrive.analyses
  add constraint analyses_violation_type_check
  check (violation_type in (
    'lane_change',
    'center_line',
    'turn_signal',
    'night_lights',
    'highway_lane',
    'other'
  ));
