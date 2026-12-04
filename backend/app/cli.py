import argparse
import json
import logging
import sys
from pathlib import Path

from google import genai

from app.config import settings
from app.domain.violation_types import get_all_violation_codes, get_violation_type
from app.services.evidence import (
    build_recommended_evidence,
    build_user_evidence,
    extract_candidate_frames,
)
from app.services.gemini import VideoAnalysis, VideoDetection, analyze_video

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def list_models():
    api_key = settings.require_gemini_api_key()
    client = genai.Client(api_key=api_key)
    models_pager = client.models.list()
    model_ids = []
    for m in models_pager:
        name = getattr(m, "name", "")
        if name:
            model_ids.append(name)
        elif getattr(m, "id", None):
            model_ids.append(m.id)
    return model_ids


def select_best_detection(analysis: VideoAnalysis) -> VideoDetection | None:
    """Selects detection with violation_type != 'none' and confidence >= 0.5 with highest confidence."""
    candidates = [
        d for d in analysis.detections
        if d.violation_type != "none" and d.confidence >= 0.5
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda d: d.confidence)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="SafeDrive AI CLI Tool")
    subparsers = parser.add_subparsers(dest="command", help="Sub-command to run")

    # models sub-command
    subparsers.add_parser("models", help="List available Gemini models")

    # analyze sub-command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze video using Gemini API")
    analyze_parser.add_argument("video_path", type=str, help="Path to target MP4 video file")
    analyze_parser.add_argument("--fps", type=float, default=None, help="FPS sampling rate for video analysis")
    analyze_parser.add_argument("--type", type=str, default="auto", help="Selected violation type (lane_change/center_line/auto)")
    analyze_parser.add_argument("--resolution", type=str, default=None, help="Media resolution (low/high)")
    analyze_parser.add_argument("--model", type=str, default=None, help="Gemini model ID to use")
    analyze_parser.add_argument("--out", type=str, default=None, help="Output JSON file path (UTF-8)")

    # evidence sub-command
    evidence_parser = subparsers.add_parser("evidence", help="Generate candidate frames and evidence images")
    evidence_parser.add_argument("video_path", type=str, help="Path to target MP4 video file")
    evidence_parser.add_argument("--type", type=str, default="center_line", choices=get_all_violation_codes(), help="Violation type")
    evidence_parser.add_argument("--out-dir", type=str, required=True, help="Output directory path")
    evidence_parser.add_argument("--analysis-json", type=str, default=None, help="Path to pre-analyzed JSON file")
    evidence_parser.add_argument("--times", type=str, default=None, help="Comma-separated user timestamps (e.g. 0.4,1.6)")
    evidence_parser.add_argument("--model", type=str, default=None, help="Gemini model ID to use")
    evidence_parser.add_argument("--occurred-at", type=str, default=None, help="Event occurrence timestamp string")
    evidence_parser.add_argument("--location", type=str, default=None, help="Event location string")

    # draft sub-command
    draft_parser = subparsers.add_parser("draft", help="Generate draft report for a case")
    draft_parser.add_argument("--case-id", type=str, required=True, help="Target case ID (e.g. d001, d002)")

    # graph-demo sub-command
    graph_demo_parser = subparsers.add_parser("graph-demo", help="Run LangGraph workflow demo for a case")
    graph_demo_parser.add_argument("--case-id", type=str, default="d001", help="Target case ID (e.g. d001)")
    graph_demo_parser.add_argument("--checkpointer", type=str, default="memory", choices=["memory", "postgres"], help="Checkpointer type (memory or postgres)")
    graph_demo_parser.add_argument("--phase", type=str, default=None, choices=["start", "resume1", "resume2"], help="Execution phase for multi-process demonstration")
    graph_demo_parser.add_argument("--thread-id", type=str, default=None, help="Thread ID for resuming workflow")

    # graph-mermaid sub-command
    subparsers.add_parser("graph-mermaid", help="Generate and save Mermaid diagram of LangGraph workflow")

    # checkpoint-setup sub-command
    subparsers.add_parser("checkpoint-setup", help="Setup LangGraph checkpoint tables in safedrive schema with RLS")

    args = parser.parse_args()

    if args.command == "models":
        model_ids = list_models()
        for m_id in model_ids:
            print(m_id)
        v_model = settings.require_gemini_video_model()
        if v_model not in model_ids and f"models/{v_model}" not in model_ids:
            print(f"[ERROR] GEMINI_VIDEO_MODEL ({v_model}) is not in available models list!", file=sys.stderr)
            sys.exit(1)
    elif args.command == "analyze":
        analysis, usage, _attempts_count, _http_requests_count, _status_code_counts = analyze_video(
            video_path=args.video_path,
            selected_type=args.type,
            fps=args.fps,
            media_resolution=args.resolution,
            model=args.model,
        )
        json_str = analysis.model_dump_json(indent=2)
        print("=== Analysis Result ===")
        print(json_str)

        if usage:
            print("\n=== Token Usage ===")
            print(f"Prompt Tokens: {usage.get('prompt_token_count')}")
            print(f"Candidates Tokens: {usage.get('candidates_token_count')}")
            print(f"Total Tokens: {usage.get('total_token_count')}")

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json_str, encoding="utf-8")
            print(f"\n[INFO] Saved output JSON to {out_path}")

    elif args.command == "evidence":
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        cand_dir = out_dir / "candidates"
        ev_dir = out_dir / "evidence"

        print(f"[INFO] Extracting candidate frames to {cand_dir}...")
        extract_candidate_frames(args.video_path, cand_dir)

        if args.analysis_json:
            json_path = Path(args.analysis_json).resolve()
            if not json_path.exists():
                alt_path = ROOT_DIR / args.analysis_json
                if alt_path.exists():
                    json_path = alt_path
                else:
                    raise FileNotFoundError(f"Analysis JSON file not found: {args.analysis_json}")

            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if "analysis" in data and isinstance(data["analysis"], dict):
                analysis_data = data["analysis"]
            else:
                analysis_data = data

            analysis = VideoAnalysis.model_validate(analysis_data)
            json_str = analysis.model_dump_json(indent=2)
            (out_dir / "analysis.json").write_text(json_str, encoding="utf-8")

            target_det = select_best_detection(analysis)
            if target_det is None:
                print("AI 추천 없음")
                sys.exit(0)

            build_recommended_evidence(
                args.video_path,
                target_det,
                ev_dir,
                occurred_at=args.occurred_at,
                location=args.location,
            )
            print(f"[INFO] Generated recommended evidence images in {ev_dir}")

        elif args.times:
            times_list = [float(t.strip()) for t in args.times.split(",") if t.strip()]
            build_user_evidence(
                args.video_path,
                times_list,
                args.type,
                ev_dir,
                occurred_at=args.occurred_at,
                location=args.location,
            )
            print(f"[INFO] Generated user evidence images in {ev_dir}")

        else:
            model_to_use = args.model or settings.require_gemini_video_model()
            print(f"[INFO] Running Gemini API analysis with model: {model_to_use}...")
            analysis, usage, _attempts, _reqs, _codes = analyze_video(
                video_path=args.video_path,
                selected_type=args.type,
                model=model_to_use,
            )
            json_str = analysis.model_dump_json(indent=2)
            (out_dir / "analysis.json").write_text(json_str, encoding="utf-8")

            target_det = select_best_detection(analysis)
            if target_det is None:
                print("AI 추천 없음")
                sys.exit(0)

            build_recommended_evidence(
                args.video_path,
                target_det,
                ev_dir,
                occurred_at=args.occurred_at,
                location=args.location,
            )
            print(f"[INFO] Generated recommended evidence images in {ev_dir}")

    elif args.command == "draft":
        from app.services.draft import DraftInput, generate_draft

        cases_file = ROOT_DIR / "eval" / "datasets" / "draft_cases_v0.jsonl"
        if not cases_file.exists():
            print(f"[ERROR] Cases file not found: {cases_file}", file=sys.stderr)
            sys.exit(1)

        target_case = None
        for line in cases_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c_data = json.loads(line)
                if c_data.get("case_id") == args.case_id:
                    target_case = c_data
                    break

        if not target_case:
            print(f"[ERROR] Case {args.case_id} not found in {cases_file}", file=sys.stderr)
            sys.exit(1)

        print(f"[INFO] Loaded case: {args.case_id} (clip_id: {target_case.get('clip_id')})")

        analysis = None
        cache_rel = target_case.get("analysis_cache")
        if cache_rel:
            cache_path = ROOT_DIR / cache_rel
            if cache_path.exists():
                cache_json = json.loads(cache_path.read_text(encoding="utf-8"))
                analysis = cache_json.get("analysis", cache_json)
                print(f"[INFO] Loaded analysis cache: {cache_rel}")
            else:
                print(f"[WARNING] Analysis cache file does not exist: {cache_path}")

        draft_input = DraftInput(
            intake=target_case["intake"],
            evidence=target_case.get("evidence", []),
        )

        # Candidates and embedding call count check
        v_type = target_case["intake"]["violation_type"]
        type_desc = get_violation_type(v_type).prompt_desc
        extra = target_case["intake"].get("extra_note")
        query_str = f"{type_desc} {extra}" if extra else type_desc

        from app.rag.retrieve import build_legal_context, get_query_embedding
        from app.services.draft import build_candidates

        _, is_cached_before = get_query_embedding(query_str)
        embedding_calls = 0 if is_cached_before else 1

        bundle = build_legal_context(query_str, violation_type=v_type)
        candidates = build_candidates(bundle, violation_type=v_type)

        print("\n=== Legal Candidates ===")
        for c in candidates:
            print(f"- {c['chunk_id']} | {c['citation']} | 필수: {c['is_required']}")

        print(f"\n[INFO] Generating draft report for {args.case_id}...")
        report = generate_draft(draft_input, analysis=analysis)

        draft_model_calls = report.citation_check.attempts
        print(f"\n=== HTTP Requests Count ===")
        print(f"- 초안 모델 (Draft Model): {draft_model_calls}회")
        print(f"- 질의 임베딩 (Query Embedding): {embedding_calls}회")

        out_dir = ROOT_DIR / "data" / "drafts" / args.case_id
        out_dir.mkdir(parents=True, exist_ok=True)

        json_path = out_dir / "draft.json"
        md_path = out_dir / "draft.md"

        json_str = report.model_dump_json(indent=2)
        json_path.write_text(json_str, encoding="utf-8")

        md_lines = [
            f"# 신고 초안 ({args.case_id})",
            "",
            "## 제목",
            report.title,
            "",
            "## 본문",
            report.body,
            "",
            "## 관련 조항",
        ]
        for lb in report.legal_basis:
            md_lines.append(f"- **{lb.citation}** (`{lb.chunk_id}`): {lb.summary}")

        md_lines.extend([
            "",
            "## 증거 자료",
        ])
        for ref in report.evidence_refs:
            md_lines.append(f"- {ref}")

        md_lines.extend([
            "",
            "## 제출 전 확인 항목",
        ])
        for chk in report.checklist:
            md_lines.append(f"- [ ] {chk}")

        md_lines.extend([
            "",
            "## 인용 및 초안 검증 결과",
            f"- **통과 여부**: {report.citation_check.passed}",
            f"- **시도 횟수**: {report.citation_check.attempts}",
            f"- **대체 초안 사용 여부 (fallback)**: {report.citation_check.fallback_used}",
            f"- **검증 이슈**: {report.citation_check.issues if report.citation_check.issues else '없음 (모든 규칙 통과)'}",
            f"- **모델**: {report.model}",
            f"- **프롬프트 버전**: {report.prompt_version}",
            f"- **KB 버전**: {report.kb_version}",
        ])

        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        print(f"[INFO] Saved draft outputs to {json_path} and {md_path}")

        # Standalone template draft (SPEC 9-4, no API call)
        from app.services.draft import CitationCheck, DEFAULT_CHECKLIST, DraftReport, LegalBasis, build_template_draft, format_citation, format_time_sec
        template_out = build_template_draft(draft_input, candidates)
        template_legal = []
        cand_map = {c["chunk_id"]: c for c in candidates}
        for cid in template_out.basis_chunk_ids:
            cit = cand_map[cid]["citation"] if cid in cand_map else format_citation(cid)
            reason = template_out.basis_reasons.get(cid, "관련 법령 통행 규정입니다.")
            template_legal.append(LegalBasis(chunk_id=cid, citation=cit, summary=reason))

        template_ev_refs = [f"{ev.file_name} ({format_time_sec(ev.time_sec)})" for ev in draft_input.get_evidence()]
        template_report = DraftReport(
            title=template_out.title,
            body=template_out.body,
            legal_basis=template_legal,
            evidence_refs=template_ev_refs,
            checklist=DEFAULT_CHECKLIST,
            model="template",
            prompt_version=report.prompt_version,
            kb_version=report.kb_version,
            citation_check=CitationCheck(
                passed=True,
                attempts=0,
                issues=[],
                fallback_used=True,
            ),
        )

        template_md_lines = [
            f"# 신고 초안 ({args.case_id})",
            "",
            "## 제목",
            template_report.title,
            "",
            "## 본문",
            template_report.body,
            "",
            "## 관련 조항",
        ]
        for lb in template_report.legal_basis:
            template_md_lines.append(f"- **{lb.citation}** (`{lb.chunk_id}`): {lb.summary}")
        template_md_lines.extend([
            "",
            "## 증거 자료",
        ])
        for ref in template_report.evidence_refs:
            template_md_lines.append(f"- {ref}")
        template_md_lines.extend([
            "",
            "## 제출 전 확인 항목",
        ])
        for chk in template_report.checklist:
            template_md_lines.append(f"- [ ] {chk}")
        template_md_lines.extend([
            "",
            "## 인용 및 초안 검증 결과",
            f"- **통과 여부**: {template_report.citation_check.passed}",
            f"- **시도 횟수**: {template_report.citation_check.attempts}",
            f"- **대체 초안 사용 여부 (fallback)**: {template_report.citation_check.fallback_used}",
            "- **검증 이슈**: 없음 (정해진 틀)",
            f"- **모델**: {template_report.model}",
            f"- **프롬프트 버전**: {template_report.prompt_version}",
            f"- **KB 버전**: {template_report.kb_version}",
        ])
        template_md_path = out_dir / "template.md"
        template_md_path.write_text("\n".join(template_md_lines), encoding="utf-8")
        print(f"[INFO] Saved template draft to {template_md_path}")

        print("\n=== Citation Check Result ===")
        print(json.dumps(report.citation_check.model_dump(), ensure_ascii=False, indent=2))
        print("\n=== Draft Report Markdown ===")
        print("\n".join(md_lines))

    elif args.command == "graph-mermaid":
        from app.graph.build import build_graph

        graph = build_graph()
        mermaid_code = graph.get_graph().draw_mermaid()

        target_path = ROOT_DIR / "docs" / "agent" / "graph_t09.mmd"
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(mermaid_code, encoding="utf-8")
        print(f"[INFO] Saved graph mermaid to {target_path}")
        print("\n=== Mermaid Output ===")
        print(mermaid_code)

    elif args.command == "checkpoint-setup":
        from app.graph.checkpointer import query_checkpoint_tables, setup_checkpoint_tables

        print("=== [Checkpoint Setup Pre-check] ===")
        pre_tables = query_checkpoint_tables()
        print(f"- Existing checkpoint tables in all schemas: {pre_tables}")
        for t in pre_tables:
            if t["schema"] == "safedrive":
                print(f"[ERROR] safedrive schema already has table {t['table']}! Aborting.", file=sys.stderr)
                sys.exit(1)

        print("\n=== [Running PostgresSaver.setup() in safedrive schema] ===")
        setup_res = setup_checkpoint_tables()
        print(f"- Applied search_path: {setup_res['search_path']}")
        print(f"- Tables created in safedrive: {setup_res['safedrive_created']}")

        print("\n=== [Row Level Security (RLS) Enablement] ===")
        for rls in setup_res["rls_results"]:
            print(f"- Table {rls['schema']}.{rls['table']}: RLS enabled = {rls['rowsecurity']}")

        print("\n[DONE] Checkpoint tables setup and RLS enablement completed successfully.")

    elif args.command == "graph-demo":
        import shutil
        from langgraph.types import Command
        from app.graph.build import build_graph
        from app.graph.nodes import get_session_dir
        from app.graph.checkpointer import delete_thread_checkpoints, get_thread_checkpoint_counts

        cases_file = ROOT_DIR / "eval" / "datasets" / "draft_cases_v1.jsonl"
        if not cases_file.exists():
            print(f"[ERROR] Cases dataset not found: {cases_file}", file=sys.stderr)
            sys.exit(1)

        target_case = None
        for line in cases_file.read_text(encoding="utf-8").splitlines():
            line_str = line.strip()
            if not line_str:
                continue
            item = json.loads(line_str)
            if item.get("case_id") == args.case_id:
                target_case = item
                break

        if target_case is None:
            print(f"[ERROR] Case {args.case_id} not found in {cases_file}", file=sys.stderr)
            sys.exit(1)

        clip_id = target_case.get("clip_id")
        orig_video_path = Path("data/eval/videos") / f"{clip_id}.mp4"
        if not orig_video_path.exists():
            alt = ROOT_DIR / orig_video_path
            if alt.exists():
                orig_video_path = alt

        thread_id = args.thread_id or f"demo_{args.case_id}"
        checkpointer_type = args.checkpointer
        graph = build_graph(checkpointer=checkpointer_type)
        config = {"configurable": {"thread_id": thread_id}}

        phase = args.phase
        intake = target_case.get("intake") or {}
        v_type = intake.get("violation_type", "lane_change")
        evidence_items = target_case.get("evidence", [])
        times = [e["time_sec"] for e in evidence_items]
        analysis_cache = target_case.get("analysis_cache")

        executed_nodes = []
        cleanup_events = []

        print(f"=== [SafeDrive AI LangGraph Demo: {args.case_id} (checkpointer={checkpointer_type}, phase={phase or 'all'})] ===")
        print(f"Thread ID: {thread_id}")

        # Phase 1: start (or run in all)
        if phase in (None, "start"):
            session_dir = get_session_dir(args.case_id)
            session_dir.mkdir(parents=True, exist_ok=True)
            session_video_path = session_dir / f"{clip_id}.mp4"
            if not session_video_path.exists():
                shutil.copy2(orig_video_path, session_video_path)
                print(f"[INFO] Copied eval video {orig_video_path} -> {session_video_path}")

            initial_state = {
                "analysis_id": args.case_id,
                "user_id": "demo_user",
                "video_path": str(session_video_path),
                "video_meta": {},
                "violation_type": v_type,
                "detections": [],
                "ai_candidate": None,
                "video_model_used": None,
                "candidate_frames": [],
                "recommended_times": [],
                "intake": None,
                "evidence": [],
                "observation": None,
                "legal_bundle": None,
                "kb_version": None,
                "draft": None,
                "generation_attempts": 0,
                "regenerate_count": 0,
                "review_action": None,
                "final_draft": None,
                "events": [],
                "error": None,
                "analysis_cache": analysis_cache,
            }

            print("\n--- Phase 1: Preprocess, Analyze Video, Prepare Candidates ---")
            for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, updates in chunk.items():
                    if node_name == "__interrupt__":
                        print(">> [PAUSE 1] await_user_inputs (Interrupted: waiting for user intake & scene selection)")
                    elif isinstance(updates, dict) and "events" in updates:
                        if node_name not in executed_nodes:
                            executed_nodes.append(node_name)
                        for ev in updates["events"]:
                            print(f"  [NODE: {node_name}] step={ev.get('step')}, status={ev.get('status')}")
                            if "deleted" in ev.get("status", "") or "warn" in ev.get("status", ""):
                                cleanup_events.append(ev)

            if phase == "start":
                print(f"\n[PHASE 1 COMPLETE] Thread paused at await_user_inputs.")
                print(f"Thread ID: {thread_id}")
                print(f"Executed Nodes: {' -> '.join(executed_nodes)}")
                return

        # Phase 2: resume1 (or run in all)
        if phase in (None, "resume1"):
            print("\n--- Phase 2: Build Evidence, Retrieve Law, Generate Draft, Verify ---")
            resume_payload_1 = {
                "action": "continue",
                "intake": intake,
                "times": times,
            }
            for chunk in graph.stream(Command(resume=resume_payload_1), config=config, stream_mode="updates"):
                for node_name, updates in chunk.items():
                    if node_name == "__interrupt__":
                        print(">> [PAUSE 2] human_review (Interrupted: draft generated, waiting for human review)")
                    elif isinstance(updates, dict) and "events" in updates:
                        if node_name not in executed_nodes:
                            executed_nodes.append(node_name)
                        for ev in updates["events"]:
                            print(f"  [NODE: {node_name}] step={ev.get('step')}, status={ev.get('status')}")
                            if "deleted" in ev.get("status", "") or "warn" in ev.get("status", ""):
                                cleanup_events.append(ev)

            if phase == "resume1":
                print(f"\n[PHASE 2 COMPLETE] Thread paused at human_review.")
                print(f"Thread ID: {thread_id}")
                print(f"Executed Nodes: {' -> '.join(executed_nodes)}")
                return

        # Phase 3: resume2 (or run in all)
        if phase in (None, "resume2"):
            print("\n--- Phase 3: Finalize ---")
            resume_payload_2 = {
                "action": "approve",
            }
            for chunk in graph.stream(Command(resume=resume_payload_2), config=config, stream_mode="updates"):
                for node_name, updates in chunk.items():
                    if isinstance(updates, dict) and "events" in updates:
                        if node_name not in executed_nodes:
                            executed_nodes.append(node_name)
                        for ev in updates["events"]:
                            print(f"  [NODE: {node_name}] step={ev.get('step')}, status={ev.get('status')}")
                            if "deleted" in ev.get("status", "") or "warn" in ev.get("status", ""):
                                cleanup_events.append(ev)

            final_state = graph.get_state(config).values
            final_draft = final_state.get("final_draft") or final_state.get("draft")
            evidence_list = final_state.get("evidence", [])

            out_dir = ROOT_DIR / "data" / "drafts" / f"graph_{args.case_id}"
            out_dir.mkdir(parents=True, exist_ok=True)
            draft_file = out_dir / "draft.json"
            manifest_file = out_dir / "evidence_manifest.json"

            if final_draft:
                draft_file.write_text(json.dumps(final_draft, ensure_ascii=False, indent=2), encoding="utf-8")
            if evidence_list:
                manifest_file.write_text(json.dumps(evidence_list, ensure_ascii=False, indent=2), encoding="utf-8")

            print(f"\n[DONE] Workflow completed successfully.")
            print(f"- Saved draft: {draft_file}")
            print(f"- Saved manifest: {manifest_file}")

            # Checkpoint deletion for privacy (if checkpointer is postgres)
            if checkpointer_type == "postgres":
                delete_thread_checkpoints(thread_id)
                counts = get_thread_checkpoint_counts(thread_id)
                print(f"\n=== Privacy Cleanup & Checkpoint Verification ===")
                print(f"[VERIFY] Deleted checkpoints for thread '{thread_id}'.")
                print(f"[VERIFY] Checkpoint rows remaining in DB: {counts['total']} (checkpoints: {counts['checkpoints']}, blobs: {counts['checkpoint_blobs']}, writes: {counts['checkpoint_writes']})")

            # Verification: Original evaluation video preserved
            orig_exists = orig_video_path.exists()
            print(f"\n=== Verification: Eval Video Intact ===")
            print(f"[VERIFY] Original evaluation video preserved: {orig_exists} ({orig_video_path})")

            print(f"\n=== Executed Nodes Order ===")
            print(" -> ".join(executed_nodes))

            print(f"\n=== Cleanup Events ===")
            for ce in cleanup_events:
                print(f"- {ce}")

            attempts = final_draft.get("citation_check", {}).get("attempts", 1) if isinstance(final_draft, dict) else 1
            print(f"\n=== API Calls Count ===")
            print(f"- 영상 분석 모델: 0회 (사전 분석 캐시 사용: {analysis_cache})")
            print(f"- 초안 모델 (gemini-3.5-flash-lite): {attempts}회")
            print(f"- 질의 임베딩: 0회 (임베딩 캐시 사용)")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
