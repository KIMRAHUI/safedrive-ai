import argparse
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.rag.ingest import fetch_laws


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Law data ingestion and chunking tool")
    subparsers = parser.add_subparsers(dest="command", help="Sub-command to run")

    subparsers.add_parser("fetch", help="Fetch raw law JSON files from Law API")
    subparsers.add_parser("chunk", help="Chunk raw law JSON files into JSONL")
    subparsers.add_parser("embed", help="Generate embeddings for law chunks using Gemini API")
    load_parser = subparsers.add_parser("load", help="Load law chunks and embeddings into PostgreSQL DB")
    load_parser.add_argument("--dry-run", action="store_true", help="Perform a dry run without modifying the database")

    args = parser.parse_args()

    if args.command == "fetch":
        print("[INFO] Fetching law data from Law API...")
        manifest = fetch_laws()
        print("[INFO] Successfully fetched laws! Manifest:")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.command == "chunk":
        from app.rag.chunker import chunk_laws
        print("[INFO] Chunking law data...")
        stats = chunk_laws()
        print("[INFO] Chunking complete! Stats:")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    elif args.command == "embed":
        from app.rag.embed import generate_embeddings
        print("[INFO] Generating embeddings for law chunks...")
        stats = generate_embeddings()
        print("[INFO] Embedding complete! Stats:")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    elif args.command == "load":
        from app.rag.load import load_kb_to_db
        print("[INFO] Loading law chunks and embeddings into DB...")
        stats = load_kb_to_db(dry_run=args.dry_run)
        print("[INFO] DB load complete! Stats:")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    import json
    main()
