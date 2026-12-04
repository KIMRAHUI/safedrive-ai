"""Stage 1-A & 1-B: Corpus EDA and Query Set EDA script.

Generates:
- CSV data files in docs/experiments/rag_lab_20261114/data/
- PNG figures in docs/experiments/rag_lab_20261114/figures/
- Detailed summary JSON in docs/experiments/rag_lab_20261114/data/eda_summary.json
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag.citations import parse_article_citations
from app.rag.retrieve import tokenize
from app.rag.scope import is_in_kb_scope
from eval.rag_lab.chunking import (
    classify_chunk_unit,
    load_scoped_c0_chunks,
    split_header_and_body,
)

# Configure Korean font for Windows matplotlib
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

EXP_DIR = ROOT_DIR / "docs" / "experiments" / "rag_lab_20261114"
FIG_DIR = EXP_DIR / "figures"
DATA_DIR = EXP_DIR / "data"


def compute_percentiles(values: list[int | float]) -> dict[str, float]:
    """Computes count, mean, std, min, p5, p25, median, p75, p95, max."""
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    arr = np.array(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "min": round(float(np.min(arr)), 2),
        "p5": round(float(np.percentile(arr, 5)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def count_raw_skipped_units() -> dict[str, Any]:
    """Inspects data/law/raw/*.json using chunker.py rules to count deleted/non-article skipped entries."""
    from app.rag.chunker import _extract_item_raw_text, _normalize_list, clean_text

    raw_dir = ROOT_DIR / "data" / "law" / "raw"
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    skipped_by_law: dict[str, dict[str, int]] = {}
    total_non_article = 0
    total_deleted = 0

    items = manifest if isinstance(manifest, list) else manifest.get("laws", [])
    for item in items:
        law_id = item["law_id"]
        fpath = raw_dir / f"{law_id}.json"
        if not fpath.exists():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        units = _normalize_list(data.get("법령", {}).get("조문", {}).get("조문단위"))
        non_art = 0
        deleted = 0
        for unit in units:
            if str(unit.get("조문여부", "")).strip() != "조문":
                non_art += 1
                continue
            raw_article_no = str(unit.get("조문번호", "")).strip()
            branch_no = str(unit.get("조문가지번호", "")).strip()
            article_no = f"{raw_article_no}의{branch_no}" if (branch_no and branch_no != "0") else raw_article_no
            art_fmt = (
                f"제{article_no.split('의', 1)[0]}조의{article_no.split('의', 1)[1]}"
                if "의" in article_no
                else f"제{article_no}조"
            )
            title = str(unit.get("조문제목", "")).strip()
            article_header = f"{art_fmt}({title})" if title else art_fmt
            raw_article_content = str(unit.get("조문내용", "")).strip()
            raw_paras = _normalize_list(unit.get("항"))
            valid_paras = [p for p in raw_paras if str(p.get("항번호", "")).strip()]

            if valid_paras:
                for para in valid_paras:
                    p_num_str = str(para.get("항번호", "")).strip()
                    raw_para_text = str(para.get("항내용", "")).strip() or raw_article_content
                    ho_items = _normalize_list(para.get("호"))
                    cleaned_p_text, _ = clean_text(raw_para_text, article_header, p_num_str)
                    if cleaned_p_text in ("삭제", "삭제.") or cleaned_p_text.startswith("삭제 "):
                        deleted += 1
                        continue
                    if len(ho_items) >= 5:
                        for ho in ho_items:
                            raw_ho_num_str = str(ho.get("호번호", "")).strip()
                            raw_ho_text = _extract_item_raw_text(ho)
                            cleaned_ho_text, _ = clean_text(raw_ho_text, exact_prefix=raw_ho_num_str)
                            if cleaned_ho_text in ("삭제", "삭제.") or cleaned_ho_text.startswith("삭제 "):
                                deleted += 1
            else:
                if raw_paras and isinstance(raw_paras[0], dict) and "호" in raw_paras[0]:
                    ho_items = _normalize_list(raw_paras[0].get("호"))
                else:
                    ho_items = _normalize_list(unit.get("호"))
                cleaned_a_text, _ = clean_text(raw_article_content, article_header)
                if cleaned_a_text in ("삭제", "삭제.") or cleaned_a_text.startswith("삭제 "):
                    deleted += 1
                    continue
                if len(ho_items) >= 5:
                    for ho in ho_items:
                        raw_ho_num_str = str(ho.get("호번호", "")).strip()
                        raw_ho_text = _extract_item_raw_text(ho)
                        cleaned_ho_text, _ = clean_text(raw_ho_text, exact_prefix=raw_ho_num_str)
                        if cleaned_ho_text in ("삭제", "삭제.") or cleaned_ho_text.startswith("삭제 "):
                            deleted += 1

        skipped_by_law[law_id] = {"non_article": non_art, "deleted": deleted, "raw_units": len(units)}
        total_non_article += non_art
        total_deleted += deleted

    return {
        "by_law": skipped_by_law,
        "total_non_article": total_non_article,
        "total_deleted": total_deleted,
    }


def parse_article_main_number(art_no: str) -> int:
    """Extracts leading integer from article_no e.g. '46의3' -> 46, '별표8' -> 999."""
    m = re.match(r"^(\d+)", str(art_no).strip())
    return int(m.group(1)) if m else 999


def run_corpus_eda(all_chunks: list[dict[str, Any]], scoped_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Performs comprehensive Corpus EDA (Stage 1-A)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_skipped = count_raw_skipped_units()

    # 1. Counts by law and unit (all vs scoped)
    counts_table: list[dict[str, Any]] = []
    law_buckets = ["road_traffic_act", "enforcement_decree", "enforcement_decree:annex8", "enforcement_rule"]
    for lb in law_buckets:
        if lb == "enforcement_decree:annex8":
            sub_all = [c for c in all_chunks if c["law_id"] == "enforcement_decree" and c["article_no"] == "별표8"]
        elif lb == "enforcement_decree":
            sub_all = [c for c in all_chunks if c["law_id"] == "enforcement_decree" and c["article_no"] != "별표8"]
        else:
            sub_all = [c for c in all_chunks if c["law_id"] == lb]
        sub_scoped = [c for c in sub_all if is_in_kb_scope(c)]
        unit_all = collections.Counter(classify_chunk_unit(c) for c in sub_all)
        unit_scoped = collections.Counter(classify_chunk_unit(c) for c in sub_scoped)
        counts_table.append({
            "law_bucket": lb,
            "total_all": len(sub_all),
            "in_scope": len(sub_scoped),
            "excluded_out_of_scope": len(sub_all) - len(sub_scoped),
            "all_jo": unit_all.get("jo", 0),
            "all_hang": unit_all.get("hang", 0),
            "all_ho": unit_all.get("ho", 0),
            "all_annex8": unit_all.get("annex8", 0),
            "scoped_jo": unit_scoped.get("jo", 0),
            "scoped_hang": unit_scoped.get("hang", 0),
            "scoped_ho": unit_scoped.get("ho", 0),
            "scoped_annex8": unit_scoped.get("annex8", 0),
        })

    # 2. Enrich scoped chunks with char length, body length, header length, kiwi token count, digit count
    enriched_scoped: list[dict[str, Any]] = []
    for c in scoped_chunks:
        text = c["text"]
        header, body = split_header_and_body(text)
        tokens = tokenize(text)
        body_tokens = tokenize(body)
        unit = classify_chunk_unit(c)
        digits = sum(1 for ch in text if ch.isdigit())
        body_digits = sum(1 for ch in body if ch.isdigit())
        enriched_scoped.append({
            "chunk_id": c["chunk_id"],
            "law_id": c["law_id"],
            "article_no": c["article_no"],
            "paragraph_no": c["paragraph_no"],
            "item_no": c["item_no"],
            "title": c.get("title", ""),
            "unit": unit,
            "char_len": len(text),
            "header_len": len(header),
            "body_len": len(body),
            "header_ratio": round(len(header) / len(text), 4) if len(text) > 0 else 0.0,
            "kiwi_tokens": len(tokens),
            "body_kiwi_tokens": len(body_tokens),
            "digit_count": digits,
            "digit_ratio": round(digits / len(text), 4) if len(text) > 0 else 0.0,
            "body_digit_ratio": round(body_digits / len(body), 4) if len(body) > 0 else 0.0,
            "content_hash": c["content_hash"],
            "text": text,
            "header": header,
            "body": body,
        })

    # Write per-chunk CSV
    chunks_csv_path = DATA_DIR / "eda_corpus_chunks.csv"
    with open(chunks_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "chunk_id",
                "law_id",
                "article_no",
                "paragraph_no",
                "item_no",
                "title",
                "unit",
                "char_len",
                "header_len",
                "body_len",
                "header_ratio",
                "kiwi_tokens",
                "body_kiwi_tokens",
                "digit_count",
                "digit_ratio",
                "body_digit_ratio",
            ],
        )
        writer.writeheader()
        for row in enriched_scoped:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    # Compute length & token distributions
    all_char_lens = [len(c["text"]) for c in all_chunks]
    all_token_lens = [len(tokenize(c["text"])) for c in all_chunks]

    dist_rows: list[dict[str, Any]] = []

    def add_dist_row(group_name: str, metric_name: str, vals: list[int | float]) -> None:
        stats = compute_percentiles(vals)
        dist_rows.append({"group": group_name, "metric": metric_name, **stats})

    add_dist_row("all_chunks (n=2088)", "char_len", all_char_lens)
    add_dist_row("all_chunks (n=2088)", "kiwi_tokens", all_token_lens)
    add_dist_row("scoped_all (n=1001)", "char_len", [r["char_len"] for r in enriched_scoped])
    add_dist_row("scoped_all (n=1001)", "body_len", [r["body_len"] for r in enriched_scoped])
    add_dist_row("scoped_all (n=1001)", "header_len", [r["header_len"] for r in enriched_scoped])
    add_dist_row("scoped_all (n=1001)", "kiwi_tokens", [r["kiwi_tokens"] for r in enriched_scoped])

    for u in ("jo", "hang", "ho", "annex8"):
        sub = [r for r in enriched_scoped if r["unit"] == u]
        add_dist_row(f"scoped_unit:{u} (n={len(sub)})", "char_len", [r["char_len"] for r in sub])
        add_dist_row(f"scoped_unit:{u} (n={len(sub)})", "body_len", [r["body_len"] for r in sub])
        add_dist_row(f"scoped_unit:{u} (n={len(sub)})", "kiwi_tokens", [r["kiwi_tokens"] for r in sub])

    dist_csv_path = DATA_DIR / "eda_corpus_length_stats.csv"
    with open(dist_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "metric", "count", "mean", "std", "min", "p5", "p25", "median", "p75", "p95", "max"],
        )
        writer.writeheader()
        writer.writerows(dist_rows)

    # Plot 1: Histogram of char_len and kiwi_tokens for scoped chunks (n=1,001)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    char_vals = [r["char_len"] for r in enriched_scoped]
    tok_vals = [r["kiwi_tokens"] for r in enriched_scoped]

    axes[0].hist(char_vals, bins=40, color="#1f4e78", edgecolor="white", alpha=0.9)
    axes[0].axvline(np.mean(char_vals), color="#d9534f", linestyle="--", linewidth=1.5, label=f"평균: {np.mean(char_vals):.1f}자")
    axes[0].axvline(np.median(char_vals), color="#f0ad4e", linestyle="-", linewidth=1.5, label=f"중앙값: {np.median(char_vals):.1f}자")
    axes[0].set_title("범위 안 법령 청크 글자 수 분포 (n = 1,001)")
    axes[0].set_xlabel("청크 글자 수 (단위: 글자)")
    axes[0].set_ylabel("청크 빈도 (단위: 개)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].hist(tok_vals, bins=40, color="#2e75b6", edgecolor="white", alpha=0.9)
    axes[1].axvline(np.mean(tok_vals), color="#d9534f", linestyle="--", linewidth=1.5, label=f"평균: {np.mean(tok_vals):.1f}개")
    axes[1].axvline(np.median(tok_vals), color="#f0ad4e", linestyle="-", linewidth=1.5, label=f"중앙값: {np.median(tok_vals):.1f}개")
    axes[1].set_title("범위 안 법령 청크 Kiwi 형태소 토큰 수 분포 (n = 1,001)")
    axes[1].set_xlabel("Kiwi 형태소 토큰 수 (단위: 토큰)")
    axes[1].set_ylabel("청크 빈도 (단위: 개)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "corpus_char_token_hist.png")
    plt.close(fig)

    # Plot 2: Boxplot by chunk unit (jo, hang, ho, annex8)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    unit_order = ["jo", "hang", "ho", "annex8"]
    unit_labels = [
        f"조(jo)\n(n={sum(1 for r in enriched_scoped if r['unit']=='jo')})",
        f"항(hang)\n(n={sum(1 for r in enriched_scoped if r['unit']=='hang')})",
        f"호(ho)\n(n={sum(1 for r in enriched_scoped if r['unit']=='ho')})",
        f"별표8(annex8)\n(n={sum(1 for r in enriched_scoped if r['unit']=='annex8')})",
    ]
    char_by_u = [[r["char_len"] for r in enriched_scoped if r["unit"] == u] for u in unit_order]
    tok_by_u = [[r["kiwi_tokens"] for r in enriched_scoped if r["unit"] == u] for u in unit_order]

    axes[0].boxplot(char_by_u, tick_labels=unit_labels, showfliers=True)
    axes[0].set_title("청크 단위별 글자 수 박스플롯 (전체 n = 1,001)")
    axes[0].set_xlabel("청크 구조 단위 (유형 및 표본 수 n)")
    axes[0].set_ylabel("청크 글자 수 (단위: 글자)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot(tok_by_u, tick_labels=unit_labels, showfliers=True)
    axes[1].set_title("청크 단위별 Kiwi 토큰 수 박스플롯 (전체 n = 1,001)")
    axes[1].set_xlabel("청크 구조 단위 (유형 및 표본 수 n)")
    axes[1].set_ylabel("Kiwi 형태소 토큰 수 (단위: 토큰)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "corpus_unit_boxplot.png")
    plt.close(fig)

    # 3. Top 10 longest & Top 10 shortest chunks (and short chunks analysis)
    sorted_by_len = sorted(enriched_scoped, key=lambda r: (r["char_len"], r["chunk_id"]))
    shortest_10 = sorted_by_len[:10]
    longest_10 = sorted(enriched_scoped, key=lambda r: (-r["char_len"], r["chunk_id"]))[:10]
    under_30_total = [r for r in enriched_scoped if r["char_len"] < 30]
    under_30_body = [r for r in enriched_scoped if r["body_len"] < 30]
    under_50_total = [r for r in enriched_scoped if r["char_len"] < 50]

    # 4. Citation graph analysis reusing parse_article_citations
    # Build article metadata map for road_traffic_act
    rta_titles: dict[str, str] = {}
    for r in enriched_scoped:
        if r["law_id"] == "road_traffic_act" and r["article_no"] not in rta_titles:
            rta_titles[r["article_no"]] = r["title"]

    chunk_out_degree: dict[str, int] = {}
    article_in_citations: collections.Counter[str] = collections.Counter()
    article_citers: dict[str, list[str]] = collections.defaultdict(list)
    article_out_targets: dict[str, set[str]] = collections.defaultdict(set)

    for r in enriched_scoped:
        cid = r["chunk_id"]
        src_art = f"{r['law_id']}:{r['article_no']}"
        cited_pairs = parse_article_citations(r["body"])
        # Filter out self-article citations when counting inter-article graph
        cited_articles = {art_str for (art_str, _p) in cited_pairs if not (r["law_id"] == "road_traffic_act" and art_str == r["article_no"])}
        chunk_out_degree[cid] = len(cited_articles)
        for target_art in sorted(cited_articles):
            article_in_citations[target_art] += 1
            article_citers[target_art].append(cid)
            article_out_targets[src_art].add(target_art)

    # Determine isolated chunks: neither cites another article nor is its own article cited by any chunk
    isolated_chunks: list[str] = []
    for r in enriched_scoped:
        cid = r["chunk_id"]
        out_d = chunk_out_degree[cid]
        in_d = article_in_citations.get(r["article_no"], 0) if r["law_id"] == "road_traffic_act" else 0
        if out_d == 0 and in_d == 0:
            isolated_chunks.append(cid)

    top_10_cited_articles = []
    for art_no, cnt in article_in_citations.most_common(15):
        top_10_cited_articles.append({
            "article_no": f"제{art_no}조",
            "raw_article_no": art_no,
            "title": rta_titles.get(art_no, "(별표/타법 또는 미상)"),
            "in_citation_chunk_count": cnt,
            "sample_citers": article_citers[art_no][:5],
        })

    cit_csv_path = DATA_DIR / "eda_citation_top_articles.csv"
    with open(cit_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["article_no", "raw_article_no", "title", "in_citation_chunk_count", "sample_citers"],
        )
        writer.writeheader()
        for item in top_10_cited_articles:
            writer.writerow({**item, "sample_citers": "; ".join(item["sample_citers"])})

    # Plot 3: Citation degree distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    out_deg_vals = list(chunk_out_degree.values())
    in_deg_vals = [article_in_citations.get(art, 0) for art in sorted(rta_titles.keys())]

    axes[0].hist(out_deg_vals, bins=range(0, max(out_deg_vals) + 2), color="#2e75b6", edgecolor="white", align="left")
    axes[0].set_title("청크별 타 조문 인용 출차수(Out-Degree) 분포 (n = 1,001)")
    axes[0].set_xlabel("청크당 인용한 타 조문 수 (단위: 개)")
    axes[0].set_ylabel("청크 수 (단위: 개)")
    axes[0].grid(axis="y", alpha=0.3)

    top10_art = top_10_cited_articles[:10]
    labels_10 = [f"{x['article_no']}\n({x['title'][:8]})" for x in top10_art]
    counts_10 = [x["in_citation_chunk_count"] for x in top10_art]
    axes[1].barh(labels_10[::-1], counts_10[::-1], color="#1f4e78")
    axes[1].set_title("가장 많이 인용되는 도로교통법 조문 상위 10 (전체 n = 1,001 청크 기준)")
    axes[1].set_xlabel("인용한 청크 수 (단위: 개)")
    axes[1].set_ylabel("피인용 조문")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "corpus_citation_degree.png")
    plt.close(fig)

    # 5. Header tag ratio statistics
    total_chars_sum = sum(r["char_len"] for r in enriched_scoped)
    total_header_sum = sum(r["header_len"] for r in enriched_scoped)
    header_ratio_stats = compute_percentiles([r["header_ratio"] * 100.0 for r in enriched_scoped])
    header_by_unit = {
        u: {
            "total_ratio_pct": round(
                100.0
                * sum(r["header_len"] for r in enriched_scoped if r["unit"] == u)
                / max(1, sum(r["char_len"] for r in enriched_scoped if r["unit"] == u)),
                2,
            ),
            "mean_chunk_ratio_pct": round(
                float(np.mean([r["header_ratio"] * 100.0 for r in enriched_scoped if r["unit"] == u])),
                2,
            ),
        }
        for u in unit_order
    }

    # 6. Duplicate / repeated lead sentences analysis
    content_hash_counts = collections.Counter(r["content_hash"] for r in enriched_scoped)
    exact_hash_dups = {h: cnt for h, cnt in content_hash_counts.items() if cnt > 1}
    body_counts = collections.Counter(r["body"] for r in enriched_scoped)
    exact_body_dups = {b: cnt for b, cnt in body_counts.items() if cnt > 1}

    # Repeated lead sentence in ho chunks (where parent paragraph has >=5 items)
    ho_parent_repeats: collections.Counter[tuple[str, str, int | None, str]] = collections.Counter()
    for r in enriched_scoped:
        if r["unit"] == "ho":
            ho_parent_repeats[(r["law_id"], r["article_no"], r["paragraph_no"], r["title"])] += 1
    repeated_lead_articles = [
        {
            "law_id": lid,
            "article_no": art,
            "paragraph_no": pno,
            "title": ttl,
            "ho_chunk_count": cnt,
        }
        for (lid, art, pno, ttl), cnt in ho_parent_repeats.most_common()
    ]

    # 7. Annex 8 characteristics vs regular articles
    annex_rows = [r for r in enriched_scoped if r["unit"] == "annex8"]
    non_annex_rows = [r for r in enriched_scoped if r["unit"] != "annex8"]
    annex8_comparison = {
        "annex8_count": len(annex_rows),
        "non_annex8_count": len(non_annex_rows),
        "annex8_char_stats": compute_percentiles([r["char_len"] for r in annex_rows]),
        "non_annex8_char_stats": compute_percentiles([r["char_len"] for r in non_annex_rows]),
        "annex8_digit_ratio_mean_pct": round(float(np.mean([r["digit_ratio"] * 100.0 for r in annex_rows])), 2),
        "non_annex8_digit_ratio_mean_pct": round(float(np.mean([r["digit_ratio"] * 100.0 for r in non_annex_rows])), 2),
        "annex8_body_digit_ratio_mean_pct": round(float(np.mean([r["body_digit_ratio"] * 100.0 for r in annex_rows])), 2),
        "non_annex8_body_digit_ratio_mean_pct": round(float(np.mean([r["body_digit_ratio"] * 100.0 for r in non_annex_rows])), 2),
    }

    # 8. Embedding EDA on scoped 1,001 chunks using cached gemini-embedding-2 (768d)
    emb_path = ROOT_DIR / "data" / "law" / "embeddings" / "embeddings_gemini-embedding-2_768.jsonl"
    emb_by_hash: dict[str, list[float]] = {}
    emb_by_cid: dict[str, list[float]] = {}
    for line in emb_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            emb_by_hash[rec["content_hash"]] = rec["embedding"]
            emb_by_cid[rec["chunk_id"]] = rec["embedding"]

    mat_list = []
    for r in enriched_scoped:
        vec = emb_by_hash.get(r["content_hash"]) or emb_by_cid.get(r["chunk_id"])
        if vec is None:
            raise RuntimeError(f"Missing cached embedding for scoped chunk: {r['chunk_id']}")
        mat_list.append(vec)

    mat = np.array(mat_list, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat_norm = mat / np.clip(norms, 1e-12, None)
    sim_matrix = mat_norm @ mat_norm.T

    n_chunks = len(enriched_scoped)
    iu_i, iu_j = np.triu_indices(n_chunks, k=1)
    all_pair_sims = sim_matrix[iu_i, iu_j]

    diff_art_mask = np.array(
        [
            (enriched_scoped[i]["law_id"], enriched_scoped[i]["article_no"])
            != (enriched_scoped[j]["law_id"], enriched_scoped[j]["article_no"])
            for i, j in zip(iu_i, iu_j)
        ],
        dtype=bool,
    )
    diff_art_sims = all_pair_sims[diff_art_mask]
    same_art_sims = all_pair_sims[~diff_art_mask]

    all_pair_sim_stats = compute_percentiles(all_pair_sims.tolist())
    diff_art_sim_stats = compute_percentiles(diff_art_sims.tolist())
    same_art_sim_stats = compute_percentiles(same_art_sims.tolist())

    # Top 20 most confusable pairs across different articles (1: overall different article_no, 2: road_traffic_act different article_no excluding annex8)
    diff_indices = np.where(diff_art_mask)[0]
    sorted_diff_order = diff_indices[np.argsort(-all_pair_sims[diff_indices])]

    top20_diff_article_all: list[dict[str, Any]] = []
    seen_art_pairs_all: set[tuple[str, str]] = set()
    for pair_idx in sorted_diff_order:
        i = int(iu_i[pair_idx])
        j = int(iu_j[pair_idx])
        ci = enriched_scoped[i]
        cj = enriched_scoped[j]
        art_pair = tuple(sorted([f"{ci['law_id']}:{ci['article_no']}", f"{cj['law_id']}:{cj['article_no']}"]))
        if art_pair in seen_art_pairs_all:
            continue
        seen_art_pairs_all.add(art_pair)
        top20_diff_article_all.append({
            "rank": len(top20_diff_article_all) + 1,
            "cosine_sim": round(float(sim_matrix[i, j]), 4),
            "chunk_id_1": ci["chunk_id"],
            "title_1": ci["title"],
            "chunk_id_2": cj["chunk_id"],
            "title_2": cj["title"],
            "preview_1": ci["text"][:90],
            "preview_2": cj["text"][:90],
        })
        if len(top20_diff_article_all) >= 20:
            break

    top20_diff_article_rta: list[dict[str, Any]] = []
    seen_art_pairs_rta: set[tuple[str, str]] = set()
    for pair_idx in sorted_diff_order:
        i = int(iu_i[pair_idx])
        j = int(iu_j[pair_idx])
        ci = enriched_scoped[i]
        cj = enriched_scoped[j]
        if ci["article_no"] == "별표8" or cj["article_no"] == "별표8":
            continue
        art_pair = tuple(sorted([f"{ci['law_id']}:{ci['article_no']}", f"{cj['law_id']}:{cj['article_no']}"]))
        if art_pair in seen_art_pairs_rta:
            continue
        seen_art_pairs_rta.add(art_pair)
        top20_diff_article_rta.append({
            "rank": len(top20_diff_article_rta) + 1,
            "cosine_sim": round(float(sim_matrix[i, j]), 4),
            "chunk_id_1": ci["chunk_id"],
            "title_1": ci["title"],
            "chunk_id_2": cj["chunk_id"],
            "title_2": cj["title"],
            "preview_1": ci["text"][:90],
            "preview_2": cj["text"][:90],
        })
        if len(top20_diff_article_rta) >= 20:
            break

    conf_csv_path = DATA_DIR / "eda_confusable_pairs_top20.csv"
    with open(conf_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "rank", "cosine_sim", "chunk_id_1", "title_1", "chunk_id_2", "title_2", "preview_1", "preview_2"],
        )
        writer.writeheader()
        for row in top20_diff_article_rta:
            writer.writerow({"group": "non_annex8_articles", **row})
        for row in top20_diff_article_all:
            writer.writerow({"group": "all_scoped_articles", **row})

    # Also compute specific similarity between key articles e.g. Art 14:5 vs Art 23:0, Art 19:3, Art 21:1, Art 22:3
    cid_to_idx = {r["chunk_id"]: idx for idx, r in enumerate(enriched_scoped)}
    notable_pairs = [
        ("road_traffic_act:14:5:0", "road_traffic_act:23:0:0", "진로변경 위반(제14조 제5항) vs 끼어들기 금지(제23조)"),
        ("road_traffic_act:14:5:0", "road_traffic_act:19:3:0", "진로변경 위반(제14조 제5항) vs 진로변경 방법 위반(제19조 제3항)"),
        ("road_traffic_act:13:3:0", "road_traffic_act:21:1:0", "중앙선 우측통행(제13조 제3항) vs 앞지르기 방법(제21조 제1항)"),
        ("road_traffic_act:22:3:0", "road_traffic_act:14:5:0", "앞지르기 금지 장소(제22조 제3항) vs 진로변경 금지(제14조 제5항)"),
        ("road_traffic_act:32:0:0", "road_traffic_act:33:0:0", "정차 및 주차의 금지(제32조) vs 주차금지의 장소(제33조)"),
        ("road_traffic_act:156:0:0", "road_traffic_act:157:0:0", "벌칙 20만원 이하(제156조) vs 벌칙 20만원 이하(제157조)"),
    ]
    notable_pair_results = []
    for c1, c2, desc in notable_pairs:
        if c1 in cid_to_idx and c2 in cid_to_idx:
            s = float(sim_matrix[cid_to_idx[c1], cid_to_idx[c2]])
            notable_pair_results.append({"chunk_id_1": c1, "chunk_id_2": c2, "description": desc, "cosine_sim": round(s, 4)})

    # Plot 4: Cosine similarity distribution histogram
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax.hist(diff_art_sims, bins=60, density=True, alpha=0.65, color="#2e75b6", label=f"서로 다른 조문 쌍 (n = {len(diff_art_sims):,})")
    ax.hist(same_art_sims, bins=40, density=True, alpha=0.65, color="#d9534f", label=f"같은 조문 내 청크 쌍 (n = {len(same_art_sims):,})")
    ax.set_title("범위 안 청크 임베딩(gemini-embedding-2, 768d) 코사인 유사도 분포 (총 쌍 n = 500,500)")
    ax.set_xlabel("코사인 유사도 (단위: 무차원, [-1, 1])")
    ax.set_ylabel("밀도 (Density)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "corpus_embedding_sim_hist.png")
    plt.close(fig)

    # Plot 5: 2D PCA projection colored by article number range
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(mat_norm)
    evr = pca.explained_variance_ratio_

    def assign_chapter_group(r: dict[str, Any]) -> str:
        if r["law_id"] != "road_traffic_act":
            if r["article_no"] == "별표8":
                return "시행령 별표8 (범칙금 표)"
            return "시행령 제93조 / 시행규칙 제16조"
        num = parse_article_main_number(r["article_no"])
        if num <= 37:
            return "도로교통법 제1~37조 (총칙·보행자·차마 통행)"
        if num <= 68:
            return "도로교통법 제38~68조 (운전자 의무·고속도로)"
        if num <= 147:
            return "도로교통법 제69~147조 (도로사용·안전·면허)"
        return "도로교통법 제148~166조 (벌칙·과태료·범칙행위)"

    groups = [assign_chapter_group(r) for r in enriched_scoped]
    group_palette = [
        ("도로교통법 제1~37조 (총칙·보행자·차마 통행)", "#1f77b4"),
        ("도로교통법 제38~68조 (운전자 의무·고속도로)", "#ff7f0e"),
        ("도로교통법 제69~147조 (도로사용·안전·면허)", "#2ca02c"),
        ("도로교통법 제148~166조 (벌칙·과태료·범칙행위)", "#d62728"),
        ("시행령 별표8 (범칙금 표)", "#9467bd"),
        ("시행령 제93조 / 시행규칙 제16조", "#8c564b"),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=150)
    for g_label, color in group_palette:
        idxs = [i for i, g in enumerate(groups) if g == g_label]
        if idxs:
            ax.scatter(
                coords_2d[idxs, 0],
                coords_2d[idxs, 1],
                s=18,
                alpha=0.75,
                color=color,
                label=f"{g_label} (n={len(idxs)})",
            )
    ax.set_title("범위 안 법령 청크 임베딩 2차원 PCA 투영 (gemini-embedding-2, 총 표본 n = 1,001)")
    ax.set_xlabel(f"제1주성분 PC1 (설명 분산 비율: {evr[0]*100:.2f}%)")
    ax.set_ylabel(f"제2주성분 PC2 (설명 분산 비율: {evr[1]*100:.2f}%)")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "corpus_embedding_pca_2d.png")
    plt.close(fig)

    return {
        "raw_skipped": raw_skipped,
        "counts_table": counts_table,
        "dist_rows": dist_rows,
        "shortest_10": [
            {
                "chunk_id": r["chunk_id"],
                "unit": r["unit"],
                "char_len": r["char_len"],
                "body_len": r["body_len"],
                "kiwi_tokens": r["kiwi_tokens"],
                "text": r["text"],
            }
            for r in shortest_10
        ],
        "longest_10": [
            {
                "chunk_id": r["chunk_id"],
                "unit": r["unit"],
                "char_len": r["char_len"],
                "body_len": r["body_len"],
                "kiwi_tokens": r["kiwi_tokens"],
                "text": r["text"],
            }
            for r in longest_10
        ],
        "under_30_total_count": len(under_30_total),
        "under_30_total_items": [
            {"chunk_id": r["chunk_id"], "char_len": r["char_len"], "body_len": r["body_len"], "text": r["text"]}
            for r in under_30_total
        ],
        "under_30_body_count": len(under_30_body),
        "under_30_body_items": [
            {"chunk_id": r["chunk_id"], "char_len": r["char_len"], "body_len": r["body_len"], "text": r["text"]}
            for r in under_30_body
        ],
        "under_50_total_count": len(under_50_total),
        "citation_stats": {
            "out_degree_stats": compute_percentiles(out_deg_vals),
            "rta_article_in_degree_stats": compute_percentiles(in_deg_vals),
            "isolated_chunks_count": len(isolated_chunks),
            "chunks_with_outgoing_citations": sum(1 for v in out_deg_vals if v > 0),
            "top_10_cited_articles": top_10_cited_articles[:10],
        },
        "header_stats": {
            "total_chars_sum": total_chars_sum,
            "total_header_sum": total_header_sum,
            "overall_char_share_pct": round(100.0 * total_header_sum / total_chars_sum, 2),
            "per_chunk_ratio_pct_stats": header_ratio_stats,
            "by_unit": header_by_unit,
        },
        "duplicates": {
            "exact_content_hash_dup_count": len(exact_hash_dups),
            "exact_body_dup_count": len(exact_body_dups),
            "exact_body_dups": [
                {
                    "body": b,
                    "count": cnt,
                    "chunk_ids": [r["chunk_id"] for r in enriched_scoped if r["body"] == b],
                }
                for b, cnt in exact_body_dups.items()
            ],
            "repeated_lead_articles_count": len(repeated_lead_articles),
            "repeated_lead_articles_top15": repeated_lead_articles[:15],
        },
        "annex8_comparison": annex8_comparison,
        "embedding_eda": {
            "all_pair_sim_stats": all_pair_sim_stats,
            "diff_art_sim_stats": diff_art_sim_stats,
            "same_art_sim_stats": same_art_sim_stats,
            "pca_explained_variance_ratio": [round(float(x), 4) for x in evr],
            "top20_diff_article_rta": top20_diff_article_rta,
            "top20_diff_article_all": top20_diff_article_all,
            "notable_pair_results": notable_pair_results,
        },
    }


def run_query_eda(scoped_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Performs comprehensive Query Set EDA (Stage 1-B) on v2 (40) and v3 (100)."""
    v2_path = ROOT_DIR / "eval" / "datasets" / "law_queries_v2.jsonl"
    v3_path = ROOT_DIR / "eval" / "datasets" / "law_queries_v3.jsonl"
    v2_queries = [json.loads(line) for line in v2_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    v3_queries = [json.loads(line) for line in v3_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    chunk_map: dict[str, dict[str, Any]] = {}
    for c in scoped_chunks:
        header, body = split_header_and_body(c["text"])
        chunk_map[c["chunk_id"]] = {
            **c,
            "unit": classify_chunk_unit(c),
            "char_len": len(c["text"]),
            "body_len": len(body),
            "tokens_full": set(tokenize(c["text"])),
            "tokens_body": set(tokenize(body)),
        }

    query_rows: list[dict[str, Any]] = []
    for ds_name, q_list in [("v2", v2_queries), ("v3", v3_queries)]:
        for q in q_list:
            q_str = q["query"]
            q_tokens = tokenize(q_str)
            q_tok_set = set(q_tokens)
            golds = q["gold"]
            gold_objs = [chunk_map[g] for g in golds if g in chunk_map]

            # Overlap ratio with gold (max over gold chunks and union over gold chunks)
            if q_tok_set and gold_objs:
                max_full_ov = max(len(q_tok_set & go["tokens_full"]) / len(q_tok_set) for go in gold_objs)
                max_body_ov = max(len(q_tok_set & go["tokens_body"]) / len(q_tok_set) for go in gold_objs)
                union_full = set().union(*(go["tokens_full"] for go in gold_objs))
                union_body = set().union(*(go["tokens_body"] for go in gold_objs))
                union_full_ov = len(q_tok_set & union_full) / len(q_tok_set)
                union_body_ov = len(q_tok_set & union_body) / len(q_tok_set)
                shared_tokens_full = sorted(q_tok_set & union_full)
                shared_tokens_body = sorted(q_tok_set & union_body)
            else:
                max_full_ov = 0.0
                max_body_ov = 0.0
                union_full_ov = 0.0
                union_body_ov = 0.0
                shared_tokens_full = []
                shared_tokens_body = []

            gold_laws = sorted({
                ("enforcement_decree:annex8" if go["article_no"] == "별표8" else go["law_id"])
                for go in gold_objs
            })
            gold_units = sorted({go["unit"] for go in gold_objs})
            gold_mean_char = round(float(np.mean([go["char_len"] for go in gold_objs])), 1) if gold_objs else 0.0

            query_rows.append({
                "dataset": ds_name,
                "qid": q["qid"],
                "query": q_str,
                "category": q.get("category", ""),
                "style": q.get("style", "v2_unlabeled"),
                "violation_type": str(q.get("violation_type")),
                "query_char_len": len(q_str),
                "query_token_count": len(q_tokens),
                "query_unique_tokens": len(q_tok_set),
                "gold_count": len(golds),
                "gold_laws": ";".join(gold_laws),
                "gold_units": ";".join(gold_units),
                "gold_mean_char_len": gold_mean_char,
                "overlap_full_max": round(max_full_ov, 4),
                "overlap_body_max": round(max_body_ov, 4),
                "overlap_full_union": round(union_full_ov, 4),
                "overlap_body_union": round(union_body_ov, 4),
                "shared_tokens_full": " ".join(shared_tokens_full),
                "shared_tokens_body": " ".join(shared_tokens_body),
                "gold_ids": ";".join(golds),
            })

    q_csv_path = DATA_DIR / "eda_queries_stats.csv"
    with open(q_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(query_rows[0].keys()))
        writer.writeheader()
        writer.writerows(query_rows)

    v2_rows = [r for r in query_rows if r["dataset"] == "v2"]
    v3_rows = [r for r in query_rows if r["dataset"] == "v3"]

    # Plot 6: Query token overlap ratio distribution by dataset and v3 style
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    axes[0].hist(
        [r["overlap_full_max"] for r in v2_rows],
        bins=15,
        alpha=0.7,
        color="#1f4e78",
        label="v2 (n = 40)",
    )
    axes[0].hist(
        [r["overlap_full_max"] for r in v3_rows],
        bins=15,
        alpha=0.65,
        color="#ff7f0e",
        label="v3 (n = 100)",
    )
    axes[0].set_title("질의-정답 청크(머리표 포함) 토큰 겹침 비율 분포 (총 n = 140)")
    axes[0].set_xlabel("질의 토큰 중 정답 청크에 등장하는 비율 (단위: 비율 [0, 1])")
    axes[0].set_ylabel("질의 수 (단위: 건)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    styles = ["formal", "keyword", "situation", "colloquial"]
    style_labels = [
        f"formal\n(n={sum(1 for r in v3_rows if r['style']=='formal')})",
        f"keyword\n(n={sum(1 for r in v3_rows if r['style']=='keyword')})",
        f"situation\n(n={sum(1 for r in v3_rows if r['style']=='situation')})",
        f"colloquial\n(n={sum(1 for r in v3_rows if r['style']=='colloquial')})",
    ]
    ov_by_style = [[r["overlap_full_max"] for r in v3_rows if r["style"] == s] for s in styles]
    axes[1].boxplot(ov_by_style, tick_labels=style_labels, showfliers=True)
    axes[1].set_title("v3 문체(style)별 질의-정답 토큰 겹침 비율 박스플롯 (n = 100)")
    axes[1].set_xlabel("질의 문체 유형 (style 및 표본 수 n)")
    axes[1].set_ylabel("토큰 겹침 비율 (단위: 비율 [0, 1])")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "queries_token_overlap_dist.png")
    plt.close(fig)

    # Gold law & unit distributions
    def summarize_gold_Refs(q_list: list[dict[str, Any]]) -> dict[str, Any]:
        law_counter: collections.Counter[str] = collections.Counter()
        unit_counter: collections.Counter[str] = collections.Counter()
        unique_gold_ids: set[str] = set()
        gold_char_lens: list[int] = []
        for q in q_list:
            for gid in q["gold"]:
                unique_gold_ids.add(gid)
                if gid in chunk_map:
                    go = chunk_map[gid]
                    lb = "enforcement_decree:annex8" if go["article_no"] == "별표8" else go["law_id"]
                    law_counter[lb] += 1
                    unit_counter[go["unit"]] += 1
                    gold_char_lens.append(go["char_len"])
        unique_char_lens = [chunk_map[gid]["char_len"] for gid in sorted(unique_gold_ids) if gid in chunk_map]
        return {
            "total_gold_references": sum(law_counter.values()),
            "unique_gold_chunks": len(unique_gold_ids),
            "by_law_all_refs": dict(law_counter),
            "by_unit_all_refs": dict(unit_counter),
            "gold_char_len_all_refs": compute_percentiles(gold_char_lens),
            "gold_char_len_unique": compute_percentiles(unique_char_lens),
        }

    low_overlap_zero = [r for r in query_rows if r["overlap_full_max"] == 0.0]
    low_overlap_body_zero = [r for r in query_rows if r["overlap_body_max"] == 0.0]
    low_overlap_le_025 = [
        r for r in sorted(query_rows, key=lambda x: (x["overlap_full_max"], x["overlap_body_max"], x["qid"]))
        if r["overlap_full_max"] <= 0.25
    ]

    return {
        "v2_count": len(v2_rows),
        "v3_count": len(v3_rows),
        "total_count": len(query_rows),
        "v2_categories": dict(collections.Counter(r["category"] for r in v2_rows)),
        "v3_categories": dict(collections.Counter(r["category"] for r in v3_rows)),
        "v3_styles": dict(collections.Counter(r["style"] for r in v3_rows)),
        "v2_gold_count_dist": dict(collections.Counter(r["gold_count"] for r in v2_rows)),
        "v3_gold_count_dist": dict(collections.Counter(r["gold_count"] for r in v3_rows)),
        "v2_char_stats": compute_percentiles([r["query_char_len"] for r in v2_rows]),
        "v3_char_stats": compute_percentiles([r["query_char_len"] for r in v3_rows]),
        "total_char_stats": compute_percentiles([r["query_char_len"] for r in query_rows]),
        "v2_token_stats": compute_percentiles([r["query_token_count"] for r in v2_rows]),
        "v3_token_stats": compute_percentiles([r["query_token_count"] for r in v3_rows]),
        "total_token_stats": compute_percentiles([r["query_token_count"] for r in query_rows]),
        "v3_style_stats": {
            s: {
                "count": sum(1 for r in v3_rows if r["style"] == s),
                "char_stats": compute_percentiles([r["query_char_len"] for r in v3_rows if r["style"] == s]),
                "token_stats": compute_percentiles([r["query_token_count"] for r in v3_rows if r["style"] == s]),
                "overlap_full_stats": compute_percentiles([r["overlap_full_max"] for r in v3_rows if r["style"] == s]),
                "overlap_body_stats": compute_percentiles([r["overlap_body_max"] for r in v3_rows if r["style"] == s]),
            }
            for s in styles
        },
        "v2_overlap_full_stats": compute_percentiles([r["overlap_full_max"] for r in v2_rows]),
        "v2_overlap_body_stats": compute_percentiles([r["overlap_body_max"] for r in v2_rows]),
        "v3_overlap_full_stats": compute_percentiles([r["overlap_full_max"] for r in v3_rows]),
        "v3_overlap_body_stats": compute_percentiles([r["overlap_body_max"] for r in v3_rows]),
        "total_overlap_full_stats": compute_percentiles([r["overlap_full_max"] for r in query_rows]),
        "total_overlap_body_stats": compute_percentiles([r["overlap_body_max"] for r in query_rows]),
        "v2_gold_summary": summarize_gold_Refs(v2_queries),
        "v3_gold_summary": summarize_gold_Refs(v3_queries),
        "total_gold_summary": summarize_gold_Refs(v2_queries + v3_queries),
        "low_overlap_zero_full_count": len(low_overlap_zero),
        "low_overlap_zero_body_count": len(low_overlap_body_zero),
        "low_overlap_le_025_count": len(low_overlap_le_025),
        "low_overlap_le_025": low_overlap_le_025,
        "header_only_overlap_queries": [
            r for r in query_rows if r["overlap_full_max"] > r["overlap_body_max"]
        ],
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    all_chunks, scoped_chunks = load_scoped_c0_chunks()
    corpus_eda = run_corpus_eda(all_chunks, scoped_chunks)
    query_eda = run_query_eda(scoped_chunks)

    out_path = DATA_DIR / "eda_summary.json"
    out_path.write_text(
        json.dumps({"corpus_eda": corpus_eda, "query_eda": query_eda}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[EDA] Successfully generated EDA CSVs, figures, and {out_path}")


if __name__ == "__main__":
    main()
