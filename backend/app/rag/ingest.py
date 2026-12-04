import hashlib
import json
import logging
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.config import settings

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)

LAW_TARGETS = [
    {"law_id": "road_traffic_act", "name": "도로교통법", "file_name": "road_traffic_act.json"},
    {"law_id": "enforcement_decree", "name": "도로교통법 시행령", "file_name": "enforcement_decree.json"},
    {"law_id": "enforcement_rule", "name": "도로교통법 시행규칙", "file_name": "enforcement_rule.json"},
]


def _http_get_with_retry(url: str, params: dict[str, str], max_retries: int = 2) -> httpx.Response:
    """Helper to perform HTTP GET with 1s delay between calls and up to 2 retries."""
    last_exc = None
    for attempt in range(1 + max_retries):
        if attempt > 0:
            logger.warning(f"Retrying HTTP request (attempt {attempt + 1}/{1 + max_retries})...")
            time.sleep(1.0)
        try:
            resp = httpx.get(url, params=params, timeout=30.0)
            resp.raise_for_status()
            return resp
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise RuntimeError(f"HTTP request failed after {max_retries + 1} attempts: {last_exc}")


def fetch_laws(out_dir: str | Path = "data/law/raw") -> list[dict[str, Any]]:
    """Fetches full law JSON data from Law Open API and saves raw files and manifest.json."""
    oc_key = settings.LAW_API_OC
    if not oc_key:
        raise ValueError("settings.LAW_API_OC is not configured.")

    raw_path = Path(out_dir).resolve()
    if not raw_path.exists():
        raw_path = ROOT_DIR / out_dir
    raw_path.mkdir(parents=True, exist_ok=True)

    search_url = "http://www.law.go.kr/DRF/lawSearch.do"
    service_url = "http://www.law.go.kr/DRF/lawService.do"

    manifest_entries = []

    for idx, target in enumerate(LAW_TARGETS):
        if idx > 0:
            time.sleep(1.0)

        logger.info(f"Searching MST for law: {target['name']}...")
        search_params = {
            "target": "law",
            "OC": oc_key,
            "query": target["name"],
            "type": "XML",
        }
        resp_search = _http_get_with_retry(search_url, search_params)
        root = ET.fromstring(resp_search.text)

        mst = None
        effective_date = None
        promulgation_date = None

        for law_elem in root.findall("law"):
            lname = law_elem.findtext("법령명한글", "").strip()
            if lname == target["name"]:
                mst = law_elem.findtext("법령일련번호", "").strip()
                effective_date = law_elem.findtext("시행일자", "").strip()
                promulgation_date = law_elem.findtext("공포일자", "").strip()
                break

        if not mst:
            raise RuntimeError(f"Could not find MST for law with exact name '{target['name']}'")

        logger.info(f"Found MST {mst} for {target['name']}. Fetching full service JSON...")
        time.sleep(1.0)

        service_params = {
            "target": "law",
            "OC": oc_key,
            "MST": mst,
            "type": "JSON",
        }
        resp_service = _http_get_with_retry(service_url, service_params)
        law_json = resp_service.json()

        save_file = raw_path / target["file_name"]
        json_bytes = json.dumps(law_json, ensure_ascii=False, indent=2).encode("utf-8")
        save_file.write_bytes(json_bytes)

        sha256_hash = hashlib.sha256(json_bytes).hexdigest()

        entry = {
            "law_id": target["law_id"],
            "law_name": target["name"],
            "mst": mst,
            "effective_date": effective_date,
            "promulgation_date": promulgation_date,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256_hash,
        }
        manifest_entries.append(entry)

    manifest_file = raw_path / "manifest.json"
    manifest_bytes = json.dumps(manifest_entries, ensure_ascii=False, indent=2).encode("utf-8")
    manifest_file.write_bytes(manifest_bytes)
    logger.info(f"Saved manifest.json to {manifest_file}")

    return manifest_entries
