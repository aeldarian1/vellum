"""Official EUR-Lex / EU Publications Office Cellar XHTML downloader with caching & SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from vellum.config import RAW_DATA_DIR, REGULATIONS
from vellum.schemas import RegulationMeta

CELLAR_BASE_URL = "https://publications.europa.eu/resource/celex"
ARTICLE_ONE_RE = re.compile(r"Article[\s\xa0]+1\b")

CELLAR_HEADERS = {
    "User-Agent": (
        "Vellum-LegalRAG/0.1 (+https://github.com/vellum-rag/vellum; "
        "official EU legal research client)"
    ),
    "Accept": "application/xhtml+xml, text/html;q=0.9",
    "Accept-Language": "eng",
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download_regulation(
    meta: RegulationMeta,
    output_dir: Path = RAW_DATA_DIR,
    force: bool = False,
    timeout: float = 60.0,
    max_retries: int = 3,
) -> dict[str, object]:
    """Download an official English EUR-Lex XHTML document via the EU Publications Office Cellar API."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / f"{meta.code}.html"

    if target_path.exists() and not force and target_path.stat().st_size > 20_000:
        content = target_path.read_bytes()
        return {
            "code": meta.code,
            "short_name": meta.short_name,
            "celex": meta.celex,
            "source_url": f"{CELLAR_BASE_URL}/{meta.celex}",
            "eurlex_url": meta.eli_url,
            "file": target_path.name,
            "bytes": len(content),
            "sha256": _sha256_bytes(content),
            "cached": True,
            "fetched_at_utc": datetime.fromtimestamp(
                target_path.stat().st_mtime, tz=UTC
            ).isoformat(),
        }

    # Primary: Official EU Publications Office Cellar content-negotiated XHTML endpoint.
    # Fallback: Direct EUR-Lex HTML URLs.
    candidate_requests: list[tuple[str, dict[str, str]]] = [
        (f"{CELLAR_BASE_URL}/{meta.celex}", CELLAR_HEADERS),
        (
            meta.html_url,
            {
                **CELLAR_HEADERS,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        ),
    ]

    last_error: Exception | None = None
    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(timeout, connect=20.0),
    ) as client:
        for url, headers in candidate_requests:
            for attempt in range(1, max_retries + 1):
                try:
                    response = client.get(url, headers=headers)
                    response.raise_for_status()
                    payload = response.content
                    text_sample = response.text
                    if len(payload) < 20_000 or not ARTICLE_ONE_RE.search(text_sample):
                        raise ValueError(
                            f"Unexpected EUR-Lex response from {url} "
                            f"({len(payload)} bytes; missing 'Article 1')."
                        )
                    target_path.write_bytes(payload)
                    return {
                        "code": meta.code,
                        "short_name": meta.short_name,
                        "celex": meta.celex,
                        "source_url": str(response.url),
                        "eurlex_url": meta.eli_url,
                        "file": target_path.name,
                        "bytes": len(payload),
                        "sha256": _sha256_bytes(payload),
                        "cached": False,
                        "fetched_at_utc": datetime.now(tz=UTC).isoformat(),
                    }
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if attempt < max_retries:
                        time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Failed to download {meta.short_name} ({meta.celex}) from EUR-Lex/Cellar: {last_error}"
    )


def download_all_regulations(
    output_dir: Path = RAW_DATA_DIR,
    force: bool = False,
) -> dict[str, dict[str, object]]:
    """Download all configured EU regulations and persist a SHA-256 provenance manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, object]] = {}
    for code, meta in REGULATIONS.items():
        manifest[code] = download_regulation(meta, output_dir=output_dir, force=force)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
