"""CLI entry point to download and parse official EUR-Lex HTML regulations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vellum.config import DEFAULT_CONFIG
from vellum.ingestion.downloader import download_all_regulations
from vellum.ingestion.parser import parse_all_regulations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download official EUR-Lex HTML texts and build structured legal chunks."
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download HTML files from EUR-Lex even if cached locally.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Parse already-downloaded HTML files in data/raw/.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_CONFIG.raw_dir,
        help="Directory for raw EUR-Lex HTML files.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_CONFIG.processed_dir,
        help="Directory for parsed chunks.jsonl and corpus_stats.json.",
    )
    args = parser.parse_args()

    if not args.skip_download:
        print("[Vellum] Downloading official EUR-Lex HTML documents...")
        manifest = download_all_regulations(
            output_dir=args.raw_dir,
            force=args.force_download,
        )
        for info in manifest.values():
            status = "cached" if info["cached"] else "downloaded"
            print(
                f"  - {info['short_name']} ({info['celex']}): {status} "
                f"({info['bytes']:,} bytes, sha256={str(info['sha256'])[:12]}...)"
            )

    print("[Vellum] Parsing legal hierarchy (Regulation -> Chapter -> Section -> Article -> Paragraph)...")
    chunks, stats = parse_all_regulations(
        raw_dir=args.raw_dir,
        output_dir=args.processed_dir,
    )
    print(f"[Vellum] Wrote {len(chunks):,} structured legal chunks to {args.processed_dir / 'chunks.jsonl'}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
