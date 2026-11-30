"""EUR-Lex official HTML ingestion and structure-aware legal parsing."""

from vellum.ingestion.downloader import download_all_regulations, download_regulation
from vellum.ingestion.parser import load_chunks, parse_all_regulations, parse_eurlex_html

__all__ = [
    "download_all_regulations",
    "download_regulation",
    "load_chunks",
    "parse_all_regulations",
    "parse_eurlex_html",
]
