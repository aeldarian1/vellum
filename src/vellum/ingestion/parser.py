"""Structure-aware EUR-Lex XHTML parser preserving Regulation -> Chapter -> Section -> Article -> Paragraph."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from vellum.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REGULATIONS
from vellum.schemas import LegalChunk, RegulationMeta

ARTICLE_ID_RE = re.compile(r"^art_(\d+[a-z]?)$", re.IGNORECASE)
ARTICLE_TITLE_RE = re.compile(r"Article[\s\xa0]+(\d+[a-z]?)\b", re.IGNORECASE)
PARA_ID_RE = re.compile(r"^(\d+[a-z]?)\.(\d+[a-z]?)$", re.IGNORECASE)
CHAPTER_ID_RE = re.compile(r"^cpt_[^.]+$", re.IGNORECASE)
SECTION_ID_RE = re.compile(r"\.sct_[^.]+$", re.IGNORECASE)
POINT_LABEL_RE = re.compile(r"^\(?([0-9a-zA-Z]+)\)?[.)]?$")
WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_MAX_CLAUSE_CHARS = 1800


def _clean_text(text: str) -> str:
    """Normalize whitespace and non-breaking spaces while preserving statutory wording."""
    normalized = text.replace("\xa0", " ").replace("\u2009", " ").replace("\u202f", " ")
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    # Fix minor spacing before punctuation that can arise from inline XML tags
    normalized = re.sub(r"\s+([,;:.])", r"\1", normalized)
    normalized = re.sub(r"\(\s+", "(", normalized)
    normalized = re.sub(r"\s+\)", ")", normalized)
    return normalized


def _strip_footnotes(node: Tag) -> None:
    """Remove inline EUR-Lex footnote tags and note blocks in-place."""
    for footnote in node.find_all(
        lambda t: isinstance(t, Tag)
        and (
            "oj-note-tag" in (t.get("class") or [])
            or "oj-note" in (t.get("class") or [])
            or (t.name == "a" and str(t.get("href", "")).startswith("#ntc"))
        )
    ):
        footnote.decompose()


def _extract_node_text(node: Tag) -> str:
    """Extract clean text from a tag, formatting EUR-Lex layout tables cleanly."""
    if node.name == "table":
        rows_text: list[str] = []
        for tr in node.find_all("tr", recursive=False):
            cells = [_clean_text(td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"], recursive=False)]
            cells = [c for c in cells if c]
            if cells:
                rows_text.append(" ".join(cells))
        if rows_text:
            return _clean_text(" ".join(rows_text))
        # Fallback for <tbody> wrapped tables
        tbody = node.find("tbody", recursive=False)
        if tbody:
            for tr in tbody.find_all("tr", recursive=False):
                cells = [_clean_text(td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"], recursive=False)]
                cells = [c for c in cells if c]
                if cells:
                    rows_text.append(" ".join(cells))
            if rows_text:
                return _clean_text(" ".join(rows_text))
    return _clean_text(node.get_text(" ", strip=True))


def _extract_table_point(table: Tag) -> tuple[str | None, str]:
    """Extract (point_label, full_point_text) from an EUR-Lex list-item layout table."""
    first_tr = table.find("tr")
    if first_tr is None:
        return None, _extract_node_text(table)

    cells = first_tr.find_all(["td", "th"], recursive=False)
    if len(cells) >= 2:
        raw_label = _clean_text(cells[0].get_text(" ", strip=True))
        match = POINT_LABEL_RE.match(raw_label)
        body = _clean_text(" ".join(_extract_node_text(c) for c in cells[1:]))
        if match and body:
            label = match.group(1)
            formatted_label = raw_label if raw_label.startswith("(") else f"({label})"
            return label, _clean_text(f"{formatted_label} {body}")

    return None, _extract_node_text(table)


def _extract_heading(container: Tag) -> str:
    """Extract 'CHAPTER IV — Controller and processor' or 'Section 2 — ...' from a hierarchy div."""
    cid = container.get("id") or ""
    p1 = container.find("p", class_="oj-ti-section-1", recursive=False)
    head = _clean_text(p1.get_text(" ", strip=True)) if p1 else ""

    title_div = container.find("div", id=f"{cid}.tit_1", recursive=False) if cid else None
    if title_div is None:
        title_div = container.find("div", class_="eli-title", recursive=False)
    if title_div is not None:
        sub = _clean_text(title_div.get_text(" ", strip=True))
    else:
        p2 = container.find("p", class_="oj-ti-section-2", recursive=False)
        sub = _clean_text(p2.get_text(" ", strip=True)) if p2 else ""

    if head and sub:
        return f"{head} — {sub}"
    return head or sub


def _resolve_hierarchy(article_div: Tag) -> tuple[str, str]:
    """Walk ancestor <div> containers to resolve (chapter, section) strings."""
    chapter = ""
    section = ""
    for parent in article_div.parents:
        if not isinstance(parent, Tag) or parent.name != "div":
            continue
        pid = str(parent.get("id") or "")
        if not section and SECTION_ID_RE.search(pid):
            section = _extract_heading(parent)
        elif not chapter and CHAPTER_ID_RE.match(pid):
            chapter = _extract_heading(parent)
    return chapter, section


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    return slug or "item"


def _make_chunk(
    *,
    meta: RegulationMeta,
    chapter: str,
    section: str,
    article_num: str,
    article_title: str,
    paragraph: str,
    doc_id: str,
    citation_label: str,
    text: str,
) -> LegalChunk:
    clean = _clean_text(text)
    header_parts = [meta.short_name]
    if chapter:
        header_parts.append(chapter)
    if section:
        header_parts.append(section)
    art_part = f"Article {article_num}"
    if article_title:
        art_part += f" ({article_title})"
    header_parts.append(art_part)
    if paragraph and paragraph != "full":
        if paragraph.startswith("("):
            header_parts.append(f"Point {paragraph}")
        else:
            header_parts.append(f"Paragraph {paragraph}")

    context_text = f"{' | '.join(header_parts)}\n{clean}"
    return LegalChunk(
        doc_id=doc_id,
        citation_label=citation_label,
        regulation=meta.short_name,
        regulation_code=meta.code,
        celex=meta.celex,
        chapter=chapter,
        section=section,
        article_num=article_num,
        article_title=article_title,
        paragraph=paragraph,
        text=clean,
        context_text=context_text,
        char_count=len(clean),
        url=f"{meta.eli_url}#art_{article_num}",
    )


def _split_container_by_points(
    *,
    container: Tag,
    meta: RegulationMeta,
    chapter: str,
    section: str,
    article_num: str,
    article_title: str,
    para_num: str | None,
) -> list[LegalChunk]:
    """Split a long paragraph or definition article cleanly along statutory table sub-points."""
    lead_parts: list[str] = []
    trailing_parts: list[str] = []
    points: list[tuple[str | None, str]] = []
    seen_table = False

    for child in container.find_all(recursive=False):
        if not isinstance(child, Tag):
            continue
        classes = child.get("class") or []
        if "oj-ti-art" in classes or "eli-title" in classes:
            continue
        if child.name == "table":
            seen_table = True
            label, pt_text = _extract_table_point(child)
            if pt_text:
                points.append((label, pt_text))
        else:
            txt = _extract_node_text(child)
            if not txt:
                continue
            if not seen_table:
                lead_parts.append(txt)
            else:
                trailing_parts.append(txt)

    lead_in = _clean_text(" ".join(lead_parts))
    chunks: list[LegalChunk] = []
    used_ids: set[str] = set()

    for idx, (label, pt_text) in enumerate(points, start=1):
        pt_key = label or str(idx)
        pt_slug = _slugify(pt_key)
        combined = _clean_text(f"{lead_in} {pt_text}") if lead_in else pt_text

        if para_num is not None:
            paragraph = f"{para_num}({pt_key})"
            base_id = f"{meta.code}_art{article_num}_p{para_num}_{pt_slug}"
            citation = f"{meta.short_name} Art. {article_num} §{para_num}({pt_key})"
        else:
            paragraph = f"({pt_key})"
            base_id = f"{meta.code}_art{article_num}_pt{pt_slug}"
            citation = f"{meta.short_name} Art. {article_num}({pt_key})"

        doc_id = base_id
        suffix = 2
        while doc_id in used_ids:
            doc_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(doc_id)

        chunks.append(
            _make_chunk(
                meta=meta,
                chapter=chapter,
                section=section,
                article_num=article_num,
                article_title=article_title,
                paragraph=paragraph,
                doc_id=doc_id,
                citation_label=citation,
                text=combined,
            )
        )

    if trailing_parts:
        trailing_text = _clean_text(" ".join(trailing_parts))
        if para_num is not None:
            paragraph = f"{para_num} (subpara)"
            doc_id = f"{meta.code}_art{article_num}_p{para_num}_sub"
            citation = f"{meta.short_name} Art. {article_num} §{para_num}"
        else:
            paragraph = "subpara"
            doc_id = f"{meta.code}_art{article_num}_sub"
            citation = f"{meta.short_name} Art. {article_num}"
        while doc_id in used_ids:
            doc_id += "_x"
        used_ids.add(doc_id)
        chunks.append(
            _make_chunk(
                meta=meta,
                chapter=chapter,
                section=section,
                article_num=article_num,
                article_title=article_title,
                paragraph=paragraph,
                doc_id=doc_id,
                citation_label=citation,
                text=trailing_text,
            )
        )

    return chunks


def parse_eurlex_html(
    html_content: str,
    meta: RegulationMeta,
    max_clause_chars: int = DEFAULT_MAX_CLAUSE_CHARS,
) -> list[LegalChunk]:
    """Parse an official EUR-Lex XHTML/HTML document into hierarchical LegalChunk records."""
    parser_mode = "xml" if html_content.lstrip().startswith("<?xml") else "lxml"
    soup = BeautifulSoup(html_content, parser_mode)

    # Restrict to enacting terms (<div id="enc_1">) when present so recitals & annexes don't collide
    root: Tag = soup.find("div", id="enc_1") or soup
    _strip_footnotes(root)

    article_divs = root.find_all("div", id=ARTICLE_ID_RE)
    chunks: list[LegalChunk] = []
    seen_doc_ids: set[str] = set()

    for art_div in article_divs:
        art_id = str(art_div.get("id") or "")
        match = ARTICLE_ID_RE.match(art_id)
        if not match:
            continue
        article_num = match.group(1)

        title_div = art_div.find("div", id=f"{art_id}.tit_1", recursive=False)
        if title_div is None:
            title_div = art_div.find("div", class_="eli-title", recursive=False)
        if title_div is not None:
            article_title = _clean_text(title_div.get_text(" ", strip=True)).rstrip("`")
        else:
            sti = art_div.find("p", class_="oj-sti-art", recursive=False)
            article_title = _clean_text(sti.get_text(" ", strip=True)).rstrip("`") if sti else ""

        chapter, section = _resolve_hierarchy(art_div)

        # Direct numbered paragraph divs (e.g. id="033.001")
        para_divs = [
            child
            for child in art_div.find_all("div", recursive=False)
            if PARA_ID_RE.match(str(child.get("id") or ""))
        ]

        article_chunks: list[LegalChunk] = []
        if para_divs:
            for p_div in para_divs:
                pid = str(p_div.get("id") or "")
                pmatch = PARA_ID_RE.match(pid)
                para_num = str(int(pmatch.group(2))) if pmatch and pmatch.group(2).isdigit() else (
                    pmatch.group(2) if pmatch else "1"
                )
                para_text = _extract_node_text(p_div)
                if not para_text:
                    continue

                direct_tables = p_div.find_all("table", recursive=False)
                if len(para_text) > max_clause_chars and len(direct_tables) >= 2:
                    article_chunks.extend(
                        _split_container_by_points(
                            container=p_div,
                            meta=meta,
                            chapter=chapter,
                            section=section,
                            article_num=article_num,
                            article_title=article_title,
                            para_num=para_num,
                        )
                    )
                else:
                    article_chunks.append(
                        _make_chunk(
                            meta=meta,
                            chapter=chapter,
                            section=section,
                            article_num=article_num,
                            article_title=article_title,
                            paragraph=para_num,
                            doc_id=f"{meta.code}_art{article_num}_p{para_num}",
                            citation_label=f"{meta.short_name} Art. {article_num} §{para_num}",
                            text=para_text,
                        )
                    )
        else:
            # Unnumbered article: definitions or concise single-block article
            direct_tables = art_div.find_all("table", recursive=False)
            body_nodes = [
                c
                for c in art_div.find_all(recursive=False)
                if isinstance(c, Tag)
                and "oj-ti-art" not in (c.get("class") or [])
                and "eli-title" not in (c.get("class") or [])
            ]
            full_text = _clean_text(" ".join(_extract_node_text(n) for n in body_nodes))
            if not full_text:
                continue

            if len(direct_tables) >= 5 or (len(full_text) > max_clause_chars and len(direct_tables) >= 2):
                article_chunks.extend(
                    _split_container_by_points(
                        container=art_div,
                        meta=meta,
                        chapter=chapter,
                        section=section,
                        article_num=article_num,
                        article_title=article_title,
                        para_num=None,
                    )
                )
            else:
                article_chunks.append(
                    _make_chunk(
                        meta=meta,
                        chapter=chapter,
                        section=section,
                        article_num=article_num,
                        article_title=article_title,
                        paragraph="full",
                        doc_id=f"{meta.code}_art{article_num}",
                        citation_label=f"{meta.short_name} Art. {article_num}",
                        text=full_text,
                    )
                )

        # Guarantee globally unique doc_id even on rare duplicate structures
        for ch in article_chunks:
            if ch.doc_id in seen_doc_ids:
                idx = 2
                while f"{ch.doc_id}_{idx}" in seen_doc_ids:
                    idx += 1
                ch = ch.model_copy(update={"doc_id": f"{ch.doc_id}_{idx}"})
            seen_doc_ids.add(ch.doc_id)
            chunks.append(ch)

    return chunks


def compute_corpus_stats(chunks: list[LegalChunk]) -> dict[str, object]:
    """Compute per-regulation and global summary statistics for parsed chunks."""
    by_reg: dict[str, list[LegalChunk]] = {}
    for ch in chunks:
        by_reg.setdefault(ch.regulation_code, []).append(ch)

    reg_stats: dict[str, object] = {}
    for code, reg_chunks in by_reg.items():
        lengths = sorted(c.char_count for c in reg_chunks)
        n = len(lengths)
        articles = {c.article_num for c in reg_chunks}
        chapters = {c.chapter for c in reg_chunks if c.chapter}
        sections = {c.section for c in reg_chunks if c.section}
        reg_stats[code] = {
            "regulation": reg_chunks[0].regulation,
            "articles": len(articles),
            "chapters": len(chapters),
            "sections": len(sections),
            "chunks": n,
            "char_min": lengths[0],
            "char_median": lengths[n // 2],
            "char_p95": lengths[min(n - 1, int(n * 0.95))],
            "char_max": lengths[-1],
        }

    all_lengths = sorted(c.char_count for c in chunks)
    total = len(all_lengths)
    return {
        "total_chunks": total,
        "total_articles": sum(len({c.article_num for c in v}) for v in by_reg.values()),
        "regulations": reg_stats,
        "global_char_distribution": {
            "min": all_lengths[0] if total else 0,
            "median": all_lengths[total // 2] if total else 0,
            "p95": all_lengths[min(total - 1, int(total * 0.95))] if total else 0,
            "max": all_lengths[-1] if total else 0,
        },
        "chunks_per_regulation": dict(Counter(c.regulation for c in chunks)),
    }


def parse_all_regulations(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    max_clause_chars: int = DEFAULT_MAX_CLAUSE_CHARS,
) -> tuple[list[LegalChunk], dict[str, object]]:
    """Parse all downloaded EUR-Lex HTML files and persist chunks.jsonl + corpus_stats.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_chunks: list[LegalChunk] = []

    for code, meta in REGULATIONS.items():
        html_path = raw_dir / f"{code}.html"
        if not html_path.exists():
            raise FileNotFoundError(
                f"Missing raw HTML for {meta.short_name}: {html_path}. Run scripts/ingest.py first."
            )
        html_content = html_path.read_text(encoding="utf-8")
        reg_chunks = parse_eurlex_html(html_content, meta=meta, max_clause_chars=max_clause_chars)
        all_chunks.extend(reg_chunks)

    chunks_path = output_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(chunk.model_dump_json() + "\n")

    stats = compute_corpus_stats(all_chunks)
    stats_path = output_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return all_chunks, stats


def load_chunks(chunks_path: Path | None = None) -> list[LegalChunk]:
    """Load parsed LegalChunk records from JSONL."""
    path = chunks_path or (PROCESSED_DATA_DIR / "chunks.jsonl")
    chunks: list[LegalChunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(LegalChunk.model_validate_json(line))
    return chunks
