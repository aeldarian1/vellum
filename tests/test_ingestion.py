"""Unit tests for EUR-Lex structure-aware legal parsing and corpus integrity."""

from __future__ import annotations

from pathlib import Path

import pytest

from vellum.config import PROCESSED_DATA_DIR, REGULATIONS
from vellum.ingestion.parser import compute_corpus_stats, load_chunks, parse_eurlex_html

SAMPLE_EURLEX_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<body>
  <div id="enc_1" class="eli-subdivision">
    <div id="cpt_IV">
      <p class="oj-ti-section-1">CHAPTER&#160;IV</p>
      <div id="cpt_IV.tit_1" class="eli-title">
        <p class="oj-ti-section-2">Controller and processor</p>
      </div>
      <div id="cpt_IV.sct_2">
        <p class="oj-ti-section-1">Section&#160;2</p>
        <div id="cpt_IV.sct_2.tit_1" class="eli-title">
          <p class="oj-ti-section-2">Security of personal data</p>
        </div>
        <div id="art_33" class="eli-subdivision">
          <p class="oj-ti-art">Article&#160;33</p>
          <div id="art_33.tit_1" class="eli-title">
            <p class="oj-sti-art">Notification of a personal data breach<a class="oj-note-tag" href="#ntc1">(1)</a></p>
          </div>
          <div id="033.001">
            <p class="oj-normal">1.&#160;In the case of a personal data breach, the controller shall notify within 72 hours.</p>
          </div>
          <div id="033.002">
            <p class="oj-normal">2.&#160;The processor shall notify the controller without undue delay.</p>
          </div>
        </div>
      </div>
    </div>
    <div id="cpt_I">
      <p class="oj-ti-section-1">CHAPTER&#160;I</p>
      <div id="cpt_I.tit_1" class="eli-title">
        <p class="oj-ti-section-2">General provisions</p>
      </div>
      <div id="art_4" class="eli-subdivision">
        <p class="oj-ti-art">Article&#160;4</p>
        <div id="art_4.tit_1" class="eli-title">
          <p class="oj-sti-art">Definitions</p>
        </div>
        <p class="oj-normal">For the purposes of this Regulation:</p>
        <table><tbody><tr><td>(1)</td><td>'personal data' means any information relating to an identified natural person;</td></tr></tbody></table>
        <table><tbody><tr><td>(2)</td><td>'processing' means any operation performed on personal data;</td></tr></tbody></table>
        <table><tbody><tr><td>(3)</td><td>'profiling' means automated processing of personal data;</td></tr></tbody></table>
        <table><tbody><tr><td>(4)</td><td>'controller' means the body determining purposes and means;</td></tr></tbody></table>
        <table><tbody><tr><td>(5)</td><td>'processor' means the body processing on behalf of the controller.</td></tr></tbody></table>
      </div>
      <div id="art_99" class="eli-subdivision">
        <p class="oj-ti-art">Article&#160;99</p>
        <div id="art_99.tit_1" class="eli-title">
          <p class="oj-sti-art">Entry into force</p>
        </div>
        <p class="oj-normal">This Regulation shall enter into force on the twentieth day following publication.</p>
      </div>
    </div>
  </div>
</body>
</html>
"""


def test_parse_preserves_hierarchy_and_strips_footnotes() -> None:
    chunks = parse_eurlex_html(SAMPLE_EURLEX_XHTML, meta=REGULATIONS["gdpr"])
    by_id = {c.doc_id: c for c in chunks}

    assert "gdpr_art33_p1" in by_id
    assert "gdpr_art33_p2" in by_id
    c1 = by_id["gdpr_art33_p1"]
    assert c1.regulation == "GDPR"
    assert c1.chapter == "CHAPTER IV — Controller and processor"
    assert c1.section == "Section 2 — Security of personal data"
    assert c1.article_num == "33"
    assert c1.article_title == "Notification of a personal data breach"
    assert "(1)" not in c1.article_title
    assert c1.citation_label == "GDPR Art. 33 §1"
    assert "72 hours" in c1.text
    assert c1.url.endswith("#art_33")
    assert "Article 33" in c1.context_text


def test_parse_splits_definition_articles_with_lead_in() -> None:
    chunks = parse_eurlex_html(SAMPLE_EURLEX_XHTML, meta=REGULATIONS["gdpr"])
    def_chunks = [c for c in chunks if c.article_num == "4"]
    assert len(def_chunks) == 5
    assert def_chunks[0].doc_id == "gdpr_art4_pt1"
    assert def_chunks[0].citation_label == "GDPR Art. 4(1)"
    assert def_chunks[0].text.startswith("For the purposes of this Regulation: (1)")


def test_parse_handles_unnumbered_single_block_article() -> None:
    chunks = parse_eurlex_html(SAMPLE_EURLEX_XHTML, meta=REGULATIONS["gdpr"])
    art99 = [c for c in chunks if c.article_num == "99"]
    assert len(art99) == 1
    assert art99[0].doc_id == "gdpr_art99"
    assert art99[0].paragraph == "full"
    assert art99[0].citation_label == "GDPR Art. 99"


def test_compute_corpus_stats_counts() -> None:
    chunks = parse_eurlex_html(SAMPLE_EURLEX_XHTML, meta=REGULATIONS["gdpr"])
    stats = compute_corpus_stats(chunks)
    assert stats["total_chunks"] == len(chunks)
    assert stats["total_articles"] == 3


@pytest.mark.skipif(
    not (PROCESSED_DATA_DIR / "chunks.jsonl").exists(),
    reason="Processed EUR-Lex corpus not built yet",
)
def test_real_eurlex_corpus_completeness() -> None:
    chunks = load_chunks(Path(PROCESSED_DATA_DIR / "chunks.jsonl"))
    doc_ids = [c.doc_id for c in chunks]
    assert len(doc_ids) == len(set(doc_ids)), "doc_id values must be globally unique"

    by_reg = {}
    for c in chunks:
        by_reg.setdefault(c.regulation_code, set()).add(c.article_num)

    # Exact statutory article counts for EU AI Act (113), GDPR (99), and NIS2 (46)
    assert len(by_reg["ai_act"]) == 113
    assert len(by_reg["gdpr"]) == 99
    assert len(by_reg["nis2"]) == 46
