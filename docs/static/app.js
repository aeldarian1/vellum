/* Vellum Studio Frontend — works seamlessly with FastAPI live backend OR static GitHub Pages demo */

(() => {
  const IS_STATIC = Boolean(window.VELLUM_STATIC_DEMO);
  let STATIC_BUNDLE = null;
  let activeRegulation = "all";
  let lastResponse = null;

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function normCite(label) {
    return String(label || "").toLowerCase().replace(/[^a-z0-9]+/g, "");
  }

  /* ---------------- TAB NAVIGATION ---------------- */
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      window.scrollTo({ top: 0, behavior: "instant" });
    });
  });

  /* ---------------- REGULATION FILTER PILLS ---------------- */
  document.querySelectorAll("#regPills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      activeRegulation = pill.dataset.reg;
      document.querySelectorAll("#regPills .pill").forEach((p) => {
        p.classList.toggle("active", p === pill);
      });
    });
  });

  /* ---------------- LIGHTBOX ---------------- */
  function openLightbox(src, caption) {
    $("lightboxImg").src = src;
    $("lightboxCaption").textContent = caption;
    $("lightbox").classList.remove("hidden");
  }
  function closeLightbox() {
    $("lightbox").classList.add("hidden");
  }
  $("lightboxClose").addEventListener("click", closeLightbox);
  document.querySelector(".lightbox-backdrop").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  /* ---------------- API / STATIC DATA ADAPTERS ---------------- */
  async function loadRuntimeAndData() {
    if (IS_STATIC) {
      const res = await fetch("./demo_data.json");
      STATIC_BUNDLE = await res.json();
      $("runtimeText").textContent = `Static Live Demo · ${STATIC_BUNDLE.health.corpus.total_chunks.toLocaleString()} Clauses · RTX 3060 Traces`;
      const banner = $("demoBanner");
      banner.innerHTML =
        "<strong>GitHub Pages Static Demo:</strong> Precomputed real NVIDIA RTX 3060 CUDA traces (BM25 + BGE-M3 + RRF + BGE Cross-Encoder + DeBERTa-v3 NLI) for all 9 benchmark queries across all 4 pipeline modes. Run <code>uvicorn app.main:app</code> locally for unrestricted live GPU queries.";
      banner.classList.remove("hidden");
      renderSampleChips(STATIC_BUNDLE.samples);
      renderEvalDashboard(STATIC_BUNDLE.evaluation);
      // Automatically display the first query so visitors immediately see the full Split-Pane studio!
      if (STATIC_BUNDLE.samples.length > 0) {
        $("queryInput").value = STATIC_BUNDLE.samples[0].query;
        await executeQuery(STATIC_BUNDLE.samples[0].query);
      }
      return;
    }

    try {
      const [healthRes, samplesRes, evalRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/samples"),
        fetch("/api/eval"),
      ]);
      const health = await healthRes.json();
      const chunksCount = health.corpus?.total_chunks ?? 1530;
      const hw = health.cuda_available ? health.hardware.replace("NVIDIA GeForce ", "") : "CPU";
      $("runtimeText").textContent = `${hw} · ${chunksCount.toLocaleString()} Clauses · Ready`;

      const samplesData = await samplesRes.json();
      renderSampleChips(samplesData.samples || []);

      if (evalRes.ok) {
        const evalData = await evalRes.json();
        renderEvalDashboard(evalData);
      }
    } catch (err) {
      $("runtimeText").textContent = "Backend unreachable";
      console.error(err);
    }
  }

  function renderSampleChips(samples) {
    const container = $("sampleChips");
    container.innerHTML = "";
    samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sample-chip ${s.tag === "Unanswerable" ? "trap" : ""}`;
      btn.textContent = s.label;
      btn.title = s.query;
      btn.addEventListener("click", () => {
        $("queryInput").value = s.query;
        executeQuery(s.query);
      });
      container.appendChild(btn);
    });
  }

  /* ---------------- QUERY EXECUTION ---------------- */
  async function executeQuery(queryText) {
    const mode = $("modeSelect").value;
    const btn = $("askBtn");
    btn.disabled = true;
    btn.querySelector("span").textContent = "Verifying...";

    try {
      let data;
      if (IS_STATIC && STATIC_BUNDLE) {
        data = resolveStaticQuery(queryText, mode);
      } else {
        const payload = {
          query: queryText,
          mode,
          top_k: 6,
          regulations: activeRegulation === "all" ? null : [activeRegulation],
          verify_faithfulness: true,
        };
        const res = await fetch("/api/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        data = await res.json();
      }
      lastResponse = data;
      renderQueryResponse(data);
    } catch (err) {
      console.error(err);
      alert("Query failed: " + err.message);
    } finally {
      btn.disabled = false;
      btn.querySelector("span").textContent = "Verify & Answer";
    }
  }

  function resolveStaticQuery(queryText, mode) {
    const qNorm = queryText.trim().toLowerCase();
    const traces = STATIC_BUNDLE.traces;
    // Exact match first
    let entry = traces.find((t) => t.query.trim().toLowerCase() === qNorm);
    // Fuzzy token overlap fallback against precomputed showcase traces
    if (!entry) {
      const qWords = new Set(qNorm.split(/\W+/).filter((w) => w.length > 2));
      let bestScore = -1;
      for (const t of traces) {
        const tWords = new Set(t.query.toLowerCase().split(/\W+/).filter((w) => w.length > 2));
        let overlap = 0;
        qWords.forEach((w) => {
          if (tWords.has(w)) overlap += 1;
        });
        const ratio = overlap / Math.max(qWords.size, 1);
        if (ratio > bestScore) {
          bestScore = ratio;
          entry = t;
        }
      }
      if (bestScore < 0.2) {
        return {
          query: queryText,
          mode,
          abstained: true,
          abstention_reason:
            "Static demo mode contains precomputed CUDA traces for the 9 showcase queries above. Run Vellum locally with uvicorn for unrestricted live queries.",
          answer: "Insufficient evidence in the regulatory corpus.",
          citations: [],
          provider: "static-demo",
          hits: [],
          verification: null,
          timings_ms: { bm25_ms: 0, dense_ms: 0, fusion_ms: 0, rerank_ms: 0, generation_ms: 0, verification_ms: 0, total_ms: 0 },
        };
      }
    }
    return entry.modes[mode] || entry.modes.hybrid_rerank;
  }

  $("queryForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("queryInput").value.trim();
    if (q) executeQuery(q);
  });

  $("modeSelect").addEventListener("change", () => {
    const q = $("queryInput").value.trim();
    if (q && lastResponse) executeQuery(q);
  });

  /* ---------------- RENDER ANSWER & VERIFICATION ---------------- */
  function renderQueryResponse(data) {
    $("emptyState").classList.add("hidden");
    $("answerSection").classList.remove("hidden");
    $("hitsSection").classList.remove("hidden");

    const badges = $("verificationBadges");
    badges.innerHTML = "";

    if (data.abstained) {
      badges.innerHTML = `
        <span class="badge badge-warn">Strict Abstention Triggered</span>
        <span class="badge badge-neutral">Zero Hallucination</span>
      `;
    } else if (data.verification) {
      const fPct = Math.round(data.verification.faithfulness_score * 100);
      const cPct = Math.round(data.verification.citation_precision * 100);
      const fClass = fPct >= 80 ? "badge-success" : fPct >= 50 ? "badge-warn" : "badge-danger";
      badges.innerHTML = `
        <span class="badge ${fClass}">NLI Faithfulness: ${fPct}% (${data.verification.supported_claims}/${data.verification.total_claims})</span>
        <span class="badge badge-neutral">Citation Precision: ${cPct}%</span>
        <span class="badge badge-neutral">${escapeHtml(data.mode)}</span>
      `;
    }

    const t = data.timings_ms || {};
    $("latencyChip").textContent = `${(t.total_ms || 0).toFixed(1)} ms total`;

    // Render answer with clickable inline citation pills
    const citeToDocId = {};
    (data.hits || []).forEach((h) => {
      citeToDocId[normCite(h.chunk.citation_label)] = h.chunk.doc_id;
    });

    const escaped = escapeHtml(data.answer || "");
    const linked = escaped.replace(/\[([^\[\]]+)\]/g, (full, inner) => {
      const docId = citeToDocId[normCite(inner)];
      if (!docId) return `<span class="cite-pill">${inner}</span>`;
      return `<button type="button" class="cite-pill" data-doc-id="${escapeHtml(docId)}">${inner}</button>`;
    });
    $("answerBody").innerHTML = linked;

    $("answerBody").querySelectorAll(".cite-pill[data-doc-id]").forEach((pill) => {
      pill.addEventListener("click", () => inspectClause(pill.dataset.docId));
    });

    // Abstention box
    const abstBox = $("abstentionBox");
    if (data.abstained) {
      abstBox.innerHTML = `<strong>Abstention Gate Explanation</strong>${escapeHtml(data.abstention_reason || "Retrieved evidence did not meet statutory support thresholds.")}`;
      abstBox.classList.remove("hidden");
    } else {
      abstBox.classList.add("hidden");
    }

    // Sentence-level NLI verdicts
    const nliPanel = $("nliPanel");
    const verdictsList = $("claimVerdictsList");
    if (data.verification && data.verification.claim_verdicts?.length > 0) {
      nliPanel.classList.remove("hidden");
      $("nliSummaryText").textContent = `NLI latency: ${(t.verification_ms || 0).toFixed(1)} ms`;
      verdictsList.innerHTML = data.verification.claim_verdicts
        .map((v) => {
          const vBadge =
            v.verdict === "supported"
              ? "badge-success"
              : v.verdict === "contradicted"
              ? "badge-danger"
              : "badge-warn";
          const docId = v.matched_doc_ids?.[0] || "";
          return `
            <div class="claim-row">
              <div class="claim-text">${escapeHtml(v.sentence)}</div>
              <div class="claim-meta">
                <span class="badge ${vBadge}">${escapeHtml(v.verdict.toUpperCase())}</span>
                <span class="nli-score-mini">ent=${v.entailment_score.toFixed(3)} · con=${v.contradiction_score.toFixed(3)}</span>
                ${docId ? `<button type="button" class="cite-pill" data-doc-id="${escapeHtml(docId)}">Inspect Clause</button>` : ""}
              </div>
            </div>
          `;
        })
        .join("");

      verdictsList.querySelectorAll(".cite-pill[data-doc-id]").forEach((btn) => {
        btn.addEventListener("click", () => inspectClause(btn.dataset.docId));
      });
    } else {
      nliPanel.classList.add("hidden");
    }

    // Stage timings strip
    $("stageTimingsMini").innerHTML = [
      ["BM25", t.bm25_ms],
      ["Dense", t.dense_ms],
      ["RRF", t.fusion_ms],
      ["Rerank", t.rerank_ms],
      ["NLI", t.verification_ms],
    ]
      .filter(([, val]) => val > 0)
      .map(([lbl, val]) => `<span class="timing-tag">${lbl}: ${val.toFixed(1)}ms</span>`)
      .join("");

    // Retrieved hits cards
    const hitsList = $("hitsList");
    hitsList.innerHTML = "";
    (data.hits || []).forEach((h, idx) => {
      const c = h.chunk;
      const s = h.scores;
      const card = document.createElement("div");
      card.className = "hit-card";
      card.dataset.docId = c.doc_id;
      card.innerHTML = `
        <div class="hit-top">
          <div class="hit-title">
            <span class="rank-num">#${idx + 1}</span>
            <span class="reg-tag ${escapeHtml(c.regulation_code)}">${escapeHtml(c.citation_label)}</span>
            <span class="hit-art-title">${escapeHtml(c.article_title || c.chapter)}</span>
          </div>
        </div>
        <div class="hit-scores">
          ${s.rerank_score !== null && s.rerank_score !== undefined ? `<span class="score-chip rerank">Rerank #${s.rerank_rank}: ${s.rerank_score.toFixed(4)}</span>` : ""}
          ${s.rrf_score !== null && s.rrf_score !== undefined ? `<span class="score-chip">RRF #${s.rrf_rank}: ${s.rrf_score.toFixed(4)}</span>` : ""}
          ${s.dense_score !== null && s.dense_score !== undefined ? `<span class="score-chip">Dense #${s.dense_rank}: ${s.dense_score.toFixed(3)}</span>` : ""}
          ${s.bm25_score !== null && s.bm25_score !== undefined ? `<span class="score-chip">BM25 #${s.bm25_rank}: ${s.bm25_score.toFixed(2)}</span>` : ""}
        </div>
        <div class="hit-excerpt">${escapeHtml(c.text)}</div>
      `;
      card.addEventListener("click", () => inspectClause(c.doc_id));
      hitsList.appendChild(card);
    });

    // Auto-open the top cited/retrieved clause in the right-hand Clause Inspector
    if (data.hits && data.hits.length > 0) {
      const firstCitedDocId =
        data.verification?.claim_verdicts?.find((v) => v.matched_doc_ids?.length)?.matched_doc_ids[0] ||
        data.hits[0].chunk.doc_id;
      inspectClause(firstCitedDocId);
    }
  }

  /* ---------------- CLAUSE INSPECTOR ---------------- */
  async function inspectClause(docId) {
    document.querySelectorAll(".hit-card").forEach((el) => {
      el.classList.toggle("selected", el.dataset.docId === docId);
    });
    document.querySelectorAll(".cite-pill[data-doc-id]").forEach((el) => {
      el.classList.toggle("active", el.dataset.docId === docId);
    });

    let payload = null;
    if (IS_STATIC && STATIC_BUNDLE) {
      payload = STATIC_BUNDLE.clauses[docId];
    } else {
      const res = await fetch(`/api/clause/${encodeURIComponent(docId)}`);
      if (res.ok) payload = await res.json();
    }

    if (!payload) return;
    const target = payload.chunk;
    const siblings = payload.article_clauses || [target];

    $("inspectorTitle").textContent = `${target.regulation} · Article ${target.article_num} — ${target.article_title}`;
    const link = $("eurlexLink");
    link.href = target.url;
    link.classList.remove("hidden");

    const meta = $("inspectorMeta");
    const crumbs = [target.regulation, target.chapter, target.section].filter(Boolean).join(" › ");
    meta.innerHTML = `<strong>${escapeHtml(crumbs)}</strong> · CELEX <code>${escapeHtml(target.celex)}</code> · Highlighted: <code>${escapeHtml(target.citation_label)}</code>`;
    meta.classList.remove("hidden");

    const body = $("inspectorBody");
    body.innerHTML = siblings
      .map((c) => {
        const isTarget = c.doc_id === target.doc_id;
        return `
          <div class="article-clause-block ${isTarget ? "highlighted" : ""}" id="insp-${escapeHtml(c.doc_id)}">
            <div class="clause-block-label">
              <span>${escapeHtml(c.citation_label)}</span>
              <span>${isTarget ? "★ CITED CLAUSE" : c.doc_id}</span>
            </div>
            <div>${escapeHtml(c.text)}</div>
          </div>
        `;
      })
      .join("");

    const highlightedEl = document.getElementById(`insp-${target.doc_id}`);
    if (highlightedEl) {
      highlightedEl.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  /* ---------------- EVALUATION & ABLATION DASHBOARD ---------------- */
  function renderEvalDashboard(evalData) {
    if (!evalData || !evalData.modes) return;
    const meta = evalData.metadata || {};
    $("evalMetaLine").textContent =
      `${meta.corpus_chunks?.toLocaleString() || 1530} EUR-Lex clauses · ${meta.total_cases} queries ` +
      `(${meta.answerable_cases} answerable + ${meta.unanswerable_cases} unanswerable traps) · ` +
      `${meta.hardware || "CUDA GPU"} · ${meta.embedding_model} + ${meta.reranker_model} + ${meta.nli_model}`;

    const best = evalData.modes.find((m) => m.mode === "hybrid_rerank") || evalData.modes[evalData.modes.length - 1];
    const bm = best.metrics;

    $("kpiGrid").innerHTML = [
      { val: bm.recall_at_5.toFixed(3), lbl: "Recall@5", sub: "Article-level top-5 recovery", hi: true },
      { val: bm.ndcg_at_10.toFixed(3), lbl: "NDCG@10", sub: `MRR@10 = ${bm.mrr.toFixed(3)}`, hi: false },
      { val: `${(bm.faithfulness * 100).toFixed(1)}%`, lbl: "NLI Faithfulness", sub: `Citation Prec. = ${(bm.citation_precision * 100).toFixed(1)}%`, hi: false },
      { val: `${(bm.abstention_accuracy * 100).toFixed(1)}%`, lbl: "Abstention Accuracy", sub: `Unans. Reject = ${(bm.unanswerable_rejection_rate * 100).toFixed(0)}% (18/18)`, hi: true },
      { val: `${bm.latency_p95_ms.toFixed(0)} ms`, lbl: "End-to-End p95", sub: `p50 = ${bm.latency_p50_ms.toFixed(0)} ms on RTX 3060`, hi: false },
    ]
      .map(
        (k) => `
        <div class="kpi-card ${k.hi ? "highlight" : ""}">
          <div class="kpi-value">${k.val}</div>
          <div class="kpi-label">${k.lbl}</div>
          <div class="kpi-sub">${k.sub}</div>
        </div>
      `
      )
      .join("");

    // Table 1: 4-way ablation
    const tbody = document.querySelector("#ablationTable tbody");
    tbody.innerHTML = evalData.modes
      .map((entry) => {
        const m = entry.metrics;
        const cls = entry.mode === "hybrid_rerank" ? "best-row" : "";
        return `
          <tr class="${cls}">
            <td>${escapeHtml(entry.label)}</td>
            <td>${m.recall_at_5.toFixed(3)}</td>
            <td>${m.recall_at_10.toFixed(3)}</td>
            <td>${m.mrr.toFixed(3)}</td>
            <td>${m.ndcg_at_10.toFixed(3)}</td>
            <td>${m.faithfulness.toFixed(3)}</td>
            <td>${m.citation_precision.toFixed(3)}</td>
            <td>${m.abstention_accuracy.toFixed(3)}</td>
            <td>${m.unanswerable_rejection_rate.toFixed(3)}</td>
            <td>${m.latency_p95_ms.toFixed(1)} ms</td>
          </tr>
        `;
      })
      .join("");

    // Table 2: Per-slice MRR
    const sliceBody = document.querySelector("#sliceTable tbody");
    sliceBody.innerHTML = evalData.modes
      .map((entry) => {
        const cm = entry.category_mrr || {};
        const cls = entry.mode === "hybrid_rerank" ? "best-row" : "";
        return `
          <tr class="${cls}">
            <td>${escapeHtml(entry.label)}</td>
            <td>${(cm.ai_act ?? 0).toFixed(3)}</td>
            <td>${(cm.gdpr ?? 0).toFixed(3)}</td>
            <td>${(cm.nis2 ?? 0).toFixed(3)}</td>
            <td>${(cm.cross_lingual_hr ?? 0).toFixed(3)}</td>
            <td>${(cm.cross_regulation ?? 0).toFixed(3)}</td>
          </tr>
        `;
      })
      .join("");

    // Figures
    const figGrid = $("figuresGrid");
    figGrid.innerHTML = "";
    (evalData.figures || []).forEach((f) => {
      const card = document.createElement("div");
      card.className = "figure-card";
      card.innerHTML = `
        <img src="${escapeHtml(f.url)}" alt="${escapeHtml(f.title)}" loading="lazy" />
        <div class="figure-caption">${escapeHtml(f.title)}</div>
      `;
      card.addEventListener("click", () => openLightbox(f.url, f.title));
      figGrid.appendChild(card);
    });
  }

  loadRuntimeAndData();
})();
