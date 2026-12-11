/* Enterprise Search RAG — Interactive Walkthrough, Live Workbench & Benchmark Loader */

(function () {
  "use strict";

  const ALL_SOURCES = ["slack", "email", "jira", "confluence", "drive"];
  const SOURCE_LABELS = {
    slack: "Slack",
    email: "Email",
    jira: "Jira",
    confluence: "Confluence",
    drive: "Drive",
    multi_source: "Multi-Source",
  };

  const PRESET_QUERIES = [
    {
      label: "Drive · Shiproom rollback TTR",
      source: "drive",
      query: "In the internal shiproom runner notes, what is the target time-to-recover threshold for a verified rollback in staging?",
    },
    {
      label: "Slack · Meme tagging rule",
      source: "slack",
      query: "In the team chat about posting jokes when an AI makes things up in production, what tagging requirement did someone propose for the memes?",
    },
    {
      label: "Email · EdgePath Year 1 pricing",
      source: "email",
      query: "In the EdgePath evaluation email thread, what alternative Year 1 pricing package did Redwood propose instead of matching the competitor's 50 percent first-year discount and migration credit?",
    },
    {
      label: "Jira · VPN blackhole root cause",
      source: "jira",
      query: "What caused the intermittent VPN connectivity blackholes and duplicate IP warnings, and what fix resolved them?",
    },
    {
      label: "Multi-Source · Trident Private VPC",
      source: "multi_source",
      query: "For the Trident Financial Private VPC deal, what is our approved stance on US-only data residency and 7-year audit log retention/export, and which evidence pack artifacts should we share (and how) to back it up?",
    },
  ];

  const WALKTHROUGH_STEPS = [
    {
      stage: "STAGE 1 OF 5 · SOURCE-AWARE INGESTION",
      badge: "STEP 1 / 5",
      kicker: "STAGE 1 · src/enterprise_search/ingestion.py",
      title: "Keep every tool's native structure intact",
      caption: "Source-aware chunking parses Slack, Email, Jira, Confluence, and Drive natively and stamps metadata onto every chunk.",
      desc: "Slack messages, email threads, Jira tickets, and Drive specs all organize facts differently. A fixed 512-character window cuts right through sentences and throws away the title.",
      bullets: [
        "Slack splits on speaker turns and keeps the #channel header on every chunk.",
        "Email splits on message boundaries and preserves From, To, Subject, and Date.",
        "Jira, Confluence, and Drive split on headings while keeping ticket keys and page titles.",
      ],
      highlight: ["box-ingest"],
      flows: ["flow-1-2a", "flow-1-2b"],
      code: `def _format_source_header(doc: EnterpriseDocument, section_hint: str) -> str:
    if doc.source == "slack":
        return f"[SOURCE: SLACK | CHANNEL: {doc.metadata['channel']} | PARTICIPANTS: {doc.metadata.get('participants', '')}]"
    if doc.source == "jira":
        return f"[SOURCE: JIRA | TICKET: {doc.metadata['ticket_key']} | TITLE: {doc.title} | STATUS: {doc.metadata['status']}]"
    if doc.source == "drive":
        return f"[SOURCE: GOOGLE DRIVE | DOCUMENT: {doc.title} | SECTION: {section_hint}]"

# Every chunk embeds both its structured header AND its clean body text:
indexed_text = f"{header}\\n{body}"`,
    },
    {
      stage: "STAGE 2 OF 5 · DUAL DENSE + SPARSE INDEXING",
      badge: "STEP 2 / 5",
      kicker: "STAGE 2 · src/enterprise_search/index.py",
      title: "Pair Titan Embed V2 semantics with Okapi BM25 keywords",
      caption: "Titan V2 captures paraphrases like 'time-to-recover', while Okapi BM25 locks onto exact terms like 'shiproom runner' and ticket keys.",
      desc: "Dense embeddings excel at intent but blur company acronyms and ticket IDs. Running BM25 in parallel catches exact identifiers in single-digit milliseconds (4.4 ms p50).",
      bullets: [
        "Dense branch embeds queries via AWS Bedrock amazon.titan-embed-text-v2:0 (512-dim, L2-normalized).",
        "Sparse branch runs Okapi BM25 (k1=1.5, b=0.75) with an identifier-preserving tokenizer.",
        "Source filters apply inside both retrievers before ranking so Slack-only queries stay scoped.",
      ],
      highlight: ["box-dense", "box-bm25"],
      flows: ["flow-1-2a", "flow-1-2b", "flow-2-3a", "flow-2-3b"],
      code: `# Preserve dotted metrics & ticket keys like RED-204 or stream.timebox_finalized
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")

dense_hits = self.dense.search(query_vector, top_k=60, sources=src_set)
bm25_hits  = self.bm25.search(query, top_k=60, sources=src_set)`,
    },
    {
      stage: "STAGE 3 OF 5 · RECIPROCAL RANK FUSION (k=60)",
      badge: "STEP 3 / 5",
      kicker: "STAGE 3 · src/enterprise_search/index.py",
      title: "Fuse both rankings without brittle score normalization",
      caption: "RRF (k=60) merges cosine similarity and BM25 ranks, lifting source-aware Recall@5 from 97.5% to 98.3% and Precision@5 to 95.6%.",
      desc: "Cosine similarity lives on [-1, 1] while BM25 scores are unbounded. Reciprocal Rank Fusion sidesteps raw score scaling by summing 1 / (60 + rank) from each branch.",
      bullets: [
        "Documents ranked highly by both Titan V2 and BM25 jump straight to the top.",
        "Passes top-15 chunks (up to 4 per document) forward so long email threads keep every reply.",
        "Reaches 98.3% Recall@5 and 95.8% MRR@5 on the source-aware index.",
      ],
      highlight: ["box-rrf"],
      flows: ["flow-2-3a", "flow-2-3b", "flow-3-4"],
      code: `def reciprocal_rank_fusion(dense_hits, bm25_hits, k: int = 60):
    rrf = {}
    for rank, (idx, _) in enumerate(dense_hits, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k + rank)
    for rank, (idx, _) in enumerate(bm25_hits, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(rrf.items(), key=lambda x: x[1], reverse=True)`,
    },
    {
      stage: "STAGE 4 OF 5 · CROSS-ENCODER RERANKING",
      badge: "STEP 4 / 5",
      kicker: "STAGE 4 · src/enterprise_search/reranker.py",
      title: "Rescore the top-15 candidates with query-focused windows",
      caption: "An ONNX MiniLM cross-encoder reads the query alongside each chunk, promoting the exact answer-bearing paragraph into top-5.",
      desc: "Bi-encoders embed the query and chunk separately. A cross-encoder attends across both texts together, surfacing the exact checklist item or resolution comment.",
      bullets: [
        "Extracts a query-aligned 900-char window so MiniLM's 512-token limit never clips the answer.",
        "Blends calibrated cross-encoder probability with the RRF rank prior to keep exact acronyms.",
        "Allows up to 3 chunks per doc in top-5; combined with cited prompting, end-to-end factuality rises from 71.4% to 76.2%.",
      ],
      highlight: ["box-rerank"],
      flows: ["flow-3-4", "flow-4-5"],
      code: `passages = [self._focused_window(query, c.text, max_chars=900) for c in candidates]
logits = list(self._model.rerank(query, passages))

# Calibrated fusion of cross-encoder probability + RRF rank prior
prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(logit)))))
blended = 0.45 * prob + 0.35 * rank_blend_norm + 0.20 * rrf_norm`,
    },
    {
      stage: "STAGE 5 OF 5 · CITED GENERATION & VERIFICATION",
      badge: "STEP 5 / 5",
      kicker: "STAGE 5 · src/enterprise_search/generator.py",
      title: "Enforce inline [dsid_...] citations and verify every tag",
      caption: "Claude Haiku 4.5 cites exact retrieved doc IDs on every claim, and a deterministic verifier checks every tag and sentence overlap.",
      desc: "Instead of trusting the model to stay grounded, a deterministic post-check parses every [dsid_...] tag against the top-5 context and measures lexical claim support.",
      bullets: [
        "100% valid citation rate across all 60 evaluated questions (zero IDs outside the retrieved set).",
        "Faithfulness rises from 92.8% to 97.5% as judged by Claude Sonnet 4.6.",
        "Refuses cleanly with 'Insufficient evidence' when retrieved sources lack the answer.",
      ],
      highlight: ["box-gen"],
      flows: ["flow-4-5"],
      code: `def verify_citations(answer: str, retrieved_chunks: list[RetrievedChunk]) -> CitationCheck:
    retrieved_map = {c.doc_id: c.text for c in retrieved_chunks}
    cited = list(dict.fromkeys(CITATION_RE.findall(answer)))
    valid   = [cid for cid in cited if cid in retrieved_map]
    invalid = [cid for cid in cited if cid not in retrieved_map]
    # Check sentence coverage + token overlap against each cited chunk
    return CitationCheck(valid_cited_doc_ids=valid, invalid_cited_doc_ids=invalid, ...)`,
    },
  ];

  // State
  let benchData = null;
  let simIndex = 0;
  let simTimer = null;
  let zoomLevel = 100;
  let activeSources = new Set(ALL_SOURCES);
  let activeMode = "hybrid_rerank";
  let lastSearchResults = [];
  let activeController = null;
  let lastFocusedBeforeModal = null;

  // Helpers
  const $ = (id) => document.getElementById(id);
  const pct = (v) => (v == null ? "—" : (Math.round(Number(v) * 1000) / 10).toFixed(1) + "%");
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  // Theme Toggle
  function initTheme() {
    const btn = $("theme-toggle");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      btn.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    });
  }

  // Tabs & Excalidraw Zoom
  function initArchTabs() {
    const tabFlow = $("tab-flow");
    const tabExcal = $("tab-excal");
    const panelFlow = $("panel-flow");
    const panelExcal = $("panel-excal");
    const zoomControls = $("excal-zoom-controls");
    const img = $("excal-img");
    const zoomPct = $("zoom-pct");

    function setTab(which) {
      const isFlow = which === "flow";
      tabFlow.classList.toggle("active", isFlow);
      tabExcal.classList.toggle("active", !isFlow);
      tabFlow.setAttribute("aria-selected", String(isFlow));
      tabExcal.setAttribute("aria-selected", String(!isFlow));
      panelFlow.style.display = isFlow ? "block" : "none";
      panelExcal.style.display = isFlow ? "none" : "block";
      zoomControls.style.display = isFlow ? "none" : "flex";
    }

    tabFlow.addEventListener("click", () => setTab("flow"));
    tabExcal.addEventListener("click", () => setTab("excal"));

    function setZoom(val) {
      zoomLevel = Math.max(60, Math.min(180, val));
      img.style.transform = `scale(${zoomLevel / 100})`;
      zoomPct.textContent = `${zoomLevel}%`;
    }
    $("btn-zoom-in").addEventListener("click", () => setZoom(zoomLevel + 20));
    $("btn-zoom-out").addEventListener("click", () => setZoom(zoomLevel - 20));
    zoomPct.addEventListener("click", () => setZoom(100));
  }

  // Interactive SVG Walkthrough
  function buildWalkthroughDots() {
    const dotsWrap = $("sim-dots");
    dotsWrap.innerHTML = "";
    WALKTHROUGH_STEPS.forEach((_, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sim-dot";
      btn.dataset.simdot = String(i);
      btn.setAttribute("aria-label", `Go to step ${i + 1}`);
      btn.addEventListener("click", () => {
        stopPlay();
        renderWalkthrough(i);
      });
      dotsWrap.appendChild(btn);
    });
  }

  function renderWalkthrough(idx) {
    simIndex = (idx + WALKTHROUGH_STEPS.length) % WALKTHROUGH_STEPS.length;
    const step = WALKTHROUGH_STEPS[simIndex];

    $("sim-stage-label").textContent = step.stage;
    $("sim-badge").textContent = step.badge;
    $("sim-caption").textContent = step.caption;
    $("wt-kicker").textContent = step.kicker;
    $("wt-title").textContent = step.title;
    $("wt-desc").textContent = step.desc;
    $("wt-bullets").innerHTML = step.bullets.map((b) => `<li>${esc(b)}</li>`).join("");
    $("wt-code").textContent = step.code;

    const allBoxes = ["box-ingest", "box-dense", "box-bm25", "box-rrf", "box-rerank", "box-gen"];
    for (const id of allBoxes) {
      const el = $(id);
      if (!el) continue;
      const isHit = step.highlight.includes(id);
      el.setAttribute("stroke", isHit ? "#0F766E" : "#0F172A");
      el.setAttribute("stroke-width", isHit ? "4" : "2");
      el.setAttribute("opacity", isHit ? "1" : "0.58");
    }

    const allFlows = ["flow-1-2a", "flow-1-2b", "flow-2-3a", "flow-2-3b", "flow-3-4", "flow-4-5"];
    for (const id of allFlows) {
      const el = $(id);
      if (!el) continue;
      const active = step.flows.includes(id);
      el.setAttribute("stroke", active ? "#0F766E" : "#94A3B8");
      el.setAttribute("marker-end", active ? "url(#arr-teal)" : "url(#arr-ink)");
      el.classList.toggle("svg-flow-active", active);
    }

    $("sim-dots").querySelectorAll(".sim-dot").forEach((dot, i) => {
      dot.classList.toggle("active", i === simIndex);
      dot.setAttribute("aria-pressed", String(i === simIndex));
    });
  }

  function stopPlay() {
    if (simTimer) {
      clearInterval(simTimer);
      simTimer = null;
      $("sim-play-btn").textContent = "Play";
    }
  }

  function initWalkthrough() {
    buildWalkthroughDots();
    $("sim-prev-btn").addEventListener("click", () => {
      stopPlay();
      renderWalkthrough(simIndex - 1);
    });
    $("sim-next-btn").addEventListener("click", () => {
      stopPlay();
      renderWalkthrough(simIndex + 1);
    });
    $("sim-reset-btn").addEventListener("click", () => {
      stopPlay();
      renderWalkthrough(0);
    });
    $("sim-play-btn").addEventListener("click", () => {
      if (simTimer) {
        stopPlay();
        return;
      }
      if (simIndex >= WALKTHROUGH_STEPS.length - 1) {
        renderWalkthrough(0);
      }
      $("sim-play-btn").textContent = "Pause";
      simTimer = setInterval(() => {
        if (simIndex >= WALKTHROUGH_STEPS.length - 1) {
          stopPlay();
        } else {
          renderWalkthrough(simIndex + 1);
        }
      }, 2600);
    });
    renderWalkthrough(0);
  }

  // Accessible Document Modal
  function closeDocModal() {
    const backdrop = $("doc-modal-backdrop");
    backdrop.classList.remove("open");
    if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === "function") {
      lastFocusedBeforeModal.focus();
      lastFocusedBeforeModal = null;
    }
  }

  function openDocModal(docId, fallbackChunk) {
    lastFocusedBeforeModal = document.activeElement;
    const backdrop = $("doc-modal-backdrop");
    const badge = $("doc-modal-source");
    const src = fallbackChunk ? fallbackChunk.source : "";

    $("doc-modal-id").textContent = docId;
    $("doc-modal-title").textContent = fallbackChunk ? fallbackChunk.title : "Loading document...";
    badge.textContent = src ? (SOURCE_LABELS[src] || src) : "DOCUMENT";
    badge.className = src ? `tag src-${src}` : "tag tag-accent";
    $("doc-modal-meta").textContent = "Fetching full EnterpriseRAG-Bench document...";
    $("doc-modal-content").textContent = fallbackChunk ? fallbackChunk.text : "";
    backdrop.classList.add("open");
    $("doc-modal-close").focus();

    fetch(`/api/documents/${encodeURIComponent(docId)}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((doc) => {
        $("doc-modal-title").textContent = doc.title || docId;
        const resolvedSrc = doc.source || "doc";
        badge.textContent = SOURCE_LABELS[resolvedSrc] || resolvedSrc;
        badge.className = `tag src-${resolvedSrc}`;
        const metaPairs = Object.entries(doc.metadata || {})
          .filter(([k]) => !["doc_id", "raw_source"].includes(k))
          .map(([k, v]) => `${k}: ${v}`);
        $("doc-modal-meta").textContent = metaPairs.join(" · ") || "EnterpriseRAG-Bench record";
        $("doc-modal-content").textContent = doc.content || "";
      })
      .catch(() => {
        if (fallbackChunk) {
          $("doc-modal-meta").textContent = "Showing retrieved passage preview.";
        } else {
          $("doc-modal-title").textContent = docId;
          $("doc-modal-meta").textContent = "Full document could not be loaded from the API.";
        }
      });
  }

  function initModal() {
    const backdrop = $("doc-modal-backdrop");
    $("doc-modal-close").addEventListener("click", closeDocModal);
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeDocModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && backdrop.classList.contains("open")) {
        closeDocModal();
      }
    });
  }

  // Safe Escape-First Markdown + Citation Pill Renderer
  function renderAnswerWithCitations(answerText, results) {
    const byId = new Map(results.map((r) => [r.doc_id, r]));
    let html = esc(answerText || "No answer returned.");
    // Headings (## / #)
    html = html.replace(/^#{1,3}\s+(.+)$/gm, "<strong>$1</strong>");
    // Bold (**text**) and inline code (`code`)
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Clickable inline [dsid_...] pills
    html = html.replace(/\[(dsid_[a-zA-Z0-9]+)\]/g, (_, docId) => {
      const hit = byId.get(docId);
      const label = hit ? `${SOURCE_LABELS[hit.source] || hit.source} · ${docId.slice(0, 12)}` : docId.slice(0, 14);
      return `<button type="button" class="cite-pill" data-cite-doc="${esc(docId)}" title="Inspect ${esc(docId)}">${esc(label)}</button>`;
    });
    return html;
  }

  function renderSearchResponse(data) {
    lastSearchResults = data.results || [];
    $("wb-results").style.display = "grid";

    const mode = data.mode || "hybrid_rerank";
    const modeLabels = {
      hybrid_rerank: "HYBRID + LEXICAL RESCORE (LIVE)",
      baseline_vector: "BASELINE VECTOR-ONLY (FIXED-512)",
      hybrid_rrf: "HYBRID RRF (k=60)",
    };
    const modeBadge = $("res-mode-badge");
    modeBadge.textContent = modeLabels[mode] || mode.toUpperCase();
    modeBadge.className = mode === "baseline_vector" ? "tag tag-fail" : "tag tag-accent";

    const c = data.citations || {};
    const citeBadge = $("res-cite-badge");
    if (mode === "baseline_vector") {
      citeBadge.textContent = "UNVERIFIED BASELINE";
      citeBadge.className = "tag tag-fail";
    } else if (c.all_citations_valid && (c.valid_cited_doc_ids || []).length > 0 && Number(c.grounding_score || 0) >= 0.5) {
      citeBadge.textContent = `VERIFIED · ${(Math.round(Number(c.grounding_score || 0) * 100))}% GROUNDED`;
      citeBadge.className = "tag tag-pass";
    } else if (c.all_citations_valid && String(data.answer || "").toLowerCase().includes("insufficient evidence")) {
      citeBadge.textContent = "GROUNDED REFUSAL";
      citeBadge.className = "tag tag-pass";
    } else {
      citeBadge.textContent = `CHECK CITATIONS · ${(Math.round(Number(c.grounding_score || 0) * 100))}%`;
      citeBadge.className = "tag tag-amber";
    }

    const ansEl = $("res-answer");
    ansEl.innerHTML = renderAnswerWithCitations(data.answer, lastSearchResults);
    ansEl.querySelectorAll("[data-cite-doc]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const did = btn.dataset.citeDoc;
        document.querySelectorAll(".source-card").forEach((el) => {
          el.classList.toggle("highlighted", el.dataset.docId === did);
        });
        const hit = lastSearchResults.find((r) => r.doc_id === did);
        openDocModal(did, hit);
      });
    });

    const t = data.timings || {};
    const retLabel = mode === "hybrid_rerank" ? "Retrieve + Rescore" : "Retrieve";
    const retMs = Number(t.retrieve_ms || 0) + Number(t.rerank_ms || 0);
    $("res-timings").innerHTML = `
      <div class="timing-box"><div class="timing-k">Titan Embed</div><div class="timing-v">${esc(Number(t.embed_ms || 0).toFixed(0))} ms</div></div>
      <div class="timing-box"><div class="timing-k">${esc(retLabel)}</div><div class="timing-v">${esc(retMs.toFixed(1))} ms</div></div>
      <div class="timing-box"><div class="timing-k">Haiku 4.5 Gen</div><div class="timing-v">${esc(Number(t.generate_ms || 0).toFixed(0))} ms</div></div>
      <div class="timing-box"><div class="timing-k">Total E2E</div><div class="timing-v">${esc(Number(t.total_ms || 0).toFixed(0))} ms</div></div>
    `;

    $("res-verify-note").innerHTML =
      `<strong>Citation Verifier:</strong> ${esc((c.valid_cited_doc_ids || []).length)} valid doc IDs cited · ` +
      `${esc((c.invalid_cited_doc_ids || []).length)} IDs not in retrieved set · ` +
      `${esc(c.cited_sentences || 0)}/${esc(c.total_sentences || 0)} factual sentences cited · ` +
      `Chunker: <code>${esc(data.chunking_strategy)}</code> · Rescorer: <code>${esc(data.reranker_model || "none")}</code>`;

    const srcWrap = $("res-sources");
    if (!lastSearchResults.length) {
      srcWrap.innerHTML = `<div class="card">No matching documents found for the selected sources.</div>`;
      return;
    }

    srcWrap.innerHTML = lastSearchResults
      .map((r) => {
        const scoreBits = [];
        if (r.rerank_score != null) scoreBits.push(`rescore=${Number(r.rerank_score).toFixed(3)}`);
        if (r.rrf_score != null) scoreBits.push(`rrf=${Number(r.rrf_score).toFixed(4)}`);
        if (r.dense_score != null) scoreBits.push(`cosine=${Number(r.dense_score).toFixed(3)}`);
        if (r.bm25_score != null) scoreBits.push(`bm25=${Number(r.bm25_score).toFixed(2)}`);
        const cited = (c.valid_cited_doc_ids || []).includes(r.doc_id);
        return `
          <div class="source-card ${cited ? "highlighted" : ""}" data-doc-id="${esc(r.doc_id)}" tabindex="0" role="button">
            <div class="source-card-head">
              <div>
                <span class="tag src-${esc(r.source)}">${esc(SOURCE_LABELS[r.source] || r.source)}</span>
                <span class="mono" style="font-size:0.66rem;color:var(--ink-muted);margin-left:0.35rem;">#${esc(r.rank)} · ${esc(r.doc_id.slice(0, 14))}</span>
              </div>
              ${cited ? `<span class="tag tag-pass">CITED</span>` : ""}
            </div>
            <div class="source-card-title">${esc(r.title)}</div>
            <div class="source-card-snippet">${esc(r.snippet)}</div>
            <div class="source-card-scores">${scoreBits.map((s) => `<span>${esc(s)}</span>`).join(" · ")}</div>
          </div>
        `;
      })
      .join("");

    srcWrap.querySelectorAll(".source-card").forEach((card, idx) => {
      const open = () => openDocModal(card.dataset.docId, lastSearchResults[idx]);
      card.addEventListener("click", open);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      });
    });
  }

  async function runLiveSearch(queryOverride) {
    const input = $("search-input");
    if (queryOverride) input.value = queryOverride;
    const query = input.value.trim();
    if (!query) return;

    const selectedSources = Array.from(activeSources);
    if (!selectedSources.length) {
      $("wb-status").textContent = "Select at least one enterprise source (Slack, Email, Jira, Confluence, or Drive).";
      return;
    }

    if (activeController) {
      activeController.abort();
    }
    const controller = new AbortController();
    activeController = controller;

    const btn = $("search-submit-btn");
    btn.disabled = true;
    btn.textContent = "Searching...";
    $("wb-status").textContent = `Querying live AWS Bedrock (${activeMode}) across ${selectedSources.join(", ")}...`;

    try {
      const resp = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          query,
          mode: activeMode,
          sources: selectedSources,
          top_k: 5,
          generate_answer: true,
        }),
      });
      const rawText = await resp.text();
      let payload = null;
      try {
        payload = rawText ? JSON.parse(rawText) : {};
      } catch {
        throw new Error(`HTTP ${resp.status} (non-JSON response)`);
      }
      if (!resp.ok) {
        throw new Error(payload.error || payload.detail || `HTTP ${resp.status}`);
      }
      if (activeController !== controller) return;
      renderSearchResponse(payload);
      $("wb-status").textContent = `Live AWS Bedrock response completed in ${Number(payload.timings?.total_ms || 0).toFixed(0)} ms (${payload.model_id || "Bedrock"}).`;
    } catch (err) {
      if (err.name === "AbortError") return;
      $("wb-status").textContent = `Live API error: ${err.message}. Try again in a moment.`;
    } finally {
      if (activeController === controller) {
        btn.disabled = false;
        btn.textContent = "Run Live Search";
        activeController = null;
      }
    }
  }

  function initWorkbench() {
    document.querySelectorAll(".src-toggle").forEach((btn) => {
      btn.addEventListener("click", () => {
        const src = btn.dataset.source;
        if (activeSources.has(src)) {
          if (activeSources.size > 1) {
            activeSources.delete(src);
            btn.classList.remove("active");
            btn.setAttribute("aria-pressed", "false");
          }
        } else {
          activeSources.add(src);
          btn.classList.add("active");
          btn.setAttribute("aria-pressed", "true");
        }
      });
    });

    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeMode = btn.dataset.mode;
        document.querySelectorAll("[data-mode]").forEach((b) => {
          const isCurrent = b === btn;
          b.classList.toggle("active", isCurrent);
          b.setAttribute("aria-pressed", String(isCurrent));
        });
        if ($("wb-results").style.display !== "none") {
          runLiveSearch();
        }
      });
    });

    const presetStrip = $("preset-strip");
    for (const p of PRESET_QUERIES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = p.label;
      btn.addEventListener("click", () => {
        activeSources = new Set(ALL_SOURCES);
        document.querySelectorAll(".src-toggle").forEach((b) => {
          b.classList.add("active");
          b.setAttribute("aria-pressed", "true");
        });
        runLiveSearch(p.query);
      });
      presetStrip.appendChild(btn);
    }

    $("search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runLiveSearch();
    });
  }

  // Benchmark Renderers from ./data/results.json
  function renderBar(label, valuePct, cls, detail) {
    const w = Math.max(4, Math.min(100, valuePct));
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span>${esc(label)}</span>
          <span class="mono">${esc(detail)}</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${cls}" style="width:${w.toFixed(1)}%">${valuePct.toFixed(1)}%</div>
        </div>
      </div>
    `;
  }

  function renderQuestionsTable(filter) {
    if (!benchData) return;
    const rows = (benchData.per_question || []).filter(
      (q) => filter === "all" || q.primary_source === filter
    );
    $("questions-tbody").innerHTML = rows
      .map((q) => {
        const delta = q.prod_fact - q.base_fact;
        const prodCls = delta > 0.05 ? "tag-pass" : delta < -0.05 ? "tag-fail" : "tag-slate";
        return `
          <tr>
            <td class="mono" style="white-space:nowrap;">${esc(q.question_id)}</td>
            <td><span class="tag src-${esc(q.primary_source)}">${esc(SOURCE_LABELS[q.primary_source] || q.primary_source)}</span></td>
            <td class="mono" style="font-size:0.72rem;">${esc(q.question_type)}</td>
            <td style="max-width:420px;">${esc(q.question)}</td>
            <td class="mono">${pct(q.base_fact)}</td>
            <td><span class="tag ${prodCls}">${pct(q.prod_fact)}</span></td>
            <td class="mono">${esc(Number(q.prod_cite_pct).toFixed(0))}%</td>
            <td><button type="button" class="btn btn-secondary" style="padding:0.25rem 0.55rem;font-size:0.72rem;" data-try-q="${esc(q.question)}">Run</button></td>
          </tr>
        `;
      })
      .join("");

    $("questions-tbody").querySelectorAll("[data-try-q]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeSources = new Set(ALL_SOURCES);
        document.querySelectorAll(".src-toggle").forEach((b) => {
          b.classList.add("active");
          b.setAttribute("aria-pressed", "true");
        });
        $("workbench").scrollIntoView({ behavior: "smooth" });
        runLiveSearch(btn.dataset.tryQ);
      });
    });
  }

  function renderBenchmark(data) {
    benchData = data;
    const h = data.headline || {};

    $("kpi-fact").textContent = `${pct(h.baseline_factuality)} → ${pct(h.prod_factuality)}`;
    $("kpi-faith").textContent = `${pct(h.baseline_faithfulness)} → ${pct(h.prod_faithfulness)}`;
    const gapBefore = ((1 - Number(h.baseline_faithfulness || 0)) * 100).toFixed(1);
    const gapAfter = ((1 - Number(h.prod_faithfulness || 0)) * 100).toFixed(1);
    $("kpi-faith-sub").textContent = `Faithfulness gap cut from ${gapBefore} to ${gapAfter} pts`;
    $("kpi-cite").textContent = `${Number(h.prod_citation_grounding_pct || 0).toFixed(1)}% Grounded`;

    const vecStage = (data.retrieval_stages || []).find((s) => s.stage === "vector_only");
    const rrfStage = (data.retrieval_stages || []).find((s) => s.stage === "hybrid_rrf");
    if (vecStage && rrfStage) {
      $("kpi-rrf").textContent = `${pct(vecStage.recall_at_5)} → ${pct(rrfStage.recall_at_5)}`;
      $("kpi-rrf-sub").textContent = `Precision@5: ${pct(vecStage.context_precision_at_5)} → ${pct(rrfStage.context_precision_at_5)} · MRR@5: ${pct(rrfStage.mrr_at_5)}`;
    }

    $("stage-bars").innerHTML = (data.retrieval_stages || [])
      .map((s) => {
        const isPeak = s.stage === "hybrid_rrf";
        const cls = s.stage === "naive_baseline" ? "bar-base" : isPeak ? "bar-accent" : "bar-amber";
        return renderBar(
          s.label,
          Number(s.recall_at_5) * 100,
          cls,
          `R@5 ${pct(s.recall_at_5)} · MRR@5 ${pct(s.mrr_at_5)}`
        );
      })
      .join("");

    $("quality-bars").innerHTML =
      renderBar("Factuality — Naive Baseline", Number(h.baseline_factuality) * 100, "bar-base", pct(h.baseline_factuality)) +
      renderBar("Factuality — Production Pipeline", Number(h.prod_factuality) * 100, "bar-accent", pct(h.prod_factuality)) +
      renderBar("Faithfulness — Naive Baseline", Number(h.baseline_faithfulness) * 100, "bar-base", pct(h.baseline_faithfulness)) +
      renderBar("Faithfulness — Production Pipeline", Number(h.prod_faithfulness) * 100, "bar-accent", pct(h.prod_faithfulness)) +
      renderBar("Citation Grounding — Production", Number(h.prod_citation_grounding_pct), "bar-amber", `${Number(h.prod_citation_grounding_pct).toFixed(1)}% (baseline does not cite)`);

    $("stages-tbody").innerHTML = (data.retrieval_stages || [])
      .map((s) => {
        const retLat = `${Math.round(s.retrieval_p50_ms)} / ${Math.round(s.retrieval_p95_ms)} ms`;
        const e2eLat = s.e2e_p50_ms != null ? `${Math.round(s.e2e_p50_ms)} / ${Math.round(s.e2e_p95_ms)} ms` : "—";
        return `
          <tr>
            <td><strong>${esc(s.label)}</strong></td>
            <td class="mono" style="font-size:0.72rem;">${esc(s.chunking_strategy)}</td>
            <td class="mono">${pct(s.recall_at_1)}</td>
            <td class="mono">${pct(s.recall_at_3)}</td>
            <td class="mono"><strong>${pct(s.recall_at_5)}</strong></td>
            <td class="mono">${pct(s.context_precision_at_5)}</td>
            <td class="mono">${pct(s.mrr_at_5)}</td>
            <td class="mono" style="white-space:nowrap;">${esc(retLat)}</td>
            <td class="mono">${s.factuality != null ? pct(s.factuality) : "—"}</td>
            <td class="mono">${s.faithfulness != null ? pct(s.faithfulness) : "—"}</td>
            <td class="mono">${s.citation_grounding_pct != null ? esc(s.citation_grounding_pct.toFixed(1)) + "%" : "—"}</td>
            <td class="mono" style="white-space:nowrap;">${esc(e2eLat)}</td>
          </tr>
        `;
      })
      .join("");

    $("chunking-tbody").innerHTML = (data.chunking_ablation || [])
      .map((c) => `
        <tr>
          <td><strong><code>${esc(c.strategy)}</code></strong></td>
          <td class="mono">${esc(c.chunk_count.toLocaleString())}</td>
          <td class="mono">${esc(c.avg_chars)}</td>
          <td class="mono">${pct(c.vector_only.recall_at_5)}</td>
          <td class="mono">${pct(c.vector_only.mrr_at_5)}</td>
          <td class="mono"><strong>${pct(c.hybrid_rrf.recall_at_5)}</strong></td>
          <td class="mono"><strong>${pct(c.hybrid_rrf.mrr_at_5)}</strong></td>
          <td class="mono">${pct(c.hybrid_rerank.mrr_at_5)}</td>
        </tr>
      `)
      .join("");

    $("source-tbody").innerHTML = (data.by_source || [])
      .map((row) => {
        const b = row.baseline;
        const p = row.production;
        const factUp = p.factuality >= b.factuality;
        return `
          <tr>
            <td><span class="tag src-${esc(row.source)}">${esc(SOURCE_LABELS[row.source] || row.source)}</span></td>
            <td class="mono">${esc(row.question_count)}</td>
            <td class="mono">${pct(b.recall_at_1)} → <strong>${pct(p.recall_at_1)}</strong></td>
            <td class="mono">${pct(b.recall_at_5)} → <strong>${pct(p.recall_at_5)}</strong></td>
            <td class="mono">${pct(b.factuality)} → <span class="tag ${factUp ? "tag-pass" : "tag-amber"}">${pct(p.factuality)}</span></td>
            <td class="mono">${pct(b.faithfulness)} → <strong>${pct(p.faithfulness)}</strong></td>
            <td class="mono"><strong>${esc(Number(p.citation_grounding_pct).toFixed(1))}%</strong></td>
            <td class="mono">${esc(Math.round(p.e2e_p95_ms))} ms</td>
          </tr>
        `;
      })
      .join("");

    document.querySelectorAll("[data-qfilter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-qfilter]").forEach((b) => {
          const isCurrent = b === btn;
          b.classList.toggle("active", isCurrent);
          b.setAttribute("aria-pressed", String(isCurrent));
        });
        renderQuestionsTable(btn.dataset.qfilter);
      });
    });
    renderQuestionsTable("all");
  }

  async function boot() {
    initTheme();
    initArchTabs();
    initWalkthrough();
    initModal();
    initWorkbench();

    try {
      const resp = await fetch("./data/results.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      renderBenchmark(data);
    } catch (err) {
      const banner = $("load-error");
      banner.style.display = "block";
      banner.textContent = `Could not load benchmark data (./data/results.json): ${err.message}`;
    }

    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then((h) => {
        if (h && h.status === "ok") {
          $("runtime-pill").innerHTML =
            `<span class="pulse-dot"></span><span>Live AWS Bedrock · ${esc(h.documents_loaded)} Docs · ${esc(Number(h.indexed_chunks || 0).toLocaleString())} Chunks · ${esc(h.reranker_model || "rescorer")}</span>`;
        }
      })
      .catch(() => {});
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
