"""Build a self-contained HTML pipeline viewer comparing all five stages:
1. Raw Transcript (ASR words with timestamps)
2. Diarization (Nemotron-3-Diarization Metal — visual timeline + segments)
3. Combined (word-level speaker turns before correction)
4. Corrected (named speakers, inline diff highlights, chapter markers, show-notes context)
5. Chapters (auto-generated timeline, summaries, and one-click jump into transcript)
"""

import argparse
import json
from pathlib import Path

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    color: var(--foreground, #18181b);
    font-size: 13px;
    line-height: 1.5;
  }
  .app {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }
  .ep-title {
    font-size: 15px;
    font-weight: 600;
    margin: 0;
  }
  .ep-sub {
    font-size: 12px;
    color: var(--muted-foreground, #71717a);
  }
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px;
  }
  .stat {
    background: var(--card, #ffffff);
    border: 1px solid var(--border, #e4e4e7);
    border-radius: var(--radius, 8px);
    padding: 10px 12px;
  }
  .stat-label {
    font-size: 11px;
    color: var(--muted-foreground, #71717a);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .stat-val {
    font-size: 15px;
    font-weight: 600;
    font-family: var(--font-mono, ui-monospace, monospace);
    margin-top: 2px;
  }
  .stat-meta {
    font-size: 11px;
    color: var(--muted-foreground, #71717a);
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    border-bottom: 1px solid var(--border, #e4e4e7);
    padding-bottom: 8px;
  }
  .tab {
    appearance: none;
    background: var(--secondary, #f4f4f5);
    color: var(--foreground, #18181b);
    border: 1px solid transparent;
    border-radius: var(--radius, 8px);
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .tab:hover {
    border-color: var(--border, #d4d4d8);
  }
  .tab.active {
    background: var(--primary, #18181b);
    color: var(--primary-foreground, #ffffff);
  }
  .badge {
    font-family: var(--font-mono, ui-monospace, monospace);
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.2);
  }
  .tab.active .badge {
    background: rgba(255, 255, 255, 0.22);
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .search {
    flex: 1 1 180px;
    min-width: 140px;
    padding: 6px 10px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--border, #e4e4e7);
    background: var(--card, #ffffff);
    color: var(--foreground, #18181b);
    font-size: 12px;
    font-family: inherit;
  }
  .pill {
    appearance: none;
    background: var(--card, #ffffff);
    color: var(--foreground, #18181b);
    border: 1px solid var(--border, #e4e4e7);
    border-radius: 999px;
    padding: 4px 9px;
    font-size: 11px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .pill.active {
    border-color: var(--primary, #18181b);
    background: var(--secondary, #f4f4f5);
    font-weight: 600;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
  }
  .spk-0 { background: var(--chart-1, #6366f1); }
  .spk-1 { background: var(--chart-2, #10b981); }
  .spk-2 { background: var(--chart-3, #f59e0b); }
  .spk-3 { background: var(--chart-4, #ec4899); }
  .spk-4 { background: var(--chart-5, #8b5cf6); }
  .spk-5 { background: var(--chart-6, #06b6d4); }

  .ch-bar-wrap {
    display: flex;
    gap: 2px;
    height: 20px;
    width: 100%;
    margin-bottom: 6px;
  }
  .ch-bar-seg {
    height: 100%;
    border-radius: 3px;
    cursor: pointer;
    opacity: 0.85;
    min-width: 3px;
    transition: opacity 0.12s, transform 0.12s;
  }
  .ch-bar-seg:hover { opacity: 1; transform: scaleY(1.12); }
  .ch-row {
    display: grid;
    grid-template-columns: 68px 1fr auto;
    gap: 10px;
    align-items: start;
    padding: 9px 6px;
    border-bottom: 1px solid var(--border, #e4e4e7);
    cursor: pointer;
    border-radius: 6px;
  }
  .ch-row:last-child { border-bottom: none; }
  .ch-row:hover { background: var(--secondary, #f4f4f5); }
  .ch-title { font-weight: 600; font-size: 12.5px; }
  .ch-sum { font-size: 11.5px; color: var(--muted-foreground, #71717a); margin-top: 2px; }
  .ch-dur { font-family: var(--font-mono, ui-monospace, monospace); font-size: 11px; color: var(--muted-foreground, #71717a); white-space: nowrap; }
  .ch-divider {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 10px;
    margin: 10px 0 4px 0;
    background: var(--secondary, #f4f4f5);
    border-left: 3px solid var(--primary, #18181b);
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
  }
  .ch-divider:first-child { margin-top: 0; }
  .ch-select {
    padding: 5px 8px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--border, #e4e4e7);
    background: var(--card, #ffffff);
    color: var(--foreground, #18181b);
    font-size: 11.5px;
    font-family: inherit;
    max-width: 240px;
  }

  .card {
    background: var(--card, #ffffff);
    border: 1px solid var(--border, #e4e4e7);
    border-radius: var(--radius, 8px);
    padding: 12px 14px;
  }
  .scroll-pane {
    height: 460px;
    overflow-y: auto;
    padding-right: 4px;
  }
  .turn {
    padding: 8px 0;
    border-bottom: 1px solid var(--border, #e4e4e7);
  }
  .turn:last-child { border-bottom: none; }
  .turn-head {
    display: flex;
    align-items: center;
    gap: 7px;
    margin-bottom: 3px;
    flex-wrap: wrap;
  }
  .ts {
    font-family: var(--font-mono, ui-monospace, monospace);
    font-size: 11px;
    color: var(--muted-foreground, #71717a);
  }
  .spk-name {
    font-weight: 600;
    font-size: 12px;
  }
  .turn-id {
    font-family: var(--font-mono, ui-monospace, monospace);
    font-size: 10px;
    color: var(--muted-foreground, #71717a);
    margin-left: auto;
  }
  .turn-text {
    white-space: pre-wrap;
    word-break: break-word;
  }
  del.ed-del {
    background: var(--destructive-surface, rgba(239, 68, 68, 0.16));
    color: var(--destructive, #dc2626);
    text-decoration: line-through;
    padding: 0 3px;
    border-radius: 3px;
    margin-right: 2px;
  }
  ins.ed-ins {
    background: rgba(16, 185, 129, 0.18);
    color: var(--success, #059669);
    text-decoration: none;
    padding: 0 3px;
    border-radius: 3px;
    font-weight: 500;
    cursor: help;
  }
  mark.q {
    background: rgba(245, 158, 11, 0.35);
    color: inherit;
    padding: 0 1px;
    border-radius: 2px;
  }
  .timeline-wrap {
    margin-bottom: 12px;
  }
  .timeline-row {
    display: grid;
    grid-template-columns: 118px 1fr 56px;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 11px;
  }
  .timeline-track {
    position: relative;
    height: 16px;
    background: var(--secondary, #f4f4f5);
    border-radius: 4px;
    overflow: hidden;
  }
  .timeline-seg {
    position: absolute;
    top: 0;
    bottom: 0;
    min-width: 1px;
    opacity: 0.9;
  }
  .timeline-axis {
    display: flex;
    justify-content: space-between;
    margin-left: 126px;
    margin-right: 64px;
    font-family: var(--font-mono, ui-monospace, monospace);
    font-size: 10px;
    color: var(--muted-foreground, #71717a);
    margin-top: 2px;
  }
  .seg-table {
    width: 100%;
    border-spacing: 0;
    font-size: 12px;
  }
  /* Avoid measuring previous rows on each append when all columns fit. */
  @media (min-width: 720px) {
    .seg-table { table-layout: fixed; }
    .seg-table th:first-child { width: 9%; }
    .seg-table th:nth-child(2) { width: 20%; }
    .seg-table th:last-child { width: 15%; }
  }
  .seg-table th, .seg-table td {
    text-align: left;
    padding: 5px 8px;
    border-bottom: 1px solid var(--border, #e4e4e7);
  }
  .seg-table th {
    position: sticky;
    top: 0;
    background: var(--card, #ffffff);
    font-size: 11px;
    color: var(--muted-foreground, #71717a);
  }
  .mono { font-family: var(--font-mono, ui-monospace, monospace); }
  .muted { color: var(--muted-foreground, #71717a); }
  .diff-card {
    padding: 8px 0;
    border-bottom: 1px solid var(--border, #e4e4e7);
  }
  .diff-card:last-child { border-bottom: none; }
  .diff-cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 4px;
  }
  .diff-box {
    background: var(--secondary, #f4f4f5);
    border-radius: 6px;
    padding: 7px 9px;
    font-size: 12px;
    word-break: break-word;
  }
  .diff-reason {
    font-size: 11px;
    color: var(--muted-foreground, #71717a);
    margin-top: 4px;
  }
  details.notes-box {
    background: var(--card, #ffffff);
    border: 1px solid var(--border, #e4e4e7);
    border-radius: var(--radius, 8px);
    padding: 8px 12px;
    font-size: 12px;
  }
  details.notes-box summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 12px;
  }
  .notes-body {
    margin-top: 8px;
    white-space: pre-wrap;
    color: var(--muted-foreground, #71717a);
    max-height: 180px;
    overflow-y: auto;
    font-size: 11.5px;
  }
  .spk-map-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 6px;
    margin-bottom: 10px;
  }
  .spk-chip {
    background: var(--secondary, #f4f4f5);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 11px;
  }
  .spk-chip b { display: flex; align-items: center; gap: 5px; font-size: 12px; }
  .empty {
    text-align: center;
    padding: 28px;
    color: var(--muted-foreground, #71717a);
  }
  .turn-ad {
    background: #fffbeb;
    border-left: 3px solid #d97706;
    padding-left: 10px;
    border-radius: 4px;
    opacity: 0.88;
  }
  .ad-badge {
    font-family: var(--font-mono, ui-monospace, monospace);
    font-size: 10px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 999px;
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fcd34d;
  }
  .load-more {
    display: block;
    width: 100%;
    margin-top: 8px;
    padding: 7px;
    background: var(--secondary, #f4f4f5);
    color: var(--foreground, #18181b);
    border: 1px solid var(--border, #e4e4e7);
    border-radius: 6px;
    font-size: 12px;
    cursor: pointer;
  }
  @media (max-width: 560px) {
    .diff-cols { grid-template-columns: 1fr; }
    .timeline-row { grid-template-columns: 88px 1fr 44px; }
    .timeline-axis { margin-left: 96px; margin-right: 52px; }
  }
</style>
</head>
<body>
<div class="app">
  <div class="header">
    <div>
      <h1 class="ep-title" id="ep-title"></h1>
      <div class="ep-sub" id="ep-sub"></div>
    </div>
    <div class="ep-sub mono" id="ep-meta"></div>
  </div>

  <div class="stats-grid" id="stats-grid"></div>

  <div class="tabs" id="tabs">
    <button class="tab active" data-tab="corrected">4. Corrected <span class="badge" id="b-corrected"></span></button>
    <button class="tab" data-tab="chapters" id="tab-chapters" style="display:none;">5. Chapters <span class="badge" id="b-chapters"></span></button>
    <button class="tab" data-tab="edits">Edit Diffs <span class="badge" id="b-edits"></span></button>
    <button class="tab" data-tab="combined">3. Combined <span class="badge" id="b-combined"></span></button>
    <button class="tab" data-tab="diarization">2. Diarization <span class="badge" id="b-diar"></span></button>
    <button class="tab" data-tab="transcript">1. Raw Transcript <span class="badge" id="b-raw"></span></button>
  </div>

  <div id="stage-root"></div>
</div>

<script id="pipeline-data" type="application/json">__DATA_JSON__</script>
<script>
const DATA = JSON.parse(document.getElementById("pipeline-data").textContent);

function fmt(sec) {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function esc(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function highlightQuery(htmlStr, q) {
  if (!q) return htmlStr;
  const re = new RegExp("(" + q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "gi");
  // Only highlight text outside HTML tags
  return htmlStr.replace(/(<[^>]+>)|([^<]+)/g, (m, tag, txt) =>
    tag ? tag : txt.replace(re, '<mark class="q">$1</mark>')
  );
}

// Reconstruct corrected turns + inline diff HTML from combined turns + applied edits
const editsByTurn = {};
for (const ed of DATA.edits.applied) {
  (editsByTurn[ed.turn] ||= []).push(ed);
}

const correctedTurns = DATA.turns.map((t, idx) => {
  let clean = t.text;
  let diffHtml = esc(t.text);
  const list = editsByTurn[idx] || [];
  for (const ed of list) {
    clean = clean.replace(ed.find, ed.replace);
    const fEsc = esc(ed.find);
    const rEsc = esc(ed.replace);
    const title = esc(ed.reason || "Corrected");
    diffHtml = diffHtml.replace(
      fEsc,
      `<del class="ed-del">${fEsc}</del><ins class="ed-ins" title="${title}">${rEsc}</ins>`
    );
  }
  const spkMeta = DATA.speakers[String(t.speaker)] || { name: `Speaker ${t.speaker}`, role: "unknown" };
  return {
    idx,
    speaker: t.speaker,
    name: spkMeta.name,
    role: spkMeta.role,
    start: t.start,
    end: t.end,
    rawText: t.text,
    cleanText: clean,
    diffHtml,
    editCount: list.length,
    isAd: Boolean(t.is_ad),
    ad: t.ad || null,
    adSpans: t.ad_spans || [],
  };
});

const ADS = (DATA.ads && Array.isArray(DATA.ads.list)) ? DATA.ads.list : [];
const CHAPTERS = (DATA.chapters && DATA.chapters.list) ? DATA.chapters.list : [];

function chapterForTime(sec) {
  let idx = 0;
  for (let i = 0; i < CHAPTERS.length; i++) {
    if (sec >= CHAPTERS[i].startTime - 0.5) idx = i;
    else break;
  }
  return idx;
}

const chapterStartTurn = {};
if (CHAPTERS.length) {
  for (let ci = 0; ci < CHAPTERS.length; ci++) {
    const t0 = CHAPTERS[ci].startTime;
    let bestIdx = 0;
    for (let ti = 0; ti < correctedTurns.length; ti++) {
      if (correctedTurns[ti].end >= t0 + 0.25) { bestIdx = ti; break; }
    }
    (chapterStartTurn[bestIdx] ||= []).push(ci);
  }
}

// Header & summary cards
document.getElementById("ep-title").textContent = `${DATA.context.show.title || "Podcast"} — ${DATA.context.episode.title || "Episode"}`;
document.getElementById("ep-sub").textContent = DATA.context.episode.subtitle || DATA.context.show.description || "";
document.getElementById("ep-meta").textContent = `${fmt(DATA.meta.audio_seconds)} audio · ${DATA.meta.word_count.toLocaleString()} words`;

const stats = [
  { label: "1. Transcribe", val: `${Math.round(DATA.meta.transcribe_seconds / 60)}m ${Math.round(DATA.meta.transcribe_seconds % 60)}s`, meta: DATA.meta.transcribe_model },
  { label: "2. Diarize", val: `${DATA.meta.diarize_seconds.toFixed(1)}s`, meta: `${DATA.diarization.segments.length} segs · ${Object.keys(DATA.diarization.talk_time).length} speakers` },
  { label: "3. Combine", val: `${DATA.turns.length} turns`, meta: `${DATA.meta.word_count.toLocaleString()} timed words` },
  { label: "4. Correct", val: `${DATA.edits.applied.length} edits`, meta: `${DATA.meta.correct_adapter} (${DATA.meta.correct_model}) · ${DATA.meta.correct_seconds.toFixed(0)}s` },
];
if (CHAPTERS.length) {
  stats.push({
    label: "5. Chapters",
    val: `${CHAPTERS.length} ch`,
    meta: `${DATA.chapters.model || DATA.chapters.adapter || ""} · ${(DATA.chapters.wall_seconds || 0).toFixed(0)}s`,
  });
  document.getElementById("tab-chapters").style.display = "";
  document.getElementById("b-chapters").textContent = CHAPTERS.length;
}
if (ADS.length) {
  const adSec = ADS.reduce((a, x) => a + Math.max(0, (x.end || 0) - (x.start || 0)), 0);
  stats.push({
    label: "6. External Ads",
    val: `${ADS.length} ad${ADS.length > 1 ? "s" : ""}`,
    meta: `${fmt(adSec)} total (${((adSec / Math.max(1, DATA.meta.audio_seconds)) * 100).toFixed(1)}%)`,
  });
}
document.getElementById("stats-grid").innerHTML = stats.map(s => `
  <div class="stat">
    <div class="stat-label">${esc(s.label)}</div>
    <div class="stat-val">${esc(s.val)}</div>
    <div class="stat-meta" title="${esc(s.meta)}">${esc(s.meta)}</div>
  </div>
`).join("");

document.getElementById("b-raw").textContent = DATA.meta.word_count.toLocaleString();
document.getElementById("b-diar").textContent = DATA.diarization.segments.length;
document.getElementById("b-combined").textContent = DATA.turns.length;
document.getElementById("b-corrected").textContent = DATA.turns.length;
document.getElementById("b-edits").textContent = DATA.edits.applied.length;

const state = {
  tab: "corrected",
  query: "",
  speaker: "all",
  chapter: "all",
  diffMode: "inline", // inline | clean | edited_only
  hideAds: false,
  limit: 80,
};

function adBadgesHtml(t) {
  if (t.isAd && t.ad) {
    return `<span class="ad-badge" title="${esc(t.ad.ad_type || "external_ad")}">AD · ${esc(t.ad.sponsor || "Sponsor")}</span>`;
  }
  if (t.adSpans && t.adSpans.length) {
    return t.adSpans.map(s => `<span class="ad-badge" title="${esc(s.ad_type || "external_ad")}">AD ${fmt(s.start)}&ndash;${fmt(s.end)} · ${esc(s.sponsor || "Sponsor")}</span>`).join(" ");
  }
  return "";
}

function speakerPills(named) {
  const ids = Object.keys(DATA.diarization.talk_time).sort((a, b) => Number(a) - Number(b));
  let html = `<button class="pill ${state.speaker === "all" ? "active" : ""}" data-spk="all">All</button>`;
  for (const id of ids) {
    const label = id === "-1" ? "Unknown speaker" : named && DATA.speakers[id] ? DATA.speakers[id].name : `Speaker ${id}`;
    html += `<button class="pill ${state.speaker === id ? "active" : ""}" data-spk="${id}"><span class="dot spk-${Number(id) % 6}"></span>${esc(label)}</button>`;
  }
  return html;
}

function jumpToChapter(chIdx) {
  state.tab = "corrected";
  state.chapter = String(chIdx);
  state.speaker = "all";
  state.query = "";
  state.limit = 120;
  document.querySelectorAll("#tabs .tab").forEach(b => b.classList.toggle("active", b.dataset.tab === "corrected"));
  render();
}

function render() {
  const root = document.getElementById("stage-root");
  const q = state.query.trim();
  const ql = q.toLowerCase();
  let renderMore = render;

  if (state.tab === "corrected") {
    const spkChips = Object.keys(DATA.speakers).sort((a, b) => Number(a) - Number(b)).map(id => {
      const s = DATA.speakers[id];
      return `<div class="spk-chip"><b><span class="dot spk-${Number(id) % 6}"></span>Speaker ${id} &rarr; ${esc(s.name)}</b><span class="muted">${esc(s.role)}</span></div>`;
    }).join("");

    const activeCh = (CHAPTERS.length && state.chapter !== "all") ? CHAPTERS[Number(state.chapter)] : null;
    const filtered = correctedTurns.filter(t => {
      if (state.hideAds && t.isAd) return false;
      if (state.speaker !== "all" && String(t.speaker) !== state.speaker) return false;
      if (activeCh && (t.end < activeCh.startTime + 0.2 || t.start >= activeCh.endTime)) return false;
      if (state.diffMode === "edited_only" && t.editCount === 0) return false;
      if (ql && !t.cleanText.toLowerCase().includes(ql) && !t.rawText.toLowerCase().includes(ql)) return false;
      return true;
    });

    const shown = filtered.slice(0, state.limit);
    const turnsHtml = shown.length ? shown.map(t => {
      const body = state.diffMode === "clean" ? esc(t.cleanText) : t.diffHtml;
      let divider = "";
      if (CHAPTERS.length && state.chapter === "all" && !ql && state.speaker === "all" && chapterStartTurn[t.idx]) {
        divider = chapterStartTurn[t.idx].map(ci => {
          const ch = CHAPTERS[ci];
          return `<div class="ch-divider"><span class="ts">${esc(ch.timestamp || fmt(ch.startTime))}</span><span>${esc(ch.title)}</span></div>`;
        }).join("");
      }
      return `${divider}
        <div class="turn${t.isAd ? " turn-ad" : ""}">
          <div class="turn-head">
            <span class="dot spk-${t.speaker % 6}"></span>
            <span class="spk-name">${esc(t.name)}</span>
            <span class="ts">[${fmt(t.start)} &ndash; ${fmt(t.end)}]</span>
            ${adBadgesHtml(t)}
            ${t.editCount ? `<span class="badge">${t.editCount} edit${t.editCount > 1 ? "s" : ""}</span>` : ""}
            <span class="turn-id">#${t.idx}</span>
          </div>
          <div class="turn-text">${highlightQuery(body, q)}</div>
        </div>
      `;
    }).join("") : `<div class="empty">No matching turns.</div>`;

    const chSelectHtml = CHAPTERS.length ? `
      <select class="ch-select" id="chapter-select" title="Filter by chapter">
        <option value="all"${state.chapter === "all" ? " selected" : ""}>All chapters (${CHAPTERS.length})</option>
        ${CHAPTERS.map((c, i) => `<option value="${i}"${state.chapter === String(i) ? " selected" : ""}>${esc(c.timestamp || fmt(c.startTime))} — ${esc(c.title)}</option>`).join("")}
      </select>
    ` : "";

    const activeChBanner = activeCh ? `
      <div class="ch-divider" style="margin:0 0 8px 0;">
        <span class="ts">${esc(activeCh.timestamp || fmt(activeCh.startTime))} &ndash; ${fmt(activeCh.endTime)}</span>
        <span>${esc(activeCh.title)}</span>
        <button class="pill" id="clear-chapter" style="margin-left:auto;">Show all chapters</button>
      </div>
    ` : "";

    const moreBtn = filtered.length > state.limit
      ? `<button class="load-more" id="load-more">Show more (${shown.length} of ${filtered.length} turns)</button>` : "";

    root.innerHTML = `
      <div class="spk-map-grid">${spkChips}</div>
      ${(DATA.context.episode && DATA.context.episode.show_notes) ? `
      <details class="notes-box" style="margin-bottom:8px;">
        <summary>RSS Context Used (${esc(DATA.context.show.title || "Show")} · Show Info &amp; Episode Show Notes)</summary>
        <div class="notes-body"><b>Hosts:</b> ${esc(DATA.context.show.author || "")}\n<b>About:</b> ${esc(DATA.context.show.description || "")}\n\n${esc(DATA.context.episode.show_notes)}</div>
      </details>` : ""}
      <div class="toolbar" style="margin-bottom:8px;">
        <input class="search" id="search-input" placeholder="Search corrected transcript..." value="${esc(state.query)}">
        ${chSelectHtml}
        ${speakerPills(true)}
        <button class="pill ${state.diffMode === "inline" ? "active" : ""}" data-mode="inline">Inline diffs</button>
        <button class="pill ${state.diffMode === "edited_only" ? "active" : ""}" data-mode="edited_only">Edited only</button>
        <button class="pill ${state.diffMode === "clean" ? "active" : ""}" data-mode="clean">Clean text</button>
        ${ADS.length ? `<button class="pill ${state.hideAds ? "active" : ""}" id="toggle-ads">${state.hideAds ? "Show" : "Hide"} ads (${ADS.length})</button>` : ""}
      </div>
      ${activeChBanner}
      <div class="card">
        <div class="scroll-pane">${turnsHtml}${moreBtn}</div>
      </div>
    `;
  } else if (state.tab === "chapters") {
    const dur = Math.max(1, DATA.meta.audio_seconds);
    const barSegs = CHAPTERS.map((c, i) => {
      const pct = Math.max(0.6, ((c.endTime - c.startTime) / dur) * 100);
      return `<div class="ch-bar-seg spk-${i % 6}" data-jump-ch="${i}" style="width:${pct.toFixed(2)}%" title="${esc((c.timestamp || fmt(c.startTime)) + " — " + c.title)}"></div>`;
    }).join("");
    const rows = CHAPTERS.map((c, i) => {
      const span = Math.max(0, c.endTime - c.startTime);
      const mins = Math.floor(span / 60);
      const secs = Math.round(span % 60);
      const durStr = mins ? `${mins}m ${String(secs).padStart(2, "0")}s` : `${secs}s`;
      return `
        <div class="ch-row" data-jump-ch="${i}">
          <div class="ts" style="padding-top:2px;"><span class="dot spk-${i % 6}" style="margin-right:5px;"></span>${esc(c.timestamp || fmt(c.startTime))}</div>
          <div>
            <div class="ch-title">${esc(c.title)} ${c.is_ad ? `<span class="ad-badge">AD${c.ad_sponsor ? " · " + esc(c.ad_sponsor) : ""}</span>` : ""}</div>
            ${c.summary ? `<div class="ch-sum">${esc(c.summary)}</div>` : ""}
          </div>
          <div class="ch-dur">${durStr} &rarr;</div>
        </div>
      `;
    }).join("");
    root.innerHTML = `
      <div class="card" style="margin-bottom:8px;">
        <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
          <span style="font-weight:600;font-size:12px;">Chapter Timeline (${CHAPTERS.length} chapters · click any chapter to read)</span>
          <span class="muted mono" style="font-size:11px;">${esc(DATA.chapters.model || DATA.chapters.adapter || "")} · ${esc(DATA.chapters.mode || "")}</span>
        </div>
        <div class="ch-bar-wrap">${barSegs}</div>
        <div class="mono muted" style="display:flex;justify-content:space-between;font-size:10px;">
          <span>0:00:00</span><span>${fmt(dur * 0.25)}</span><span>${fmt(dur * 0.5)}</span><span>${fmt(dur * 0.75)}</span><span>${fmt(dur)}</span>
        </div>
      </div>
      <div class="card">
        <div class="scroll-pane">${rows || '<div class="empty">No chapters available.</div>'}</div>
      </div>
    `;
  } else if (state.tab === "edits") {
    const filtered = DATA.edits.applied.filter(ed => {
      if (state.speaker !== "all") {
        const spkName = (DATA.speakers[state.speaker] || {}).name;
        if (ed.speaker !== spkName) return false;
      }
      if (ql && !(ed.find + " " + ed.replace + " " + ed.reason + " " + ed.speaker).toLowerCase().includes(ql)) return false;
      return true;
    });
    const shown = filtered.slice(0, state.limit);
    const rowsHtml = shown.length ? shown.map(ed => `
      <div class="diff-card">
        <div class="turn-head">
          <span class="ts">[${esc(ed.timestamp)}]</span>
          <span class="spk-name">${esc(ed.speaker)}</span>
          <span class="turn-id">turn #${ed.turn}</span>
        </div>
        <div class="diff-cols">
          <div class="diff-box"><span class="muted" style="font-size:10px;display:block;margin-bottom:2px;">BEFORE (COMBINED)</span><del class="ed-del">${highlightQuery(esc(ed.find), q)}</del></div>
          <div class="diff-box"><span class="muted" style="font-size:10px;display:block;margin-bottom:2px;">AFTER (CORRECTED)</span><ins class="ed-ins">${highlightQuery(esc(ed.replace), q)}</ins></div>
        </div>
        <div class="diff-reason">${highlightQuery(esc(ed.reason), q)}</div>
      </div>
    `).join("") : `<div class="empty">No matching edits.</div>`;

    const rejHtml = DATA.edits.rejected.length ? `
      <details class="notes-box" style="margin-top:8px;">
        <summary>Safely Rejected Proposals (${DATA.edits.rejected.length})</summary>
        <div class="notes-body">${DATA.edits.rejected.map(r => `[turn ${r.turn}] ${esc(r.find)} -> ${esc(r.replace)} (${esc(r.status)})`).join("\n")}</div>
      </details>
    ` : "";

    const moreBtn = filtered.length > state.limit
      ? `<button class="load-more" id="load-more">Show more (${shown.length} of ${filtered.length} edits)</button>` : "";

    root.innerHTML = `
      <div class="toolbar" style="margin-bottom:8px;">
        <input class="search" id="search-input" placeholder="Filter ${DATA.edits.applied.length} edits..." value="${esc(state.query)}">
        ${speakerPills(true)}
      </div>
      <div class="card">
        <div class="scroll-pane">${rowsHtml}${moreBtn}</div>
      </div>
      ${rejHtml}
    `;
  } else if (state.tab === "combined") {
    const filtered = DATA.turns.map((t, idx) => ({ ...t, idx, isAd: Boolean(t.is_ad), adSpans: t.ad_spans || [] })).filter(t => {
      if (state.hideAds && t.isAd) return false;
      if (state.speaker !== "all" && String(t.speaker) !== state.speaker) return false;
      if (ql && !t.text.toLowerCase().includes(ql)) return false;
      return true;
    });
    const shown = filtered.slice(0, state.limit);
    const turnsHtml = shown.length ? shown.map(t => `
      <div class="turn${t.isAd ? " turn-ad" : ""}">
        <div class="turn-head">
          <span class="dot spk-${t.speaker}"></span>
          <span class="spk-name">${t.speaker === -1 ? "Unknown speaker" : "Speaker " + t.speaker}</span>
          <span class="ts">[${fmt(t.start)} &ndash; ${fmt(t.end)}]</span>
          ${adBadgesHtml(t)}
          <span class="turn-id">#${t.idx}</span>
        </div>
        <div class="turn-text">${highlightQuery(esc(t.text), q)}</div>
      </div>
    `).join("") : `<div class="empty">No matching turns.</div>`;

    const moreBtn = filtered.length > state.limit
      ? `<button class="load-more" id="load-more">Show more (${shown.length} of ${filtered.length} turns)</button>` : "";

    root.innerHTML = `
      <div class="toolbar" style="margin-bottom:8px;">
        <input class="search" id="search-input" placeholder="Search combined turns (before LLM correction)..." value="${esc(state.query)}">
        ${speakerPills(false)}
        ${ADS.length ? `<button class="pill ${state.hideAds ? "active" : ""}" id="toggle-ads">${state.hideAds ? "Show" : "Hide"} ads (${ADS.length})</button>` : ""}
      </div>
      <div class="card">
        <div class="scroll-pane">${turnsHtml}${moreBtn}</div>
      </div>
    `;
  } else if (state.tab === "diarization") {
    const dur = DATA.meta.audio_seconds;
    const spkIds = Object.keys(DATA.diarization.talk_time).sort((a, b) => Number(a) - Number(b));
    const segsBySpk = {};
    for (const s of DATA.diarization.segments) (segsBySpk[s[0]] ||= []).push(s);

    const timelineRows = spkIds.map(id => {
      const segs = segsBySpk[id] || [];
      const bars = segs.map(s => {
        const left = (s[1] / dur * 100).toFixed(3);
        const width = Math.max(0.12, (s[2] - s[1]) / dur * 100).toFixed(3);
        return `<div class="timeline-seg spk-${id}" style="left:${left}%;width:${width}%" title="Speaker ${id}: ${fmt(s[1])} - ${fmt(s[2])}"></div>`;
      }).join("");
      const tt = DATA.diarization.talk_time[id];
      const mins = (tt / 60).toFixed(1) + "m";
      return `
        <div class="timeline-row">
          <div><span class="dot spk-${id}"></span> <b>Speaker ${id}</b></div>
          <div class="timeline-track">${bars}</div>
          <div class="mono muted" style="text-align:right;">${mins}</div>
        </div>
      `;
    }).join("");

    const filteredSegs = DATA.diarization.segments.filter(s =>
      state.speaker === "all" || String(s[0]) === state.speaker
    );
    root.innerHTML = `
      <div class="card timeline-wrap">
        <div style="font-weight:600;font-size:12px;margin-bottom:8px;">Speaker Activity Timeline (${fmt(dur)})</div>
        ${timelineRows}
        <div class="timeline-axis">
          <span>0:00:00</span><span>${fmt(dur * 0.25)}</span><span>${fmt(dur * 0.5)}</span><span>${fmt(dur * 0.75)}</span><span>${fmt(dur)}</span>
        </div>
      </div>
      <div class="toolbar" style="margin-bottom:8px;">
        ${speakerPills(false)}
        <span class="muted" style="font-size:11px;margin-left:auto;">${filteredSegs.length} raw segments (threshold 0.5, 10 ms frame resolution)</span>
      </div>
      <div class="card">
        <div class="scroll-pane" style="height:310px;">
          <table class="seg-table">
            <thead><tr><th>#</th><th>Speaker</th><th>Start</th><th>End</th><th>Duration</th></tr></thead>
            <tbody></tbody>
          </table>
          <button class="load-more" id="load-more"></button>
        </div>
      </div>
    `;

    // Keep the timeline and scroll pane intact until the tab or speaker changes.
    const body = root.querySelector(".seg-table tbody");
    const more = root.querySelector("#load-more");
    let shown = 0;
    renderMore = () => {
      const batch = filteredSegs.slice(shown, state.limit);
      body.insertAdjacentHTML("beforeend", batch.map(([speaker, start, end], i) => `
        <tr>
          <td class="mono muted">${shown + i + 1}</td>
          <td><span class="dot spk-${esc(speaker)}"></span> Speaker ${esc(speaker)}</td>
          <td class="mono">${fmt(start)} <span class="muted">(${start.toFixed(2)}s)</span></td>
          <td class="mono">${fmt(end)} <span class="muted">(${end.toFixed(2)}s)</span></td>
          <td class="mono">${(end - start).toFixed(2)}s</td>
        </tr>
      `).join(""));
      shown += batch.length;
      if (shown < filteredSegs.length) {
        more.textContent = `Show more (${shown} of ${filteredSegs.length} segments)`;
      } else {
        more.remove();
      }
    };
    renderMore();
  } else if (state.tab === "transcript") {
    // Group raw words/turns into ~60-second unattributed paragraphs (no speaker labels)
    const blocks = [];
    let cur = null;
    for (const t of DATA.turns) {
      if (!cur || t.start - cur.start >= 60) {
        cur = { start: t.start, end: t.end, parts: [t.text] };
        blocks.push(cur);
      } else {
        cur.end = t.end;
        cur.parts.push(t.text);
      }
    }
    const filtered = blocks.filter(b => !ql || b.parts.join(" ").toLowerCase().includes(ql));
    const shown = filtered.slice(0, state.limit);
    const html = shown.length ? shown.map(b => `
      <div class="turn">
        <div class="turn-head">
          <span class="ts">[${fmt(b.start)} &ndash; ${fmt(b.end)}]</span>
          <span class="muted" style="font-size:11px;">unattributed raw ASR output</span>
        </div>
        <div class="turn-text">${highlightQuery(esc(b.parts.join(" ")), q)}</div>
      </div>
    `).join("") : `<div class="empty">No matches in raw transcript.</div>`;

    const moreBtn = filtered.length > state.limit
      ? `<button class="load-more" id="load-more">Show more (${shown.length} of ${filtered.length} blocks)</button>` : "";

    root.innerHTML = `
      <div class="toolbar" style="margin-bottom:8px;">
        <input class="search" id="search-input" placeholder="Search raw transcript (no speaker labels)..." value="${esc(state.query)}">
      </div>
      <div class="card">
        <div class="scroll-pane">${html}${moreBtn}</div>
      </div>
    `;
  }

  // Bind dynamic handlers
  const search = document.getElementById("search-input");
  if (search) {
    search.addEventListener("input", (e) => {
      state.query = e.target.value;
      state.limit = 80;
      const pos = search.selectionStart;
      render();
      const s2 = document.getElementById("search-input");
      if (s2) { s2.focus(); s2.setSelectionRange(pos, pos); }
    });
  }
  root.querySelectorAll("[data-spk]").forEach(btn => {
    btn.addEventListener("click", () => {
      state.speaker = btn.dataset.spk;
      state.limit = 80;
      render();
    });
  });
  root.querySelectorAll("[data-mode]").forEach(btn => {
    btn.addEventListener("click", () => {
      state.diffMode = btn.dataset.mode;
      state.limit = 80;
      render();
    });
  });
  const lm = document.getElementById("load-more");
  if (lm) {
    lm.addEventListener("click", () => {
      state.limit += 100;
      renderMore();
    });
  }
  const chSel = document.getElementById("chapter-select");
  if (chSel) {
    chSel.addEventListener("change", (e) => {
      state.chapter = e.target.value;
      state.limit = 120;
      render();
    });
  }
  const clearCh = document.getElementById("clear-chapter");
  if (clearCh) {
    clearCh.addEventListener("click", () => {
      state.chapter = "all";
      state.limit = 80;
      render();
    });
  }
  const togAds = document.getElementById("toggle-ads");
  if (togAds) {
    togAds.addEventListener("click", () => {
      state.hideAds = !state.hideAds;
      state.limit = 80;
      render();
    });
  }
  root.querySelectorAll("[data-jump-ch]").forEach(el => {
    el.addEventListener("click", () => jumpToChapter(el.dataset.jumpCh));
  });
}

document.querySelectorAll("#tabs .tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tabs .tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.tab = btn.dataset.tab;
    state.limit = 80;
    render();
  });
});

render();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--diarization", required=True)
    parser.add_argument("--combined", required=True)
    parser.add_argument("--corrected", required=True)
    parser.add_argument("--edits", required=True)
    parser.add_argument("--chapters", help="Optional chapters.json from chapterize.py")
    parser.add_argument("--ads", help="Optional ads.json from ads.py")
    parser.add_argument("--model-label", help="Override resolved LLM model label for display")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tr = json.loads(Path(args.transcript).read_text())
    comb = json.loads(Path(args.combined).read_text())
    diar_path = Path(args.diarization)
    if comb.get("speaker_recovery", {}).get("status") == "recovered":
        from speaker_recovery import recovered_path
        diar_path = recovered_path(args.combined)
    diar = json.loads(diar_path.read_text())
    corr = json.loads(Path(args.corrected).read_text())
    edits = json.loads(Path(args.edits).read_text())
    ch_data = json.loads(Path(args.chapters).read_text()) if args.chapters else None
    ads_data = json.loads(Path(args.ads).read_text()) if args.ads and Path(args.ads).is_file() else None
    ads_list = (ads_data.get("ads") if ads_data else None) or corr.get("ads") or comb.get("ads") or []

    resolved_model = args.model_label or edits.get("model") or ""
    if resolved_model in ("", "default"):
        resolved_model = (edits.get("stage1_usage") or {}).get("model") or resolved_model
    corr_turns = corr.get("turns") or []
    viewer_turns = []
    for idx, t in enumerate(comb["turns"]):
        ct = corr_turns[idx] if idx < len(corr_turns) else {}
        t0, t1 = round(t["start"], 2), round(t["end"], 2)
        is_ad = bool(ct.get("is_ad") or t.get("is_ad"))
        ad_obj = ct.get("ad") or t.get("ad")
        ad_spans = ct.get("ad_spans") or t.get("ad_spans")
        if not ad_spans and ads_list:
            tdur = max(0.01, t1 - t0)
            spans, cov = [], 0.0
            for a in ads_list:
                ov0, ov1 = max(t0, a["start"]), min(t1, a["end"])
                if ov1 - ov0 >= 1.0:
                    cov += ov1 - ov0
                    spans.append({"id": a.get("id", 0), "start": round(ov0, 2), "end": round(ov1, 2), "ad_type": a.get("ad_type", "sponsor_read"), "sponsor": a.get("sponsor", "Sponsor")})
            if spans:
                ad_spans = spans
                if cov / tdur >= 0.75:
                    is_ad = True
                    ad_obj = spans[0]
        viewer_turns.append({
            "speaker": t["speaker"],
            "start": t0,
            "end": t1,
            "text": t["text"],
            **({"is_ad": True, "ad": ad_obj} if is_ad else {}),
            **({"ad_spans": ad_spans} if ad_spans else {}),
        })

    payload = {
        "context": corr.get("context", {"show": {}, "episode": {}}),
        "speakers": corr.get("speakers", {}),
        "meta": {
            "audio_seconds": tr["audio_seconds"],
            "word_count": len(tr["words"]),
            "transcribe_model": tr.get("model", ""),
            "transcribe_seconds": tr.get("wall_seconds", 0.0),
            "diarize_model": diar.get("model", ""),
            "diarize_seconds": diar.get("wall_seconds", 0.0),
            "correct_adapter": edits.get("adapter", ""),
            "correct_model": resolved_model,
            "correct_seconds": edits.get("wall_seconds", 0.0),
        },
        "diarization": {
            "talk_time": diar.get("talk_time_seconds", {}),
            "segments": [[s["speaker"], s["start"], s["end"]] for s in diar.get("segments", [])],
        },
        "turns": viewer_turns,
        "ads": {
            "method": (ads_data or {}).get("method", ""),
            "model": (ads_data or {}).get("model", ""),
            "list": ads_list,
        } if ads_list else None,
        "edits": {
            "applied": edits.get("applied", []),
            "rejected": edits.get("rejected", []),
        },
        "chapters": {
            "adapter": ch_data.get("adapter", ""),
            "model": ch_data.get("model", ""),
            "mode": ch_data.get("mode", ""),
            "wall_seconds": ch_data.get("wall_seconds", 0.0),
            "list": ch_data.get("chapters", []),
        } if ch_data else None,
    }

    title = payload["context"].get("episode", {}).get("title") or "Podcast Pipeline Viewer"
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_out = HTML_TEMPLATE.replace("__TITLE__", title).replace("__DATA_JSON__", data_json)
    Path(args.out).write_text(html_out)
    print(f"wrote {args.out} ({len(html_out.encode('utf-8')) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
