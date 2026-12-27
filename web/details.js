// The processing panel and downloads are only used with a loaded transcript.
import { fmtTime } from "./rss.js";
import { speakerLabel } from "./player.js";
import { setupExports, exportMarkdown, exportChaptersJson } from "./exports.js";
import { UNKNOWN } from "./combine.js";

const $ = id => document.getElementById(id);
const COLORS = ["#2563eb", "#059669", "#d97706", "#9333ea", "#dc2626", "#0891b2", "#4f46e5", "#be185d"];

export function setupDetails({ state, player, quickEdit, playClipAt, showTranscript, getAudio }) {
    function playSpeakerClip(speakerId) {
        if (!state.combined) return;
        // Find longest turn for this speaker to give a clear 5-second preview
        const spTurns = state.combined.turns.filter((t) => t.speaker === speakerId);
        if (!spTurns.length) return;
        const best = [...spTurns].sort((a, b) => (b.end - b.start) - (a.end - a.start))[0];
        const durSec = Math.min(5.0, Math.max(1.5, best.end - best.start));
        playClipAt(best.start, durSec);
    }

    function renderAds() {
        const card = $("ads-card");
        const list = $("ads-list");
        if (!state.ads || !state.ads.length) {
            card.hidden = true;
            list.innerHTML = "";
            return;
        }
        list.innerHTML = "";
        for (const ad of state.ads) {
            const row = document.createElement("div");
            row.className = "ad-row";
            row.innerHTML = `
                <button type="button" class="ch-ts" data-ad-jump="${ad.start}">${fmtTime(ad.start)}–${fmtTime(ad.end)}</button>
                <span class="ad-badge">${ad.ad_type === "manual" ? "AD" : ad.ad_type === "dai_ad" ? "DAI AD" : "SPONSOR"}${ad.sponsor ? " · " + ad.sponsor.replace(/</g, "&lt;") : ""}</span>
                <span class="muted">(${Math.round(ad.duration)}s)</span>
                <button type="button" class="btn-mini" data-ad-play="${ad.start}">▶ 5s</button>
                <span class="ch-sum">${(ad.reason || "").replace(/</g, "&lt;")}</span>
            `;
            list.appendChild(row);
        }
        list.querySelectorAll("[data-ad-play]").forEach((btn) => {
            btn.addEventListener("click", () => playClipAt(Number(btn.dataset.adPlay), 5.0));
        });
        list.querySelectorAll("[data-ad-jump]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const t = Number(btn.dataset.adJump);
                const turns = $("transcript-list").querySelectorAll(".turn");
                for (const el of turns) {
                    if (Number(el.dataset.end) >= t + 0.5) {
                        el.scrollIntoView({ behavior: "smooth", block: "start" });
                        break;
                    }
                }
            });
        });
        card.hidden = false;
    }

    function renderSpeakersAndTranscript({ namesOnly = false, keepTranscript = false } = {}) {
        if (!state.combined) return;
        $("diagnostics").hidden = false;
        if (namesOnly) player.setSpeakerNames(state.speakerMap);
        else if (!keepTranscript) showTranscript();
        const spIds = [...new Set(state.combined.turns.map((t) => t.speaker))].sort((a, b) => a - b);
        const spContainer = $("speakers-list");
        spContainer.innerHTML = "";

        for (const sp of spIds) {
            if (sp === UNKNOWN) continue;
            const entry = state.speakerMap.get(sp) || { name: `Speaker ${sp}`, role: "unknown", evidence: "" };
            const talkSec = state.diarResult?.talkTime?.[sp] ?? 0;
            const row = document.createElement("div");
            row.className = "speaker-row";
            row.innerHTML = `
                <span class="dot" style="background:${COLORS[sp % COLORS.length]}"></span>
                <span class="sp-id">S${sp}</span>
                <input type="text" class="sp-input" data-sp="${sp}" />
                <span class="sp-role"></span>
                <span class="sp-time">${talkSec.toFixed(1)}s</span>
                <button type="button" class="btn-mini" data-play="${sp}">▶ 5s</button>
                <span class="sp-ev"></span>
            `;
            row.querySelector(".sp-input").value = entry.name;
            row.querySelector(".sp-role").textContent = entry.role || "unknown";
            row.querySelector(".sp-ev").textContent = entry.evidence || "";
            spContainer.appendChild(row);
        }

        spContainer.querySelectorAll(".sp-input").forEach((inp) => {
            inp.addEventListener("input", (e) => {
                const sp = Number(e.target.dataset.sp);
                const cur = state.speakerMap.get(sp) || { name: "", role: "unknown", evidence: "" };
                quickEdit(cur, "name", e.target.value);
                state.speakerMap.set(sp, cur);
                player.setSpeakerNames(state.speakerMap);
                renderTranscriptOnly();
            });
        });
        spContainer.querySelectorAll("[data-play]").forEach((btn) => {
            btn.addEventListener("click", () => playSpeakerClip(Number(btn.dataset.play)));
        });

        renderTranscriptOnly();
        $("results-card").hidden = false;
    }

    function renderTranscriptOnly() {
        if (!state.combined) return;
        const q = ($("search-box").value || "").trim().toLowerCase();
        const hideAds = $("hide-ads")?.checked ?? false;
        const out = $("transcript-list");
        const html = [];
        const seen = new Set();
        for (const t of state.combined.turns) {
            const name = state.speakerMap.get(t.speaker)?.name || `Speaker ${t.speaker}`;
            const label = speakerLabel(seen, t.speaker, name);
            if (hideAds && t.is_ad) continue;
            if (q && !t.text.toLowerCase().includes(q) && !name.toLowerCase().includes(q)) continue;
            const color = t.speaker === UNKNOWN ? "inherit" : COLORS[t.speaker % COLORS.length];
            let adBadges = "";
            if (t.is_ad && t.ad) {
                adBadges = `<span class="ad-badge">AD · ${(t.ad.sponsor || "Sponsor").replace(/</g, "&lt;")}</span>`;
            } else if (t.ad_spans?.length) {
                adBadges = t.ad_spans
                    .map((s) => `<span class="ad-badge">AD ${fmtTime(s.start)}–${fmtTime(s.end)} · ${(s.sponsor || "Sponsor").replace(/</g, "&lt;")}</span>`)
                    .join(" ");
            }
            html.push(
                `<div class="turn${t.is_ad ? " turn-ad" : ""}" data-start="${t.start}" data-end="${t.end}">
                    <div class="turn-head">
                        <span class="ts">${fmtTime(t.start)}</span>
                        <span class="spk" style="color:${color}">${label.replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</span>
                        ${adBadges}
                    </div>
                    <div class="turn-text">${t.text.replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</div>
                </div>`,
            );
        }
        out.innerHTML = html.join("");
    }

    $("search-box").addEventListener("input", renderTranscriptOnly);
    $("hide-ads")?.addEventListener("change", renderTranscriptOnly);
    $("export-md-btn").addEventListener("click", () => exportMarkdown(state));
    $("export-chapters-btn").addEventListener("click", () => exportChaptersJson(state));

    return {
        renderAds, renderSpeakersAndTranscript, renderTranscriptOnly,
        exportButton: setupExports($("player"), state, getAudio),
    };
}
