//! Published-chapter ad detection, show-notes sponsor extraction, and non-destructive turn/chapter tagging.
//! Single source of truth for `web/ads.js` and `pipeline/ads.py`.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

const NON_SPONSOR_DOMAINS: &[&str] = &[
    "youtube.com",
    "youtu.be",
    "twitter.com",
    "x.com",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "threads.net",
    "mastodon.social",
    "bsky.app",
    "reddit.com",
    "linkedin.com",
    "apple.com",
    "podcasts.apple.com",
    "spotify.com",
    "overcast.fm",
    "pocketcasts.com",
    "patreon.com",
    "substack.com",
    "github.com",
    "wikipedia.org",
    "en.wikipedia.org",
    "imdb.com",
    "letterboxd.com",
    "acast.com",
    "megaphone.fm",
    "simplecast.com",
    "transistor.fm",
    "omny.fm",
    "art19.com",
    "libsyn.com",
    "buzzsprout.com",
    "spreaker.com",
    "podbean.com",
    "anchor.fm",
    "fireside.fm",
    "bit.ly",
    "linktr.ee",
    "tinyurl.com",
    "podcastchoices.com",
    "discord.gg",
    "discord.com",
];

struct AdsRegexes {
    chapter_bracket: Option<Regex>,
    chapter_prefix: Option<Regex>,
    chapter_exact: Option<Regex>,
    sponsor_start: Option<Regex>,
    sponsor_stop: Option<Regex>,
    bullet_url: Option<Regex>,
    colon_url: Option<Regex>,
    inline_sponsor: Option<Regex>,
    any_url: Option<Regex>,
    skip_label: Option<Regex>,
    skip_prefix_words: Option<Regex>,
    and_split: Option<Regex>,
}

fn ads_regexes() -> &'static AdsRegexes {
    static RE: OnceLock<AdsRegexes> = OnceLock::new();
    RE.get_or_init(|| AdsRegexes {
        chapter_bracket: Regex::new(
            r"(?i)^(?:[\[(]\s*(?:ads?|sponsors?|sponsored|advertisements?)\s*[\])]\s*(?:[-–—:|]\s*)?(.*)|(.*?)\s*[\[(]\s*(?:ads?|sponsors?|sponsored|advertisements?)\s*[\])])$",
        )
        .ok(),
        chapter_prefix: Regex::new(
            r"(?i)^(?:sponsored\s+by\s+|(?:ads?|sponsors?|sponsored|advertisements?)(?:\s+(?:break|read|spot|segment|message))?(?:\s*#?\d+)?(?:\s*[:|]\s*|\s+[-–—]\s*|\s*[–—]\s*))(.*)$",
        )
        .ok(),
        chapter_exact: Regex::new(
            r"(?i)^(?:ads?|sponsors?|advertisements?|(?:ad|sponsor)\s+(?:break|read|spot|segment|message))(?:\s*#?\d+)?$",
        )
        .ok(),
        sponsor_start: Regex::new(
            r"(?i)(?:this episode(?: of .{1,60})? is |today'?s (?:episode|show) is |show is )?(?:sponsored by|brought to you by|sponsors\s*:)",
        )
        .ok(),
        sponsor_stop: Regex::new(
            r"(?i)\n\s*(?:---+|\*\*\*+|(?:links(?:\s+and\s+show\s+notes)?|show\s+notes|chapters|follow\s+us[^\n]*|subscribe|credits|hosts|hosted\s+on|join\s+the\s+discord|intro/outro|learn\s+more\s+about\s+your\s+ad)\b)",
        )
        .ok(),
        bullet_url: Regex::new(
            r"(?:^|\n|\s)[\-*•]\s*([A-Z0-9][A-Za-z0-9 &'.+\-]{1,40}?)\s*\((https?://[^\s)]+)\)",
        )
        .ok(),
        colon_url: Regex::new(
            r"(?:^|\n|\s)([A-Z0-9][A-Za-z0-9 &'.+\-]{1,35}?)\s*[:\-–]\s*(https?://[^\s)]+)",
        )
        .ok(),
        inline_sponsor: Regex::new(
            r"(?i)(?:brought to you by|sponsored by)\s+([A-Z][A-Za-z0-9 &'.+\-]{1,38}?)(?:[.,;\n)]|\s+(?:and\s+listener|use\s+code|get\s+|save\s+|visit\s+|go\s+to\s+|create\s+))",
        )
        .ok(),
        any_url: Regex::new(r"https?://([^\s)\x22'>]+)").ok(),
        skip_label: Regex::new(r"(?i)(?:podcast network|feedback|patreon|membership)").ok(),
        skip_prefix_words: Regex::new(r"(?i)\b(?:sponsored by|brought to you by|sponsors)\b").ok(),
        and_split: Regex::new(r"(?i)\s+and\s+").ok(),
    })
}

fn norm_host(url_or_domain: &str) -> String {
    let s = url_or_domain.trim().to_lowercase();
    if s.is_empty() {
        return String::new();
    }
    let after_scheme = match s.find("://") {
        Some(idx) => &s[idx + 3..],
        None => s.as_str(),
    };
    let host_port = after_scheme.split('/').next().unwrap_or("");
    let host = host_port.split(':').next().unwrap_or("");
    host.strip_prefix("www.").unwrap_or(host).to_string()
}

fn host_root(host: &str) -> String {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() >= 2 {
        format!("{}.{}", parts[parts.len() - 2], parts[parts.len() - 1])
    } else {
        host.to_string()
    }
}

fn is_non_sponsor_domain(host: &str, root: &str) -> bool {
    NON_SPONSOR_DOMAINS.iter().any(|&d| d == host || d == root)
}

/// Return sponsor string (`""` if generic ad marker) when a published chapter title explicitly
/// denotes an ad/sponsor, or `None` for normal editorial chapters.
pub fn published_chapter_ad_sponsor(title: &str) -> Option<String> {
    let raw = title.trim();
    if raw.is_empty() {
        return None;
    }
    let re = ads_regexes();
    let sponsor_raw = if let Some(rx) = &re.chapter_bracket
        && let Some(caps) = rx.captures(raw)
    {
        caps.get(1)
            .or_else(|| caps.get(2))
            .map_or("", |m| m.as_str())
    } else if let Some(rx) = &re.chapter_prefix
        && let Some(caps) = rx.captures(raw)
    {
        caps.get(1).map_or("", |m| m.as_str())
    } else if re.chapter_exact.as_ref().is_some_and(|rx| rx.is_match(raw)) {
        ""
    } else {
        return None;
    };

    let mut sponsor = sponsor_raw.trim().to_string();
    if sponsor.chars().count() > 48 || sponsor.contains('(') {
        let cleaned = sponsor
            .split('(')
            .next()
            .unwrap_or("")
            .split(" - ")
            .next()
            .unwrap_or("")
            .trim();
        if !cleaned.is_empty() {
            sponsor = cleaned.to_string();
        }
    }
    Some(sponsor.chars().take(48).collect())
}

#[derive(Debug, Clone, Deserialize)]
pub struct PublishedChapterInput {
    #[serde(default)]
    pub title: String,
    #[serde(rename = "startTime")]
    pub start_time: f64,
    #[serde(default, rename = "endTime")]
    pub end_time: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PublishedChapterAdsRequest {
    pub chapters: Vec<PublishedChapterInput>,
    #[serde(default)]
    pub duration: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdSpanOut {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    pub ad_type: String,
    pub sponsor: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PublishedChapterAdsResponse {
    pub ads: Vec<AdSpanOut>,
}

pub fn ads_from_published_chapters(
    chapters: &[PublishedChapterInput],
    duration: f64,
) -> Vec<AdSpanOut> {
    let mut ads = Vec::new();
    for (i, ch) in chapters.iter().enumerate() {
        let Some(sponsor) = published_chapter_ad_sponsor(&ch.title) else {
            continue;
        };
        let start = ch.start_time;
        let end = ch
            .end_time
            .or_else(|| chapters.get(i + 1).map(|n| n.start_time))
            .unwrap_or(duration);
        if !start.is_finite() || !end.is_finite() || end <= start {
            continue;
        }
        let s_r = (start * 100.0).round() / 100.0;
        let e_r = (end * 100.0).round() / 100.0;
        ads.push(AdSpanOut {
            id: ads.len(),
            start: s_r,
            end: e_r,
            duration: ((e_r - s_r) * 100.0).round() / 100.0,
            ad_type: "sponsor_read".to_string(),
            sponsor,
            reason: format!("Published chapter: {}", ch.title.trim()),
        });
    }
    ads
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ShowMeta {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub link: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct EpisodeMeta {
    #[serde(default)]
    pub link: String,
    #[serde(default)]
    pub show_notes: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub summary: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ExtractSponsorsRequest {
    #[serde(default)]
    pub show: ShowMeta,
    #[serde(default)]
    pub episode: EpisodeMeta,
}

#[derive(Debug, Clone, Serialize)]
pub struct SponsorEntry {
    pub name: String,
    pub domain: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExtractSponsorsResponse {
    pub sponsors: Vec<SponsorEntry>,
}

fn title_case_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

pub fn extract_show_notes_sponsors(req: &ExtractSponsorsRequest) -> Vec<SponsorEntry> {
    let show_title = req.show.title.trim().to_lowercase();
    let mut own_hosts = BTreeSet::new();
    let mut own_roots = BTreeSet::new();
    for link in [&req.show.link, &req.episode.link] {
        let h = norm_host(link);
        if !h.is_empty() {
            own_roots.insert(host_root(&h));
            own_hosts.insert(h);
        }
    }
    let sn = if !req.episode.show_notes.is_empty() {
        &req.episode.show_notes
    } else if !req.episode.description.is_empty() {
        &req.episode.description
    } else {
        &req.episode.summary
    };
    if sn.trim().is_empty() {
        return Vec::new();
    }

    let re = ads_regexes();
    let mut sponsors: Vec<SponsorEntry> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let mut add_sponsor = |name: &str, domain: &str| {
        let trimmed = name
            .trim_start_matches(['-', '*', '•', ' ', '\t'])
            .trim_matches(|c: char| {
                c.is_whitespace()
                    || matches!(
                        c,
                        ':' | '.' | ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\''
                    )
            });
        let mut clean = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
        let host = norm_host(domain);
        let root = if host.is_empty() {
            String::new()
        } else {
            host_root(&host)
        };
        if !host.is_empty()
            && (own_hosts.contains(&host)
                || own_roots.contains(&root)
                || is_non_sponsor_domain(&host, &root))
        {
            return;
        }
        if clean.is_empty() && !host.is_empty() {
            clean = title_case_first(host.split('.').next().unwrap_or(""));
        }
        let len = clean.chars().count();
        if !(2..=50).contains(&len) {
            return;
        }
        let low = clean.to_lowercase();
        if matches!(
            low.as_str(),
            "links"
                | "show notes"
                | "chapters"
                | "sponsors"
                | "sponsor"
                | "listener support"
                | "members"
                | "membership"
        ) {
            return;
        }
        if !show_title.is_empty()
            && (low == show_title || (low.chars().count() >= 4 && show_title.contains(&low)))
        {
            return;
        }
        if re.skip_label.as_ref().is_some_and(|rx| rx.is_match(&low)) {
            return;
        }
        let key = if !host.is_empty() { host.clone() } else { low };
        if !seen.insert(key) {
            return;
        }
        sponsors.push(SponsorEntry {
            name: clean,
            domain: host,
        });
    };

    if let Some(start_rx) = &re.sponsor_start {
        for m in start_rx.find_iter(sn) {
            let mut end_idx = (m.start() + 1600).min(sn.len());
            while end_idx < sn.len() && !sn.is_char_boundary(end_idx) {
                end_idx += 1;
            }
            let mut chunk = &sn[m.start()..end_idx];
            if let Some(stop_rx) = &re.sponsor_stop
                && let Some(sm) = stop_rx.find(chunk)
                && sm.start() > 15
            {
                chunk = &chunk[..sm.start()];
            }
            if let Some(rx) = &re.bullet_url {
                for caps in rx.captures_iter(chunk) {
                    if let (Some(n), Some(u)) = (caps.get(1), caps.get(2)) {
                        add_sponsor(n.as_str(), u.as_str());
                    }
                }
            }
            if let Some(rx) = &re.colon_url {
                for caps in rx.captures_iter(chunk) {
                    if let (Some(n), Some(u)) = (caps.get(1), caps.get(2))
                        && !re
                            .skip_prefix_words
                            .as_ref()
                            .is_some_and(|s| s.is_match(n.as_str()))
                    {
                        add_sponsor(n.as_str(), u.as_str());
                    }
                }
            }
            if let Some(rx) = &re.inline_sponsor {
                for caps in rx.captures_iter(chunk) {
                    if let Some(n) = caps.get(1) {
                        if let Some(split_rx) = &re.and_split {
                            for part in split_rx.split(n.as_str()) {
                                add_sponsor(part, "");
                            }
                        } else {
                            add_sponsor(n.as_str(), "");
                        }
                    }
                }
            }
            if let Some(rx) = &re.any_url {
                for caps in rx.captures_iter(chunk) {
                    if let Some(u) = caps.get(1) {
                        let full = format!("https://{}", u.as_str());
                        let host = norm_host(&full);
                        if !host.is_empty() {
                            let label = title_case_first(host.split('.').next().unwrap_or(""));
                            add_sponsor(&label, &host);
                        }
                    }
                }
            }
        }
    }

    sponsors
}

#[derive(Debug, Clone, Deserialize)]
pub struct TagTurnInput {
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TagChapterInput {
    #[serde(rename = "startTime", default)]
    pub start_time: f64,
    #[serde(rename = "endTime", default)]
    pub end_time: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TagAdInput {
    #[serde(default)]
    pub id: usize,
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub ad_type: String,
    #[serde(default)]
    pub sponsor: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TagAdsRequest {
    #[serde(default)]
    pub turns: Vec<TagTurnInput>,
    #[serde(default)]
    pub chapters: Vec<TagChapterInput>,
    #[serde(default)]
    pub ads: Vec<TagAdInput>,
    #[serde(default)]
    pub duration: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TaggedAdSpan {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub ad_type: String,
    pub sponsor: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnTagResult {
    pub is_ad: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ad: Option<TaggedAdSpan>,
    pub ad_spans: Vec<TaggedAdSpan>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChapterTagResult {
    pub is_ad: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ad_sponsor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ad_type: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TagAdsResponse {
    pub turn_tags: Vec<TurnTagResult>,
    pub chapter_tags: Vec<ChapterTagResult>,
}

pub fn tag_turns_and_chapters_with_ads(req: &TagAdsRequest) -> TagAdsResponse {
    let mut turn_tags = Vec::with_capacity(req.turns.len());
    for t in &req.turns {
        let t0 = if t.start.is_finite() { t.start } else { 0.0 };
        let t1 = if t.end.is_finite() { t.end } else { t0 };
        let tdur = (t1 - t0).max(0.01);
        let mut spans = Vec::new();
        let mut cov = 0.0f64;
        for ad in &req.ads {
            let ov0 = t0.max(ad.start);
            let ov1 = t1.min(ad.end);
            if ov1 - ov0 >= 1.0 || (ad.ad_type == "manual" && ov1 > ov0) {
                cov += ov1 - ov0;
                spans.push(TaggedAdSpan {
                    id: ad.id,
                    start: (ov0 * 100.0).round() / 100.0,
                    end: (ov1 * 100.0).round() / 100.0,
                    ad_type: ad.ad_type.clone(),
                    sponsor: ad.sponsor.clone(),
                });
            }
        }
        let is_ad = !spans.is_empty() && (cov / tdur) >= 0.75;
        let ad = if is_ad { spans.first().cloned() } else { None };
        turn_tags.push(TurnTagResult {
            is_ad,
            ad,
            ad_spans: spans,
        });
    }

    let mut chapter_tags = Vec::with_capacity(req.chapters.len());
    for (i, ch) in req.chapters.iter().enumerate() {
        let c0 = if ch.start_time.is_finite() {
            ch.start_time
        } else {
            0.0
        };
        let fallback_end = if i + 1 < req.chapters.len() {
            req.chapters[i + 1].start_time
        } else if req.duration > c0 {
            req.duration
        } else {
            c0 + 60.0
        };
        let c1 = ch
            .end_time
            .filter(|v| v.is_finite())
            .unwrap_or(fallback_end);
        let cdur = (c1 - c0).max(0.01);
        let mut best: Option<&TagAdInput> = None;
        let mut best_ov = 0.0f64;
        for ad in &req.ads {
            let ov = c1.min(ad.end) - c0.max(ad.start);
            if ov > best_ov {
                best_ov = ov;
                best = Some(ad);
            }
        }
        if let Some(b) = best
            && best_ov / cdur >= 0.65
        {
            chapter_tags.push(ChapterTagResult {
                is_ad: true,
                ad_sponsor: Some(b.sponsor.clone()),
                ad_type: Some(b.ad_type.clone()),
            });
        } else {
            chapter_tags.push(ChapterTagResult {
                is_ad: false,
                ad_sponsor: None,
                ad_type: None,
            });
        }
    }

    TagAdsResponse {
        turn_tags,
        chapter_tags,
    }
}
