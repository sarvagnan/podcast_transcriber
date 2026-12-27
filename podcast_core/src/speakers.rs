//! Multilingual speaker credit extraction, transcript evidence selection, vocative voting,
//! phonetic reconciliation, and evidence-ranked speaker resolution.
//! Single source of truth for `web/speaker_names.js`, `web/speaker_evidence.js`,
//! `pipeline/speakers.py`, and `pipeline/speaker_evidence.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

const SPEAKER_CUES_JSON: &str = include_str!("../../web/speaker_cues.json");

#[derive(Debug, Clone, Deserialize)]
struct CuesConfig {
    host: Vec<String>,
    guest: Vec<String>,
    self_cues: Vec<String>,
    signoff: Vec<String>,
    address: Vec<String>,
}

fn load_cues() -> CuesConfig {
    #[derive(Deserialize)]
    struct RawCues {
        host: Vec<String>,
        guest: Vec<String>,
        #[serde(rename = "self")]
        self_cues: Vec<String>,
        signoff: Vec<String>,
        address: Vec<String>,
    }
    match serde_json::from_str::<RawCues>(SPEAKER_CUES_JSON) {
        Ok(r) => CuesConfig {
            host: r.host,
            guest: r.guest,
            self_cues: r.self_cues,
            signoff: r.signoff,
            address: r.address,
        },
        Err(_) => CuesConfig {
            host: Vec::new(),
            guest: Vec::new(),
            self_cues: Vec::new(),
            signoff: Vec::new(),
            address: Vec::new(),
        },
    }
}

struct SpeakerRegexes {
    credit_roles: BTreeMap<String, String>,
    credit_line: Option<Regex>,
    with_split: Option<Regex>,
    list_split: Option<Regex>,
    leading_and: Option<Regex>,
    name_trail_sep: Option<Regex>,
    compact_name: Option<Regex>,
    word_name: Option<Regex>,
    particle: Option<Regex>,
    full_intro: Option<Regex>,
    sign_off: Option<Regex>,
    self_cue: Option<Regex>,
    address_cue: Option<Regex>,
    direct_q: Option<Regex>,
    cjk_suffix: Option<Regex>,
    greeting_cue: Option<Regex>,
    voc_stop_before: Option<Regex>,
    voc_allowed_phrase: Option<Regex>,
    voc_second_person: Option<Regex>,
    voc_lead_in: Option<Regex>,
    voc_follow: Option<Regex>,
    last_word: Option<Regex>,
    cap_start: Option<Regex>,
    first_token_ok: Option<Regex>,
    arabic_full: Option<Regex>,
    private_dash: Option<Regex>,
    private_paren: Option<Regex>,
    pub_label: Option<Regex>,
    url_strip: Option<Regex>,
    author_valid: Option<Regex>,
    author_split: Option<Regex>,
    pair_hosts: Option<Regex>,
    hosted_by_line: Option<Regex>,
    interview_line: Option<Regex>,
    interviewer_line: Option<Regex>,
    conversation_line: Option<Regex>,
    editor_byline: Option<Regex>,
    english_credit: Option<Regex>,
    guest_verb: Option<Regex>,
    title_guest: Option<Regex>,
    french_presenters: Option<Regex>,
    desc_hosted_by: Option<Regex>,
    desc_cohosts: Option<Regex>,
    desc_from_mind: Option<Regex>,
    desc_join_roster: Option<Regex>,
}

// Compile these only when speaker proposals arrive, after prompt preparation.
struct ResolutionRegexes {
    valid_proposed_name: Option<Regex>,
    reply_intro: Option<Regex>,
    handoff_panel: Option<Regex>,
    welcome_dutch: Option<Regex>,
    address_corresp: Option<Regex>,
    welcome_single: Option<Regex>,
    hello_start: Option<Regex>,
    two_cap_words: Option<Regex>,
    alias_address: Option<Regex>,
    alias_note: Option<Regex>,
    opening_im_single: Option<Regex>,
    opening_im_full: Option<Regex>,
    word_token: Option<Regex>,
    self_before: Option<Regex>,
    hello_before: Option<Regex>,
    direct_after_q: Option<Regex>,
    direct_after_explain: Option<Regex>,
    direct_after_why: Option<Regex>,
    early_before_handoff: Option<Regex>,
    early_after_joins: Option<Regex>,
    early_after_you: Option<Regex>,
    joined_by_before: Option<Regex>,
    your_host_re: Option<Regex>,
    welcome_back_re: Option<Regex>,
    thanks_having_re: Option<Regex>,
    corresp_prefix_re: Option<Regex>,
    spoken_word_re: Option<Regex>,
    middle_initial_re: Option<Regex>,
}

fn variants_pattern(labels: &[String]) -> String {
    let mut parts = Vec::new();
    for s in labels {
        parts.push(regex::escape(s));
        let mut chars = s.chars();
        if let Some(first) = chars.next() {
            let cap = first.to_uppercase().collect::<String>() + chars.as_str();
            if cap != *s {
                parts.push(regex::escape(&cap));
            }
        }
        let low = s.to_lowercase();
        if low != *s {
            parts.push(regex::escape(&low));
        }
    }
    parts.join("|")
}

fn speaker_regexes() -> &'static SpeakerRegexes {
    static RE: OnceLock<SpeakerRegexes> = OnceLock::new();
    RE.get_or_init(|| {
        let cues = load_cues();
        let mut credit_roles = BTreeMap::new();
        for label in &cues.host {
            credit_roles.insert(label.clone(), "host".to_string());
        }
        for label in &cues.guest {
            credit_roles.insert(label.clone(), "guest".to_string());
        }

        let name_part = r"[\p{Lu}\p{Lt}][\p{L}\p{M}’\-']+";
        let full_name_cap = format!(
            r"({name_part}(?: (?:[\p{{Lu}}]\.|de|van|von|da|di|del))?(?: {name_part}){{1,2}})"
        );
        let self_filtered: Vec<String> = cues
            .self_cues
            .iter()
            .filter(|s| s.as_str() != "this is" && s.as_str() != "this has been")
            .cloned()
            .collect();
        let self_vars = variants_pattern(&self_filtered);
        let signoff_vars = variants_pattern(&cues.signoff);
        let self_all = cues
            .self_cues
            .iter()
            .map(|s| regex::escape(s))
            .collect::<Vec<_>>()
            .join("|");
        let addr_all = cues
            .address
            .iter()
            .map(|s| regex::escape(s))
            .collect::<Vec<_>>()
            .join("|");
        let full_name_en = r"([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)";

        SpeakerRegexes {
            credit_roles,
            credit_line: Regex::new(r"^(?:[-•–]\s*)?([^:：]{1,40})\s*[:：]\s*(.*)$").ok(),
            with_split: Regex::new(r"(?i)\s+with\s+").ok(),
            list_split: Regex::new(r"(?i)\s*[,;&、，]\s*|\s+(?:and|und|et|en|e|y|i|και|và)\s+")
                .ok(),
            leading_and: Regex::new(r"(?i)^and\s+").ok(),
            name_trail_sep: Regex::new(r"\s+[-–—(]").ok(),
            compact_name: Regex::new(
                r"^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]{2,12}$",
            )
            .ok(),
            word_name: Regex::new(r"^[\p{Lu}\p{Lt}\p{Lo}][\p{L}\p{M}.'’\-]*$").ok(),
            particle: Regex::new(
                r"(?i)^(?:de|del|da|das|do|dos|du|di|van|von|der|den|la|le|al|el|ten|ter)$",
            )
            .ok(),
            full_intro: Regex::new(&format!(
                r"(?:{self_vars}) (?:your host[, ]+)?(?:Dr\. |Prof\. |Brigadier )?{full_name_cap}"
            ))
            .ok(),
            sign_off: Regex::new(&format!(r"{full_name_cap},? (?:{signoff_vars})")).ok(),
            self_cue: Regex::new(&format!(r"(?i)(?:{self_all})")).ok(),
            address_cue: Regex::new(&format!(r"(?i)(?:{addr_all})")).ok(),
            direct_q: Regex::new(
                r"(?:^|[.!?]\s+)[\p{Lu}][\p{L}’'-]+, (?:you|what|how|why|can|do|tell)\b|, [\p{Lu}][\p{L}’'-]+\?$",
            )
            .ok(),
            cjk_suffix: Regex::new(r"[\p{Script=Han}\p{Script=Hangul}]{2,12}(?:です|でした|입니다)")
                .ok(),
            greeting_cue: Regex::new(r"(?:^|[.!?]\s+)(?:Hello|Hey|Hi|Thanks),? [\p{Lu}][\p{L}’'-]+")
                .ok(),
            voc_stop_before: Regex::new(
                r"(?i)\b(?:and|or|of|by|about|with|from|like|for|to|as|than|in|on|at|called|named|say|says|said|saying|ask|asked|asking|told|tells|went|go|goes)$",
            )
            .ok(),
            voc_allowed_phrase: Regex::new(
                r"(?i)\b(?:for you|to you|with you|about you|thank you|thanks to you)$",
            )
            .ok(),
            voc_second_person: Regex::new(
                r"(?i)\b(?:to your point|your point|as you (?:said|were saying|mentioned)|like you (?:said|were saying)|you were saying|for you|to you|with you|agree with you|thank you|hear you|commend you|apologize)$",
            )
            .ok(),
            voc_lead_in: Regex::new(
                r"(?i)^(?:(?:and|but|so|well|now|hey|oh|ok|okay|all right|alright|uh|um|yeah|yes|no|wait|look|listen|actually|honestly)[,\s]+)*$",
            )
            .ok(),
            voc_follow: Regex::new(
                r"(?i)^,\s+(?:you|you['’]re|you['’]ve|you['’]ll|you['’]d|what|how|why|can|could|do|did|don['’]t|tell|are|have|would|where|when|right)\b",
            )
            .ok(),
            last_word: Regex::new(r"[\p{L}\p{N}’'-]+$").ok(),
            cap_start: Regex::new(r"^[\p{Lu}\p{Lt}]").ok(),
            first_token_ok: Regex::new(r"^[\p{Lu}\p{Lt}][\p{L}’'-]{2,}$").ok(),
            arabic_full: Regex::new(r"^\p{Script=Arabic}+(?: \p{Script=Arabic}+)+$").ok(),
            private_dash: Regex::new(r"(?i)\s*[—–-]\s*Private to\s+.*$").ok(),
            private_paren: Regex::new(r"(?i)\s*\(private feed.*?\)$").ok(),
            pub_label: Regex::new(
                r"^(?:the |a )|\b(?:podcasts?|productions?|media|network|radio|studios?|sports|institution|inc|llc)\b",
            )
            .ok(),
            url_strip: Regex::new(r"(?i)\(https?://\S*\)|https?://\S+").ok(),
            author_valid: Regex::new(r"^[\p{L}\p{M}.'’\-]+(?: [\p{L}\p{M}.'’\-]+){1,4}$").ok(),
            author_split: Regex::new(r"(?i)\s*[,;&]\s*|\s+and\s+").ok(),
            pair_hosts: Regex::new(&format!(
                r"\b{full_name_en} and {full_name_en} (?:break down|discuss|talk about|recap)\b"
            ))
            .ok(),
            hosted_by_line: Regex::new(&format!(r"\bwas hosted by {full_name_en}(?:[.,]|$)")).ok(),
            interview_line: Regex::new(&format!(
                r"\b{full_name_en}(?: \([^)]*\))? (?:speaks|talks) with (?:Prof\. |Dr\. )?{full_name_en}"
            ))
            .ok(),
            interviewer_line: Regex::new(&format!(r"\b{full_name_en} talks with\b")).ok(),
            conversation_line: Regex::new(&format!(
                r"{full_name_en}\s+(?:conversa com|conversa con|interviews|sits down with)\b"
            ))
            .ok(),
            editor_byline: Regex::new(
                r"\b([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)\s+[-–—]\s+(?:[Ss]enior |[Mm]anaging |[Ee]xecutive )?(?:[Ee]ditor|[Cc]orrespondent|[Rr]eporter|[Hh]ost)\s*,",
            )
            .ok(),
            english_credit: Regex::new(r"(?i)^\s*(hosts?|hosted by|guests?)\s*:?\s+(.+)").ok(),
            guest_verb: Regex::new(
                r"\b(?:chats with|is joined by|interviews)\s+(?:\S+['’]s |[a-z]+ )?([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)\b",
            )
            .ok(),
            title_guest: Regex::new(&format!(r", with {full_name_en}$")).ok(),
            french_presenters: Regex::new(
                r"((?:\p{Lu}[\p{L}’'-]+ \p{Lu}[\p{L}’'-]+(?:, | et ))+\p{Lu}[\p{L}’'-]+ \p{Lu}[\p{L}’'-]+) reçoivent\b",
            )
            .ok(),
            desc_hosted_by: Regex::new(r"(?i)\bhosted by\s+([^.!?\n]{2,200})").ok(),
            desc_cohosts: Regex::new(&format!(r"\bco-hosts {full_name_en} and {full_name_en}\b"))
                .ok(),
            desc_from_mind: Regex::new(&format!(r"\bfrom the mind of {full_name_en}\b")).ok(),
            desc_join_roster: Regex::new(
                r"\bJoin ([A-Z][\p{L}’-]+(?:, [A-Z][\p{L}’-]+)+,? and [A-Z][\p{L}’-]+)\b",
            )
            .ok(),
        }
    })
}

fn resolution_regexes() -> &'static ResolutionRegexes {
    static RE: OnceLock<ResolutionRegexes> = OnceLock::new();
    RE.get_or_init(|| {
        ResolutionRegexes {
            valid_proposed_name: Regex::new(r"^\p{L}[\p{L}\p{M}.'’\-]*(?: \p{L}[\p{L}\p{M}.'’\-]*){0,4}$")
                .ok(),
            reply_intro: Regex::new(
                r"^(?:[Hh]ello[,! .]+)*[Yy]es, ([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)[,.!]",
            )
            .ok(),
            handoff_panel: Regex::new(
                r"\b(?:[Ll]ast but not least,? |[Jj]oining us [^.!?]{0,85}?\bis |introduce |[Tt]hat is ([A-Z]{2,3}), )(?:Mr\. |Ms\. |Dr\. )?([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)[.!] (?:Hello|Hi|Hey|What's up),? ([\p{L}’'-]+)[.!?]$",
            )
            .ok(),
            welcome_dutch: Regex::new(
                r"(\p{Lu}[\p{L}’-]+ (?:de |van )?\p{Lu}[\p{L}’-]+), (?:(?:jij|je) [^!?]{1,150}[.] )?[Ww]elkom[.!]$",
            )
            .ok(),
            address_corresp: Regex::new(
                r"(?:^|[Cc]orrespondent |[Rr]eporter |[Uu]m, )([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+), (thank you\b|[^.!?]{0,55}\byou\b)",
            )
            .ok(),
            welcome_single: Regex::new(r"\bwelcome, ([A-Z][\p{L}’'-]+) [A-Z][\p{L}’'-]+[.!]$")
                .ok(),
            hello_start: Regex::new(r"^(?:Hello|Hi|Hey)\b").ok(),
            two_cap_words: Regex::new(r"\b([A-Z][a-z]{3,}) ([A-Z][a-z]{2,})\b").ok(),
            alias_address: Regex::new(r"(?:, |^)([A-Z][a-z]{2,}y)[?.,!]").ok(),
            alias_note: Regex::new(r"\b[A-Z][a-z]{2,}y\b").ok(),
            opening_im_single: Regex::new(r"\bim ([a-z]{6,})(?: im |$)").ok(),
            opening_im_full: Regex::new(
                r"\b(?:im|i am|my name is) (?:your host[, ]+)?([a-z]{5,}) ([a-z]+)\b",
            )
            .ok(),
            word_token: Regex::new(r"[\p{L}\p{N}-]+").ok(),
            self_before: Regex::new(
                r"\b(?:im|i am|my name is|this is|soy|me llamo|je suis|je mappelle|ich bin|mein name ist|sono|eu sou|ik ben|nazywam sie)\s+(?:(?:your |the )?(?:co-?)?(?:host|friend)[, ]+)?(?:(?:dr|prof|brigadier) )?$",
            )
            .ok(),
            hello_before: Regex::new(r"^(?:hello|hey|hi)[, ]+$").ok(),
            direct_after_q: Regex::new(r"^, (?:youre |you have |can you |how do you |what do you )")
                .ok(),
            direct_after_explain: Regex::new(r"^, (?:explain$|where do you stand\b)").ok(),
            direct_after_why: Regex::new(r"^,? (?:why |you were |what do you )").ok(),
            early_before_handoff: Regex::new(
                r"\b(?:joined by|joining us is|begin with|welcome|my (?:co-?)?host|my guest(?: for that| today)? is|our old pal|its|hello|hey|hi)[, ]+(?:(?:dr|prof) )?$",
            )
            .ok(),
            early_after_joins: Regex::new(r"^[^,!?]{1,45} (?:is here|joins us)\b").ok(),
            early_after_you: Regex::new(r"\b(?:you|youre|youve|thanks for|welcome)\b").ok(),
            joined_by_before: Regex::new(r"\bjoined by\b.{0,120}$").ok(),
            your_host_re: Regex::new(r"(?i)your host[, ]").ok(),
            welcome_back_re: Regex::new(r"\bwelcome (?:back )?to\b").ok(),
            thanks_having_re: Regex::new(r"\bthanks? (?:you )?for having me\b").ok(),
            corresp_prefix_re: Regex::new(r"(?i)^(?:correspondent|reporter) ").ok(),
            spoken_word_re: Regex::new(r"[\p{L}-]+").ok(),
            middle_initial_re: Regex::new(r"(?:^| )\p{L} ").ok(),
        }
    })
}

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline]
fn prev_is_word(text: &str, idx: usize) -> bool {
    text[..idx].chars().next_back().is_some_and(is_word_char)
}

#[inline]
fn next_is_word(text: &str, idx: usize) -> bool {
    text[idx..].chars().next().is_some_and(is_word_char)
}

#[inline]
fn next_is_letter(text: &str, idx: usize) -> bool {
    text[idx..].chars().next().is_some_and(char::is_alphabetic)
}

#[inline]
fn next_is_letter_or_mark(text: &str, idx: usize) -> bool {
    text[idx..]
        .chars()
        .next()
        .is_some_and(|c| c.is_alphabetic() || is_combining_mark(c))
}

#[inline]
fn next_is_latin_or_greek(text: &str, idx: usize) -> bool {
    text[idx..].chars().next().is_some_and(|c| {
        c.is_ascii_alphabetic()
            || ('\u{00C0}'..='\u{024F}').contains(&c)
            || ('\u{0370}'..='\u{03FF}').contains(&c)
            || ('\u{1F00}'..='\u{1FFF}').contains(&c)
    })
}

pub fn norm_key(name: &str) -> String {
    let stripped: String = name
        .nfkd()
        .filter(|&c| !is_combining_mark(c))
        .collect::<String>()
        .to_lowercase();
    let no_punct: String = stripped
        .chars()
        .filter(|&c| !matches!(c, '\'' | '’' | '.'))
        .collect();
    no_punct.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn public_title(title: &str) -> String {
    let re = speaker_regexes();
    let s1 = match &re.private_dash {
        Some(rx) => rx.replace(title, "").into_owned(),
        None => title.to_string(),
    };
    let s2 = match &re.private_paren {
        Some(rx) => rx.replace(&s1, "").into_owned(),
        None => s1,
    };
    s2.trim().to_string()
}

fn title_labels(show_title: &str) -> BTreeSet<String> {
    let title = norm_key(&public_title(show_title));
    let mut set = BTreeSet::new();
    set.insert(title.clone());
    // Split on `|`, `:`, or ` - ` / ` – ` / ` — `
    let mut cur = String::new();
    let chars: Vec<char> = title.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '|' || c == ':' {
            set.insert(cur.trim().trim_end_matches(['+', ' ']).to_string());
            cur.clear();
            i += 1;
        } else if c.is_whitespace()
            && i + 2 < chars.len()
            && matches!(chars[i + 1], '–' | '—' | '-')
            && chars[i + 2].is_whitespace()
        {
            set.insert(cur.trim().trim_end_matches(['+', ' ']).to_string());
            cur.clear();
            i += 3;
        } else {
            cur.push(c);
            i += 1;
        }
    }
    set.insert(cur.trim().trim_end_matches(['+', ' ']).to_string());
    set
}

fn publisher_label(name: &str, labels: &BTreeSet<String>) -> bool {
    let normalized = norm_key(name);
    labels.contains(&normalized)
        || speaker_regexes()
            .pub_label
            .as_ref()
            .is_some_and(|rx| rx.is_match(&normalized))
}

fn contains_word_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        if !prev_is_word(haystack, idx) && !next_is_word(haystack, end) {
            return true;
        }
        start = idx + haystack[idx..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn credit_line<F>(line: &str, add: &mut F) -> Option<String>
where
    F: FnMut(&str, &str, bool),
{
    let re = speaker_regexes();
    let caps = re.credit_line.as_ref()?.captures(line)?;
    let role_key = caps.get(1)?.as_str().trim().to_lowercase();
    let role = re.credit_roles.get(&role_key)?.clone();
    let rest = caps.get(2)?.as_str();

    let (list_part, guests_part) = if let Some(rx) = &re.with_split
        && let Some(m) = rx.find(rest)
    {
        (&rest[..m.start()], Some(&rest[m.end()..]))
    } else {
        (rest, None)
    };

    let mut parse_names = |value: &str, kind: &str| {
        let parts: Vec<&str> = match &re.list_split {
            Some(rx) => rx.split(value).collect(),
            None => vec![value],
        };
        for part in parts {
            let p1 = match &re.leading_and {
                Some(rx) => rx.replace(part, "").into_owned(),
                None => part.to_string(),
            };
            let p2 = match &re.name_trail_sep {
                Some(rx) => match rx.find(&p1) {
                    Some(m) => &p1[..m.start()],
                    None => p1.as_str(),
                },
                None => p1.as_str(),
            };
            let name = p2.trim().trim_end_matches('.');
            if name.is_empty() {
                continue;
            }
            if re.compact_name.as_ref().is_some_and(|rx| rx.is_match(name)) {
                add(name, kind, true);
                continue;
            }
            let words: Vec<&str> = name.split_whitespace().collect();
            let valid = (2..=5).contains(&words.len())
                && words.iter().enumerate().all(|(i, w)| {
                    re.word_name.as_ref().is_some_and(|rx| rx.is_match(w))
                        || (i > 0 && re.particle.as_ref().is_some_and(|rx| rx.is_match(w)))
                });
            if !valid {
                break;
            }
            add(name, kind, false);
        }
    };

    parse_names(list_part, &role);
    if let Some(g) = guests_part {
        parse_names(g, "guest");
    }
    Some(role)
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PersonCandidate {
    pub name: String,
    #[serde(default = "default_host_role")]
    pub role: String,
}

fn default_host_role() -> String {
    "host".to_string()
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ContextShow {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub people: Vec<PersonCandidate>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ContextEpisode {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub show_notes: String,
    #[serde(default)]
    pub people: Vec<PersonCandidate>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SpeakerContext {
    #[serde(default)]
    pub show: ContextShow,
    #[serde(default)]
    pub episode: ContextEpisode,
}

pub fn speaker_candidates(context: &SpeakerContext) -> Vec<PersonCandidate> {
    let re = speaker_regexes();
    let labels = title_labels(&context.show.title);
    let mut people_keys: BTreeSet<String> = BTreeSet::new();
    let mut people: Vec<PersonCandidate> = Vec::new();

    let mut add = |raw_name: &str, role: &str, explicit: bool| {
        let name = raw_name.split_whitespace().collect::<Vec<_>>().join(" ");
        if name.is_empty()
            || name.chars().count() > 80
            || name
                .chars()
                .any(|c| matches!(c, '@' | '<' | '>' | ':' | '/'))
        {
            return;
        }
        let k = norm_key(&name);
        if people_keys.contains(&k) {
            return;
        }
        if !explicit
            && (publisher_label(&name, &labels)
                || !re
                    .author_valid
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(&name)))
        {
            return;
        }
        people_keys.insert(k);
        people.push(PersonCandidate {
            name,
            role: role.to_string(),
        });
    };

    let add_authors = |text: &str, role: &str, add_fn: &mut dyn FnMut(&str, &str, bool)| {
        if text.is_empty() {
            return;
        }
        let parts: Vec<&str> = match &re.author_split {
            Some(rx) => rx.split(text).collect(),
            None => vec![text],
        };
        for part in parts {
            let cleaned = match &re.leading_and {
                Some(rx) => rx.replace(part.trim(), "").into_owned(),
                None => part.trim().to_string(),
            };
            add_fn(cleaned.trim_end_matches('.'), role, false);
        }
    };

    for p in &context.episode.people {
        add(&p.name, &p.role, true);
    }
    for p in &context.show.people {
        add(&p.name, &p.role, true);
    }

    let notes = match &re.url_strip {
        Some(rx) => rx.replace_all(&context.episode.show_notes, "").into_owned(),
        None => context.episode.show_notes.clone(),
    };

    let mut guests_section = false;
    for raw in notes.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if guests_section
            && (line.starts_with("- ") || line.starts_with("• ") || line.starts_with("– "))
        {
            let rest = line.chars().skip(2).collect::<String>();
            let first_part = rest.split(',').next().unwrap_or("");
            add(first_part, "guest", false);
            continue;
        }
        let role = credit_line(line, &mut add);
        guests_section =
            role.as_deref() == Some("guest") && (line.ends_with(':') || line.ends_with('：'));
        if let Some(rx) = &re.conversation_line
            && let Some(caps) = rx.captures(line)
            && let Some(m) = caps.get(1)
        {
            add(m.as_str(), "host", false);
        }
        if role.is_some() {
            continue;
        }
        if let Some(rx) = &re.pair_hosts
            && let Some(caps) = rx.captures(line)
        {
            if let Some(m) = caps.get(1) {
                add(m.as_str(), "host", false);
            }
            if let Some(m) = caps.get(2) {
                add(m.as_str(), "host", false);
            }
        }
        if let Some(rx) = &re.hosted_by_line
            && let Some(caps) = rx.captures(line)
            && let Some(m) = caps.get(1)
        {
            add(m.as_str(), "host", false);
        }
        if let Some(rx) = &re.interview_line
            && let Some(caps) = rx.captures(line)
        {
            if let Some(m) = caps.get(1) {
                add(m.as_str(), "host", false);
            }
            if let Some(m) = caps.get(2) {
                add(m.as_str(), "guest", false);
            }
        }
        if let Some(rx) = &re.interviewer_line
            && let Some(caps) = rx.captures(line)
            && let Some(m) = caps.get(1)
        {
            add(m.as_str(), "host", false);
        }
        if let Some(rx) = &re.editor_byline {
            for caps in rx.captures_iter(line) {
                if let Some(m) = caps.get(1) {
                    add(m.as_str(), "host", false);
                }
            }
        }
        if let Some(rx) = &re.english_credit
            && let Some(caps) = rx.captures(line)
            && let (Some(label), Some(rest)) = (caps.get(1), caps.get(2))
        {
            let is_guest = label.as_str().to_lowercase().starts_with("guest");
            let (names_s, guests_s) = if let Some(wrx) = &re.with_split
                && let Some(wm) = wrx.find(rest.as_str())
            {
                (
                    &rest.as_str()[..wm.start()],
                    Some(&rest.as_str()[wm.end()..]),
                )
            } else {
                (rest.as_str(), None)
            };
            add_authors(names_s, if is_guest { "guest" } else { "host" }, &mut add);
            if let Some(gs) = guests_s {
                add_authors(gs, "guest", &mut add);
            }
        }
        if let Some(rx) = &re.guest_verb
            && let Some(caps) = rx.captures(line)
            && let Some(m) = caps.get(1)
        {
            add(m.as_str(), "guest", false);
        }
    }

    if let Some(rx) = &re.title_guest
        && let Some(caps) = rx.captures(&context.episode.title)
        && let Some(m) = caps.get(1)
    {
        add(m.as_str(), "guest", false);
    }
    add_authors(&context.episode.author, "host", &mut add);

    for raw in context.show.description.lines() {
        let _ = credit_line(raw.trim(), &mut add);
    }
    if let Some(rx) = &re.french_presenters
        && let Some(caps) = rx.captures(&context.show.description)
        && let Some(m) = caps.get(1)
    {
        for part in m.as_str().split(", ") {
            for name in part.split(" et ") {
                add(name, "host", false);
            }
        }
    }
    if let Some(rx) = &re.desc_hosted_by
        && let Some(caps) = rx.captures(&context.show.description)
        && let Some(m) = caps.get(1)
    {
        add_authors(m.as_str(), "host", &mut add);
    }
    if let Some(rx) = &re.desc_cohosts
        && let Some(caps) = rx.captures(&context.show.description)
    {
        if let Some(m) = caps.get(1) {
            add(m.as_str(), "host", false);
        }
        if let Some(m) = caps.get(2) {
            add(m.as_str(), "host", false);
        }
        if let Some(lrx) = &re.desc_from_mind
            && let Some(lcaps) = lrx.captures(&context.show.description)
            && let Some(lm) = lcaps.get(1)
        {
            add(lm.as_str(), "host", false);
        }
    }
    if let Some(rx) = &re.desc_join_roster
        && let Some(caps) = rx.captures(&context.show.description)
        && let Some(m) = caps.get(1)
    {
        for part in m.as_str().split(", ") {
            let cleaned = part.strip_prefix("and ").unwrap_or(part);
            for first in cleaned.split(" and ") {
                let f = first.trim();
                if !f.is_empty() && contains_word_boundary(&notes, f) {
                    add(f, "host", true);
                }
            }
        }
    }
    add_authors(&context.show.author, "host", &mut add);
    people.truncate(20);
    people
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreditedFirst {
    pub first: String,
    pub key: String,
    pub name: String,
}

pub fn unique_credited_firsts(candidates: &[PersonCandidate]) -> Vec<CreditedFirst> {
    let re = speaker_regexes();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut entries: Vec<CreditedFirst> = Vec::new();

    for p in candidates {
        let name = p.name.trim();
        let raw_first = name.split_whitespace().next().unwrap_or("");
        let k = norm_key(raw_first);
        if k.chars().count() < 3
            || !re
                .first_token_ok
                .as_ref()
                .is_some_and(|rx| rx.is_match(raw_first))
        {
            continue;
        }
        *counts.entry(k.clone()).or_insert(0) += 1;
        entries.push(CreditedFirst {
            first: raw_first.to_string(),
            key: k,
            name: name.to_string(),
        });
    }
    entries
        .into_iter()
        .filter(|e| counts.get(&e.key).copied().unwrap_or(0) == 1)
        .collect()
}

fn find_vocative_hit(text: &str, raw_first: &str) -> Option<(usize, usize)> {
    let re = speaker_regexes();
    let mut start = 0usize;
    while let Some(rel) = text[start..].find(raw_first) {
        let idx = start + rel;
        let end = idx + raw_first.len();
        start = idx + text[idx..].chars().next().map_or(1, char::len_utf8);

        if prev_is_word(text, idx) {
            continue;
        }
        if text[end..]
            .chars()
            .next()
            .is_some_and(|c| is_word_char(c) || c == '’' || c == '\'')
        {
            continue;
        }

        let before = &text[..idx];
        let after = &text[end..];
        let before_trimmed_comma = before.trim_end_matches(|c: char| c.is_whitespace());
        let has_comma_space =
            before.len() > before_trimmed_comma.len() && before_trimmed_comma.ends_with(',');

        // Pattern 1: sentence-final or clause-final vocative ", Name[.!?]"
        if has_comma_space {
            let after_chars: Vec<char> = after.chars().take(2).collect();
            let punct_end = after_chars
                .first()
                .is_some_and(|c| matches!(c, '.' | '!' | '?'))
                && after_chars.get(1).is_none_or(|c| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | '”' | '’' | ')' | ']')
                });
            if punct_end {
                let pre_comma = before_trimmed_comma.trim_end_matches(',').trim();
                let lw = re
                    .last_word
                    .as_ref()
                    .and_then(|rx| rx.find(pre_comma))
                    .map_or("", |m| m.as_str());
                let is_cap_name = re.cap_start.as_ref().is_some_and(|rx| rx.is_match(lw))
                    && !matches!(lw.to_ascii_uppercase().as_str(), "I" | "OK" | "FYI" | "OMG");
                if lw.is_empty() || is_cap_name {
                    continue;
                }
                let stop = re
                    .voc_stop_before
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(pre_comma));
                let allowed = re
                    .voc_allowed_phrase
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(pre_comma));
                if stop && !allowed {
                    continue;
                }
                return Some((idx, end));
            }
            // Pattern 2: parenthetical second-person vocative "to your point, Name,"
            let comma_end = after_chars.first() == Some(&',')
                && after_chars.get(1).is_none_or(|c| c.is_whitespace());
            if comma_end {
                let pre_comma = before_trimmed_comma.trim_end_matches(',').trim();
                if re
                    .voc_second_person
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(pre_comma))
                {
                    return Some((idx, end));
                }
            }
        }

        // Pattern 3: sentence-initial vocative "Name, you/what/how/..."
        if re.voc_follow.as_ref().is_some_and(|rx| rx.is_match(after)) {
            let sent_start = before.rfind(['.', '!', '?']).map_or(0, |p| p + 1);
            let lead = before[sent_start..].trim();
            if re.voc_lead_in.as_ref().is_some_and(|rx| rx.is_match(lead)) {
                return Some((idx, end));
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
struct VocativeHit {
    i: usize,
    at_byte: usize,
    name: String,
    target: i32,
    weight: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeakerTurnInput {
    pub speaker: i32,
    #[serde(default)]
    pub text: String,
}

struct VocativeSummary {
    votes: BTreeMap<String, BTreeMap<i32, (usize, usize)>>,
    addressed_by: BTreeMap<String, BTreeMap<i32, usize>>,
    hits: Vec<VocativeHit>,
}

fn vocative_votes(turns: &[SpeakerTurnInput], candidates: &[PersonCandidate]) -> VocativeSummary {
    let firsts = unique_credited_firsts(candidates);
    let mut votes: BTreeMap<String, BTreeMap<i32, (usize, usize)>> = BTreeMap::new();
    let mut addressed_by: BTreeMap<String, BTreeMap<i32, usize>> = BTreeMap::new();
    let mut hits = Vec::new();
    if firsts.is_empty() {
        return VocativeSummary {
            votes,
            addressed_by,
            hits,
        };
    }

    for (i, turn) in turns.iter().enumerate() {
        let sp = turn.speaker;
        if sp < 0 {
            continue;
        }
        let text = turn.text.as_str();
        let prev = if i > 0 { turns[i - 1].speaker } else { -1 };
        let next = if i + 1 < turns.len() {
            turns[i + 1].speaker
        } else {
            -1
        };
        for cf in &firsts {
            if !text.contains(&cf.first) {
                continue;
            }
            let Some((hit_idx, hit_end)) = find_vocative_hit(text, &cf.first) else {
                continue;
            };
            *addressed_by
                .entry(cf.name.clone())
                .or_default()
                .entry(sp)
                .or_insert(0) += 1;

            let (target, weight) = if prev >= 0 && prev == next && prev != sp {
                (prev, 2usize)
            } else {
                let chars_before = text[..hit_idx].chars().count();
                let chars_after = text[hit_end..].chars().count();
                let near_end = chars_after <= 140;
                let near_start = chars_before <= 140;
                if near_end && !near_start && next >= 0 && next != sp {
                    (next, 1)
                } else if near_start && !near_end && prev >= 0 && prev != sp {
                    (prev, 1)
                } else if near_end && next >= 0 && next != sp && (prev < 0 || prev == sp) {
                    (next, 1)
                } else if near_start && prev >= 0 && prev != sp && (next < 0 || next == sp) {
                    (prev, 1)
                } else {
                    (-1, 0)
                }
            };

            hits.push(VocativeHit {
                i,
                at_byte: hit_idx,
                name: cf.name.clone(),
                target,
                weight,
            });
            if target >= 0 && weight > 0 {
                let entry = votes
                    .entry(cf.name.clone())
                    .or_default()
                    .entry(target)
                    .or_insert((0, i));
                entry.0 += weight;
            }
        }
    }

    VocativeSummary {
        votes,
        addressed_by,
        hits,
    }
}

fn find_full_intro_matches(text: &str) -> Vec<(usize, usize, String)> {
    let re = speaker_regexes();
    let Some(rx) = &re.full_intro else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for caps in rx.captures_iter(text) {
        if let (Some(full), Some(name_m)) = (caps.get(0), caps.get(1))
            && !prev_is_word(text, full.start())
            && !next_is_letter_or_mark(text, name_m.end())
        {
            out.push((full.start(), full.end(), name_m.as_str().to_string()));
        }
    }
    out
}

fn find_signoff_matches(text: &str) -> Vec<(usize, usize, String)> {
    let re = speaker_regexes();
    let Some(rx) = &re.sign_off else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for caps in rx.captures_iter(text) {
        if let (Some(full), Some(name_m)) = (caps.get(0), caps.get(1))
            && !prev_is_word(text, full.start())
            && !next_is_letter(text, full.end())
        {
            out.push((full.start(), full.end(), name_m.as_str().to_string()));
        }
    }
    out
}

fn find_self_cue(text: &str) -> Option<(usize, &str)> {
    let rx = speaker_regexes().self_cue.as_ref()?;
    for m in rx.find_iter(text) {
        if !prev_is_word(text, m.start()) && !next_is_latin_or_greek(text, m.end()) {
            return Some((m.start(), m.as_str()));
        }
    }
    None
}

fn find_address_cue(text: &str) -> Option<(usize, &str)> {
    let rx = speaker_regexes().address_cue.as_ref()?;
    for m in rx.find_iter(text) {
        if !prev_is_word(text, m.start()) && !next_is_letter(text, m.end()) {
            return Some((m.start(), m.as_str()));
        }
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct EvidencePick {
    pub turn: usize,
    pub char_offset: usize,
    pub utf16_offset: usize,
}

pub fn speaker_evidence(
    turns: &[SpeakerTurnInput],
    candidates: &[PersonCandidate],
) -> Vec<EvidencePick> {
    let re = speaker_regexes();
    let mut introductions: BTreeMap<i32, (usize, usize, u8)> = BTreeMap::new();
    let mut exchanges: BTreeMap<i32, (usize, usize, u8)> = BTreeMap::new();

    for (i, turn) in turns.iter().enumerate() {
        let speaker = turn.speaker;
        if speaker < 0 {
            continue;
        }
        let text = turn.text.as_str();
        let self_hit = find_full_intro_matches(text)
            .first()
            .map(|m| m.0)
            .or_else(|| find_signoff_matches(text).first().map(|m| m.0))
            .or_else(|| {
                re.cjk_suffix
                    .as_ref()
                    .and_then(|rx| rx.find(text))
                    .map(|m| m.start())
            });
        let cue = if let Some(at) = self_hit {
            Some((at, 3u8))
        } else if let Some((at, matched)) = find_self_cue(text) {
            let sc = if matched.eq_ignore_ascii_case("this is") {
                1u8
            } else {
                2u8
            };
            Some((at, sc))
        } else {
            None
        };
        if let Some((at, score)) = cue
            && introductions.get(&speaker).map_or(0, |v| v.2) < score
        {
            introductions.insert(speaker, (i, at, score));
        }

        if i + 1 < turns.len() {
            let reply = turns[i + 1].speaker;
            if reply >= 0 && reply != speaker {
                let direct_m = re.direct_q.as_ref().and_then(|rx| rx.find(text));
                let addr_m = if direct_m.is_none() {
                    find_address_cue(text)
                } else {
                    None
                };
                let greet_m = if direct_m.is_none() && addr_m.is_none() {
                    re.greeting_cue.as_ref().and_then(|rx| rx.find(text))
                } else {
                    None
                };
                let hit = direct_m
                    .map(|m| (m.start(), m.as_str(), true))
                    .or_else(|| addr_m.map(|(a, s)| (a, s, false)))
                    .or_else(|| greet_m.map(|m| (m.start(), m.as_str(), false)));
                if let Some((at, matched, is_direct)) = hit {
                    let low = matched.to_lowercase();
                    let rank = if is_direct
                        || low.contains("joined by")
                        || low.contains("joining us")
                        || low.contains("take it away")
                        || low.contains("over to you")
                    {
                        2u8
                    } else {
                        1u8
                    };
                    if exchanges.get(&reply).map_or(0, |v| v.2) < rank {
                        exchanges.insert(reply, (i, at, rank));
                    }
                }
            }
        }
    }

    let mut picks: BTreeMap<usize, usize> = BTreeMap::new();
    for &(i, at, _) in exchanges.values() {
        picks.insert(i, at);
        picks.entry(i + 1).or_insert(0);
    }

    let mut by_name: BTreeMap<String, (VocativeHit, f64)> = BTreeMap::new();
    for h in vocative_votes(turns, candidates).hits {
        let sc = if h.weight > 0 { h.weight as f64 } else { 0.5 };
        if by_name.get(&h.name).map_or(0.0, |v| v.1) < sc {
            by_name.insert(h.name.clone(), (h, sc));
        }
    }
    for (h, _) in by_name.values() {
        picks.entry(h.i).or_insert(h.at_byte);
        if h.i + 1 < turns.len() && turns[h.i + 1].speaker == h.target {
            picks.entry(h.i + 1).or_insert(0);
        } else if h.i > 0 && turns[h.i - 1].speaker == h.target {
            picks.entry(h.i - 1).or_insert(0);
        }
    }
    for &(i, at, _) in introductions.values() {
        picks.insert(i, at);
    }

    picks
        .into_iter()
        .map(|(turn_idx, byte_at)| {
            let txt = turns.get(turn_idx).map_or("", |t| t.text.as_str());
            let clamped = byte_at.min(txt.len());
            EvidencePick {
                turn: turn_idx,
                char_offset: txt[..clamped].chars().count(),
                utf16_offset: txt[..clamped].encode_utf16().count(),
            }
        })
        .collect()
}

fn introduces_credited_name(text: &str, name: &str) -> bool {
    if !text.contains(name) {
        return false;
    }
    let re = speaker_regexes();
    if re.arabic_full.as_ref().is_some_and(|rx| rx.is_match(name)) {
        for prefix in ["اسمي ", "معكم "] {
            let needle = format!("{prefix}{name}");
            let mut start = 0usize;
            while let Some(rel) = text[start..].find(&needle) {
                let idx = start + rel;
                let end = idx + needle.len();
                let ok_before = text[..idx]
                    .chars()
                    .next_back()
                    .is_none_or(|c| c.is_whitespace() || matches!(c, '،' | ',' | '.' | '!' | '?'));
                let ok_after = text[end..]
                    .chars()
                    .next()
                    .is_none_or(|c| matches!(c, '،' | ',' | '.' | '!' | '?' | '؟'));
                if ok_before && ok_after {
                    return true;
                }
                start = idx + text[idx..].chars().next().map_or(1, char::len_utf8);
            }
        }
        return false;
    }
    if !re.compact_name.as_ref().is_some_and(|rx| rx.is_match(name)) {
        return false;
    }
    let is_cjk_sep = |c: char| {
        c.is_whitespace() || matches!(c, '，' | '。' | '！' | '？' | '、' | ',' | '.' | '!' | '?')
    };
    let mut start = 0usize;
    while let Some(rel) = text[start..].find(name) {
        let idx = start + rel;
        let end = idx + name.len();
        start = idx + text[idx..].chars().next().map_or(1, char::len_utf8);
        let before = &text[..idx];
        let after = &text[end..];
        if let Some(pre) = before.strip_suffix("我是")
            && pre.chars().next_back().is_none_or(is_cjk_sep)
            && after.chars().next().is_none_or(is_cjk_sep)
        {
            return true;
        }
        for suf in ["です", "でした", "입니다"] {
            if let Some(after_suf) = after.strip_prefix(suf)
                && after_suf.chars().next().is_none_or(is_cjk_sep)
            {
                let pre = if let Some(s) = before.strip_suffix("私は") {
                    s
                } else {
                    let trimmed = before.trim_end_matches(|c: char| c.is_whitespace());
                    trimmed.strip_suffix("저는").unwrap_or(before)
                };
                if pre.chars().next_back().is_none_or(is_cjk_sep) {
                    return true;
                }
            }
        }
    }
    false
}

fn close_word(x: &str, y: &str) -> bool {
    let xc: Vec<char> = x.chars().collect();
    let yc: Vec<char> = y.chars().collect();
    let (a, b) = if xc.len() > yc.len() {
        (&yc, &xc)
    } else {
        (&xc, &yc)
    };
    if a.len() < 3 || b.len() - a.len() > 1 {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() && a[i] == b[i] {
        i += 1;
    }
    let a_skip = if a.len() == b.len() { 1 } else { 0 };
    a.get(i + a_skip..) == b.get(i + 1..)
}

fn similar_given(a: &str, b: &str) -> bool {
    a == b
        || (a.chars().count() >= 4
            && b.chars().count() >= 4
            && (close_word(a, b) || a.replacen("ph", "v", 1) == b.replacen("ph", "v", 1)))
}

fn sound(s: &str) -> String {
    let t = s.replace("ph", "f").replace("ck", "k").replace('y', "i");
    let mut out = String::with_capacity(t.len());
    let mut prev: Option<char> = None;
    for c in t.chars() {
        if prev != Some(c) {
            out.push(c);
            prev = Some(c);
        }
    }
    out
}

fn compact_surname(s: &str) -> String {
    let mut cur = s.to_string();
    if let Some(rx) = &resolution_regexes().middle_initial_re {
        // Replace single-letter middle initial followed by another letter (non-overlapping)
        let mut out = String::with_capacity(cur.len());
        let mut last = 0usize;
        for m in rx.find_iter(&cur) {
            if next_is_letter(&cur, m.end()) {
                out.push_str(&cur[last..m.start()]);
                last = m.end();
            }
        }
        out.push_str(&cur[last..]);
        cur = out;
    }
    cur.replace([' ', '-'], "")
}

fn strip_vowels(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u'))
        .collect()
}

fn consonants_surname(s: &str) -> String {
    let t = sound(s)
        .replace("cz", "s")
        .replace("sz", "s")
        .replace("sh", "s");
    strip_vowels(&t)
}

fn similar_name(first: &str, last: &str, given: &str, surname: &str) -> bool {
    let a = compact_surname(last);
    let b = compact_surname(surname);
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if first == given && (a == b || close_word(&a, &b)) {
        return true;
    }
    let stem = strip_vowels(first);
    if a == b
        && (similar_given(first, given)
            || (first.chars().count() >= 5
                && stem.chars().count() >= 3
                && stem == strip_vowels(given)))
    {
        return true;
    }
    if first == given && a.chars().count() >= 5 && sound(&a) == sound(&b) {
        return true;
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if first == given
        && a_chars.len().min(b_chars.len()) >= 7
        && a_chars[a_chars.len() - 3..] == b_chars[b_chars.len() - 3..]
    {
        let ca = consonants_surname(&a);
        if ca.chars().count() >= 5 && ca == consonants_surname(&b) {
            return true;
        }
    }
    first.chars().count().min(given.chars().count()) >= 5
        && a_chars.len().min(b_chars.len()) >= 6
        && first.chars().next() == given.chars().next()
        && a_chars.first() == b_chars.first()
        && close_word(first, given)
        && close_word(&sound(&a), &sound(&b))
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawSpeakerRow {
    pub id: i32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub role: String,
    #[serde(default, rename = "rssName")]
    pub rss_name: Option<String>,
    #[serde(default)]
    pub evidence: Option<serde_json::Value>,
}

pub fn resolve_speaker_name(
    name_raw: &str,
    role: &str,
    rss_name: Option<&str>,
    id: i32,
    candidates: &[PersonCandidate],
    match_role: bool,
) -> String {
    let fallback = format!("Speaker {id}");
    let raw = name_raw.trim();
    if role == "unknown" {
        return fallback;
    }
    if role != "host" && role != "guest" {
        return if raw.is_empty() {
            fallback
        } else {
            raw.to_string()
        };
    }
    let pool: Vec<&PersonCandidate> = if match_role {
        candidates.iter().filter(|p| p.role == role).collect()
    } else {
        candidates.iter().collect()
    };
    if let Some(rn) = rss_name
        && let Some(sel) = pool.iter().find(|p| p.name == rn)
    {
        return sel.name.clone();
    }
    let typed = norm_key(raw);
    if let Some(exact) = pool.iter().find(|p| norm_key(&p.name) == typed) {
        return exact.name.clone();
    }
    let typed_parts: Vec<&str> = typed.split(' ').filter(|s| !s.is_empty()).collect();
    let given = typed_parts.first().copied().unwrap_or("");
    let rest = if typed_parts.len() > 1 {
        typed_parts[1..].join(" ")
    } else {
        String::new()
    };
    let matches: Vec<&PersonCandidate> = pool
        .into_iter()
        .filter(|p| {
            let pk = norm_key(&p.name);
            let p_parts: Vec<&str> = pk.split(' ').filter(|s| !s.is_empty()).collect();
            let first = p_parts.first().copied().unwrap_or("");
            let surname = if p_parts.len() > 1 {
                p_parts[1..].join(" ")
            } else {
                String::new()
            };
            (first == given && rest.is_empty()) || similar_name(given, &rest, first, &surname)
        })
        .collect();
    if matches.len() == 1 {
        matches[0].name.clone()
    } else if raw.is_empty() {
        fallback
    } else {
        raw.to_string()
    }
}

#[derive(Debug, Clone)]
struct Clue {
    id: i32,
    name: String,
    score: i32,
    index: Option<usize>,
    mixed: bool,
}

fn last_n_chars(s: &str, n: usize) -> &str {
    let total = s.chars().count();
    if total <= n {
        return s;
    }
    let skip = total - n;
    let byte_idx = s.char_indices().nth(skip).map_or(0, |(b, _)| b);
    &s[byte_idx..]
}

fn first_n_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((b, _)) => &s[..b],
        None => s,
    }
}

fn slice_chars(s: &str, start_ch: usize, len_ch: usize) -> String {
    s.chars().skip(start_ch).take(len_ch).collect()
}

fn record_clue(
    clues: &mut BTreeMap<i32, BTreeMap<String, Clue>>,
    id: i32,
    name: &str,
    score: i32,
    index: Option<usize>,
) {
    if id < 0 {
        return;
    }
    let table = clues.entry(id).or_default();
    let cur = table.get(name).map_or(0, |c| c.score);
    if cur < score {
        table.insert(
            name.to_string(),
            Clue {
                id,
                name: name.to_string(),
                score,
                index,
                mixed: false,
            },
        );
    }
}

fn direct_names(
    turns: &[SpeakerTurnInput],
    people: &[PersonCandidate],
    metadata: &str,
    title: &str,
    labels: &BTreeSet<String>,
    roles: &mut BTreeMap<String, String>,
    clues: &mut BTreeMap<i32, BTreeMap<String, Clue>>,
) {
    let re = resolution_regexes();
    let matches: Vec<Vec<(usize, usize, String)>> = turns
        .iter()
        .map(|t| {
            let mut list = find_full_intro_matches(&t.text);
            list.extend(find_signoff_matches(&t.text));
            list
        })
        .collect();

    let mut hosts: BTreeSet<usize> = BTreeSet::new();
    let title_nospace = title.replace(' ', "");
    for (i, list) in matches.iter().enumerate() {
        if list.len() != 1 || turns[i].speaker < 0 {
            continue;
        }
        let before = norm_key(&turns[i].text[..list[0].0]).replace(' ', "");
        let matches_show = !title.is_empty() && before.ends_with(&format!("thisis{title_nospace}"));
        let matches_host = people
            .iter()
            .any(|p| p.role == "host" && norm_key(&p.name) == norm_key(&list[0].2));
        if !matches_show && !matches_host {
            continue;
        }
        for step in [-1isize, 1isize] {
            for mult in [1isize, 2isize] {
                let j_isize = (i as isize) + step * mult;
                let prev_isize = j_isize - step;
                if j_isize < 0 || prev_isize < 0 {
                    break;
                }
                let j = j_isize as usize;
                let prev_j = prev_isize as usize;
                if j >= turns.len() || prev_j >= turns.len() {
                    break;
                }
                let idx_chars = turns[j].text[..matches[j].first().map_or(0, |m| m.0)]
                    .chars()
                    .count();
                if matches[j].len() != 1
                    || turns[j].speaker < 0
                    || turns[j].speaker == turns[prev_j].speaker
                    || idx_chars > 45
                    || turns[j.min(prev_j)].text.chars().count() > 120
                {
                    break;
                }
                hosts.insert(i);
                hosts.insert(j);
            }
        }
    }

    for (i, turn) in turns.iter().enumerate() {
        let id = turn.speaker;
        if id < 0 {
            continue;
        }
        let text = turn.text.as_str();
        let previous = if i > 0 && turns[i - 1].speaker >= 0 && turns[i - 1].speaker != id {
            norm_key(last_n_chars(&turns[i - 1].text, 200))
        } else {
            String::new()
        };

        for p in people {
            if introduces_credited_name(text, &p.name) {
                record_clue(clues, id, &p.name, 5, Some(i));
            }
        }

        for (m_start, m_end, spoken) in &matches[i] {
            let name = resolve_speaker_name(spoken, "guest", None, id, people, false);
            if publisher_label(&name, labels) {
                continue;
            }
            let full = norm_key(&name);
            let given = full.split(' ').next().unwrap_or("");
            let matched_str = &text[*m_start..*m_end];
            let addressed_host = re
                .your_host_re
                .as_ref()
                .is_some_and(|rx| rx.is_match(matched_str))
                && turns.iter().any(|t| {
                    if t.speaker < 0 || t.speaker == id {
                        return false;
                    }
                    let kt = norm_key(&t.text);
                    let needle = format!(", {given}");
                    let mut st = 0usize;
                    while let Some(rel) = kt[st..].find(&needle) {
                        let e = st + rel + needle.len();
                        if kt[e..]
                            .chars()
                            .next()
                            .is_none_or(|c| matches!(c, ',' | '!' | '?'))
                        {
                            return true;
                        }
                        st = st + rel + 1;
                    }
                    false
                });
            let before_key = norm_key(last_n_chars(&text[..*m_start], 120));
            let host = addressed_host
                || hosts.contains(&i)
                || title.starts_with(&format!("{full} "))
                || re
                    .welcome_back_re
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(&before_key));
            let ok = addressed_host
                || people.iter().any(|p| p.name == name)
                || contains_word_boundary(metadata, &full)
                || contains_word_boundary(&previous, &full)
                || hosts.contains(&i)
                || title.starts_with(&format!("{full} "))
                || (host && contains_word_boundary(metadata, given));
            if !ok {
                continue;
            }
            roles
                .entry(name.clone())
                .or_insert_with(|| if host { "host" } else { "guest" }.to_string());
            record_clue(clues, id, &name, 5, Some(i));
        }

        if let Some(rx) = &re.reply_intro
            && let Some(caps) = rx.captures(text)
            && let Some(m) = caps.get(1)
            && contains_word_boundary(&previous, &format!("introduce {}", norm_key(m.as_str())))
        {
            let name = resolve_speaker_name(m.as_str(), "guest", None, id, people, false);
            if !publisher_label(&name, labels) {
                roles
                    .entry(name.clone())
                    .or_insert_with(|| "guest".to_string());
                record_clue(clues, id, &name, 5, Some(i));
            }
        }

        if i + 1 >= turns.len() {
            continue;
        }
        let next = turns[i + 1].speaker;
        if next < 0 || next == id {
            continue;
        }

        if let Some(rx) = &re.welcome_dutch
            && let Some(caps) = rx.captures(text)
            && let Some(m) = caps.get(1)
        {
            let name = resolve_speaker_name(m.as_str(), "guest", None, next, people, true);
            if people.iter().any(|p| p.role == "guest" && p.name == name) {
                record_clue(clues, next, &name, 3, Some(i));
            }
        }

        if let Some(rx) = &re.handoff_panel
            && let Some(caps) = rx.captures(text)
            && let (Some(spoken_m), Some(addr_m)) = (caps.get(2), caps.get(3))
        {
            let alias = caps.get(1).map(|m| m.as_str());
            let spoken = spoken_m.as_str();
            let address = addr_m.as_str();
            let expected = alias.unwrap_or_else(|| spoken.split(' ').next().unwrap_or(""));
            let initials: String = spoken.split(' ').filter_map(|w| w.chars().next()).collect();
            if address == expected && alias.is_none_or(|a| a == initials) {
                let name = resolve_speaker_name(spoken, "guest", None, id, people, false);
                if !publisher_label(&name, labels) {
                    roles
                        .entry(name.clone())
                        .or_insert_with(|| "guest".to_string());
                    record_clue(clues, next, &name, 3, Some(i));
                }
            }
        }

        if let Some(rx) = &re.address_corresp
            && let Some(caps) = rx.captures(text)
            && let (Some(full_m), Some(spoken_m), Some(tail_m)) =
                (caps.get(0), caps.get(1), caps.get(2))
        {
            let spoken = spoken_m.as_str();
            let next_head = norm_key(first_n_chars(&turns[i + 1].text, 100));
            let goodbye = tail_m.as_str() == "thank you"
                && re
                    .thanks_having_re
                    .as_ref()
                    .is_some_and(|r| r.is_match(&next_head));
            let supported = re
                .corresp_prefix_re
                .as_ref()
                .is_some_and(|r| r.is_match(full_m.as_str()))
                && contains_word_boundary(metadata, &norm_key(spoken));
            if (goodbye || supported) && !publisher_label(spoken, labels) {
                let name = resolve_speaker_name(spoken, "guest", None, id, people, false);
                roles
                    .entry(name.clone())
                    .or_insert_with(|| "guest".to_string());
                record_clue(clues, next, &name, 3, Some(i));
            }
        }

        if let Some(rx) = &re.welcome_single
            && let Some(caps) = rx.captures(text)
            && let Some(m) = caps.get(1)
            && re
                .hello_start
                .as_ref()
                .is_some_and(|r| r.is_match(&turns[i + 1].text))
        {
            let given = norm_key(m.as_str());
            let taken = roles
                .keys()
                .any(|n| norm_key(n).split(' ').next().unwrap_or("") == given);
            if !taken && contains_word_boundary(metadata, &given) {
                roles.insert(m.as_str().to_string(), "guest".to_string());
                record_clue(clues, next, m.as_str(), 3, Some(i));
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedSpeaker {
    pub id: i32,
    pub name: String,
    pub role: String,
    pub evidence: String,
}

pub fn resolve_speakers(
    raw_rows: &[RawSpeakerRow],
    people: &[PersonCandidate],
    turns: &[SpeakerTurnInput],
    context: &SpeakerContext,
) -> Vec<ResolvedSpeaker> {
    let re = resolution_regexes();
    let rows: Vec<&RawSpeakerRow> = raw_rows.iter().filter(|r| r.id >= 0).collect();
    let pub_show_title = public_title(&context.show.title);
    let labels = title_labels(&pub_show_title);

    let mut roles: BTreeMap<String, String> = BTreeMap::new();
    for p in people {
        roles.insert(p.name.clone(), p.role.clone());
    }

    let mut proposed: BTreeMap<i32, String> = BTreeMap::new();
    for row in &rows {
        if row.role != "host" && row.role != "guest" {
            continue;
        }
        let name = resolve_speaker_name(
            &row.name,
            &row.role,
            row.rss_name.as_deref(),
            row.id,
            people,
            false,
        );
        let low = name.to_lowercase();
        let invalid_uncredited = !roles.contains_key(&name)
            && (name.chars().count() > 80
                || low == "unknown"
                || low.starts_with("speaker ")
                || publisher_label(&name, &labels)
                || !re
                    .valid_proposed_name
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(&name)));
        if invalid_uncredited {
            continue;
        }
        proposed.insert(row.id, name.clone());
        roles.entry(name).or_insert_with(|| row.role.clone());
    }

    let meta_joined = [
        pub_show_title.as_str(),
        context.show.description.as_str(),
        context.episode.title.as_str(),
        context.episode.description.as_str(),
        context.episode.show_notes.as_str(),
    ]
    .join(" ");
    let meta_no_urls = match &speaker_regexes().url_strip {
        Some(rx) => rx.replace_all(&meta_joined, "").into_owned(),
        None => meta_joined,
    };
    let metadata = norm_key(&meta_no_urls);

    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    let mut clues: BTreeMap<i32, BTreeMap<String, Clue>> = BTreeMap::new();

    direct_names(
        turns,
        people,
        &metadata,
        &norm_key(&pub_show_title),
        &labels,
        &mut roles,
        &mut clues,
    );

    let mut options: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for name in roles.keys() {
        let first = norm_key(name).split(' ').next().unwrap_or("").to_string();
        options.entry(first).or_default().push(name.clone());
    }

    for t in turns.iter().take(40) {
        let direct_set: BTreeSet<String> = find_full_intro_matches(&t.text)
            .into_iter()
            .map(|(_, _, n)| n)
            .collect();
        if let Some(rx) = &re.two_cap_words {
            for caps in rx.captures_iter(&t.text) {
                if let (Some(g_m), Some(l_m)) = (caps.get(1), caps.get(2)) {
                    let given = g_m.as_str();
                    let last = l_m.as_str();
                    let kg = norm_key(given);
                    if options.contains_key(&kg) {
                        continue;
                    }
                    let kl = norm_key(last);
                    let stem = strip_vowels(&kg);
                    let allow_vowels = direct_set.contains(&format!("{given} {last}"))
                        && given.chars().count() >= 5
                        && stem.chars().count() >= 3;
                    let matched: Vec<String> = people
                        .iter()
                        .filter_map(|p| {
                            let pk = norm_key(&p.name);
                            let parts: Vec<&str> = pk.split(' ').collect();
                            let p_first = parts.first().copied().unwrap_or("");
                            let p_last = parts.last().copied().unwrap_or("");
                            let ok = (close_word(p_last, &kl) && similar_given(p_first, &kg))
                                || (allow_vowels && p_last == kl && strip_vowels(p_first) == stem);
                            ok.then(|| p.name.clone())
                        })
                        .collect();
                    if matched.len() == 1 {
                        options.insert(kg, matched);
                    }
                }
            }
        }
    }

    let double_letter_additions: Vec<(String, Vec<String>)> = options
        .iter()
        .filter_map(|(given, names)| {
            let chars: Vec<char> = given.chars().collect();
            if chars.len() >= 4 && chars[chars.len() - 1] == chars[chars.len() - 2] {
                let base: String = chars[..chars.len() - 1].iter().collect();
                if !options.contains_key(&base) {
                    return Some((base, names.clone()));
                }
            }
            None
        })
        .collect();
    for (base, names) in double_letter_additions {
        options.insert(base, names);
    }

    let notes_no_urls = match &speaker_regexes().url_strip {
        Some(rx) => rx.replace_all(&context.episode.show_notes, "").into_owned(),
        None => context.episode.show_notes.clone(),
    };
    let mut addresses: BTreeMap<String, usize> = BTreeMap::new();
    if let Some(rx) = &re.alias_address {
        for t in turns {
            for caps in rx.captures_iter(&t.text) {
                if let Some(m) = caps.get(1) {
                    *addresses.entry(m.as_str().to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    if let Some(rx) = &re.alias_note {
        let unique_aliases: BTreeSet<&str> =
            rx.find_iter(&notes_no_urls).map(|m| m.as_str()).collect();
        for alias in unique_aliases {
            if addresses.get(alias).copied().unwrap_or(0) < 2 {
                continue;
            }
            let ka = norm_key(alias);
            let stem = &ka[..ka.len().saturating_sub(1)];
            let choices: Vec<&PersonCandidate> = people
                .iter()
                .filter(|p| {
                    norm_key(&p.name)
                        .split(' ')
                        .next()
                        .unwrap_or("")
                        .starts_with(stem)
                })
                .collect();
            if choices.len() == 1
                && !options.contains_key(&ka)
                && norm_key(&choices[0].name)
                    .split(' ')
                    .next()
                    .unwrap_or("")
                    .chars()
                    .count()
                    > alias.chars().count()
            {
                options.insert(ka, vec![choices[0].name.clone()]);
            }
        }
    }

    for (i, t) in turns.iter().enumerate() {
        let id = t.speaker;
        if id < 0 {
            continue;
        }
        *counts.entry(id).or_insert(0) += 1;
        let text = norm_key(&t.text);
        let full_names: Vec<String> = find_full_intro_matches(&t.text)
            .into_iter()
            .map(|(_, _, n)| norm_key(&n))
            .collect();

        if i < 40 {
            if (text.contains("your hosts") || text.split("im ").count() > 2)
                && let Some(rx) = &re.opening_im_single
            {
                for caps in rx.captures_iter(&text) {
                    if let Some(g_m) = caps.get(1) {
                        let given = g_m.as_str();
                        let matched: Vec<&PersonCandidate> = people
                            .iter()
                            .filter(|p| {
                                close_word(norm_key(&p.name).split(' ').next().unwrap_or(""), given)
                            })
                            .collect();
                        if matched.len() == 1 {
                            record_clue(&mut clues, id, &matched[0].name, 4, Some(i));
                        }
                    }
                }
            }
            if let Some(rx) = &re.opening_im_full {
                for caps in rx.captures_iter(&text) {
                    if let (Some(g_m), Some(l_m)) = (caps.get(1), caps.get(2)) {
                        let given = g_m.as_str();
                        let consonants: String = l_m
                            .as_str()
                            .chars()
                            .filter(|c| !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'w' | 'y'))
                            .collect();
                        if consonants.chars().count() < 4 {
                            continue;
                        }
                        let matched: Vec<&PersonCandidate> = people
                            .iter()
                            .filter(|p| {
                                let pk = norm_key(&p.name);
                                let mut parts = pk.split(' ');
                                let first = parts.next().unwrap_or("");
                                let rest_cons: String = parts
                                    .collect::<Vec<_>>()
                                    .join(" ")
                                    .chars()
                                    .filter(|c| {
                                        !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'w' | 'y')
                                    })
                                    .collect();
                                first.starts_with(given) && rest_cons == consonants
                            })
                            .collect();
                        if matched.len() == 1
                            && norm_key(&matched[0].name).split(' ').next().unwrap_or("") != given
                        {
                            record_clue(&mut clues, id, &matched[0].name, 4, Some(i));
                        }
                    }
                }
            }
        }

        if let Some(tok_rx) = &re.word_token {
            for hit in tok_rx.find_iter(&text) {
                let first = hit.as_str();
                let Some(choices) = options.get(first) else {
                    continue;
                };
                let before = &text[..hit.start()];
                let after = &text[hit.start()..];
                let exact: Vec<&String> = choices
                    .iter()
                    .filter(|n| {
                        let kn = norm_key(n);
                        after.starts_with(&kn)
                            && !after[kn.len()..]
                                .chars()
                                .next()
                                .is_some_and(char::is_alphanumeric)
                    })
                    .collect();
                let count_eff = if !exact.is_empty() {
                    exact.len()
                } else {
                    choices.len()
                };
                if count_eff != 1 {
                    continue;
                }
                let credited: Vec<&String> = choices
                    .iter()
                    .filter(|n| people.iter().any(|p| &p.name == *n))
                    .collect();
                let use_credit = credited.len() == 1
                    && exact.len() == 1
                    && exact[0] != credited[0]
                    && first_n_chars(&norm_key(exact[0]), first.chars().count() + 3)
                        == first_n_chars(&norm_key(credited[0]), first.chars().count() + 3);
                let name = if use_credit {
                    credited[0].as_str()
                } else if let Some(ex) = exact.first() {
                    ex.as_str()
                } else {
                    choices[0].as_str()
                };
                let is_credited = credited.iter().any(|c| c.as_str() == name);
                if !is_credited
                    && (!name.contains(' ')
                        || (before.ends_with("this is ") && after.contains(", host of ")))
                {
                    continue;
                }
                if exact.is_empty()
                    && full_names.iter().any(|n| {
                        n.starts_with(&format!("{first} ")) && after.starts_with(n.as_str())
                    })
                {
                    continue;
                }

                let is_self_before = re
                    .self_before
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(before));
                if is_self_before
                    && (!exact.is_empty()
                        || (i < 40
                            && !before.ends_with("this is ")
                            && (people.iter().any(|p| p.name == name)
                                || proposed.get(&id).map(String::as_str) == Some(name))))
                {
                    let sc = if !exact.is_empty() && !use_credit && name.contains(' ') {
                        5
                    } else {
                        4
                    };
                    record_clue(&mut clues, id, name, sc, Some(i));
                    continue;
                }

                if clues
                    .get(&id)
                    .and_then(|t| t.get(name))
                    .is_some_and(|c| c.score == 5)
                {
                    continue;
                }

                if i > 0 {
                    let prev = turns[i - 1].speaker;
                    if re
                        .hello_before
                        .as_ref()
                        .is_some_and(|rx| rx.is_match(before))
                        && prev >= 0
                        && prev != id
                        && proposed.get(&prev).map(String::as_str) == Some(name)
                    {
                        record_clue(&mut clues, prev, name, 3, Some(i));
                        continue;
                    }
                }

                if i + 1 >= turns.len() {
                    continue;
                }
                let other = turns[i + 1].speaker;
                if other < 0 || other == id {
                    continue;
                }
                let after_first = &after[first.len()..];
                let display_first = name.split(' ').next().unwrap_or("");

                if is_credited
                    && re
                        .direct_after_q
                        .as_ref()
                        .is_some_and(|rx| rx.is_match(after_first))
                    && (before.is_empty() || t.text.contains(&format!(". {display_first},")))
                {
                    record_clue(&mut clues, other, name, 3, Some(i));
                    continue;
                }

                if is_credited
                    && before.ends_with(", ")
                    && (after == format!("{first}?")
                        || (after.chars().count() <= 140
                            && after.starts_with(&format!("{first} you "))
                            && contains_word_boundary(last_n_chars(before, 70), "you")))
                {
                    record_clue(&mut clues, other, name, 3, Some(i));
                    continue;
                }

                if is_credited
                    && (re
                        .direct_after_explain
                        .as_ref()
                        .is_some_and(|rx| rx.is_match(after_first))
                        || (before.is_empty()
                            && re
                                .direct_after_why
                                .as_ref()
                                .is_some_and(|rx| rx.is_match(after_first)))
                        || (before.ends_with(", and that is ") && after == first)
                        || (after == format!("{first}?")
                            && t.text.ends_with(&format!(". {display_first}?")))
                        || ((before.ends_with("love you, ") || before.ends_with("take it away, "))
                            && after == first))
                {
                    record_clue(&mut clues, other, name, 3, Some(i));
                    continue;
                }

                if i >= 40 && (exact.is_empty() || !name.contains(' ')) {
                    continue;
                }
                let kn = norm_key(name);
                let full_rest = kn.split(' ').skip(1).collect::<Vec<_>>().join(" ");
                let early_hit = re
                    .early_before_handoff
                    .as_ref()
                    .is_some_and(|rx| rx.is_match(before))
                    || re
                        .early_after_joins
                        .as_ref()
                        .is_some_and(|rx| rx.is_match(after))
                    || (before.is_empty() && after.starts_with(&format!("{first},")))
                    || (!exact.is_empty()
                        && before.is_empty()
                        && after.starts_with(&format!("{kn},"))
                        && re
                            .early_after_you
                            .as_ref()
                            .is_some_and(|rx| rx.is_match(after)))
                    || (is_credited
                        && after == format!("{first} {full_rest}")
                        && (re
                            .joined_by_before
                            .as_ref()
                            .is_some_and(|rx| rx.is_match(before))
                            || (before.ends_with(", ")
                                && i >= 2
                                && turns[i - 2].speaker == id
                                && norm_key(&turns[i - 2].text).contains("introductions"))));
                if early_hit {
                    record_clue(&mut clues, other, name, 3, Some(i));
                }
            }
        }
    }

    // Aggregate direct vocative addresses to uniquely credited first names across the episode.
    let voc = vocative_votes(turns, people);
    for (name, table) in &voc.votes {
        let self_addr = voc.addressed_by.get(name);
        let mut ranked: Vec<(i32, usize, usize)> = table
            .iter()
            .filter_map(|(&id, &(weight, idx))| {
                let outgoing = self_addr.and_then(|m| m.get(&id)).copied().unwrap_or(0);
                (outgoing == 0 || weight >= outgoing * 3).then_some((id, weight, idx))
            })
            .collect();
        ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
        if ranked.is_empty() {
            continue;
        }
        let (top_id, top_weight, top_idx) = ranked[0];
        let runner_weight = ranked.get(1).map_or(0, |r| r.1);
        if ranked.len() == 1 || (top_weight >= 2 && top_weight >= runner_weight * 2) {
            record_clue(&mut clues, top_id, name, 3, Some(top_idx));
        }
    }

    let mut ep_cred_parts: Vec<&str> = vec![
        context.show.author.as_str(),
        context.episode.author.as_str(),
        context.episode.title.as_str(),
        context.episode.show_notes.as_str(),
    ];
    for p in &context.show.people {
        ep_cred_parts.push(p.name.as_str());
    }
    for p in &context.episode.people {
        ep_cred_parts.push(p.name.as_str());
    }
    let episode_credits = norm_key(&ep_cred_parts.join(" "));
    let description = norm_key(&context.show.description);
    let mut spoken_cache: Option<BTreeSet<String>> = None;
    let mut rss_only: Vec<(i32, String)> = Vec::new();

    for row in &rows {
        let id = row.id;
        let Some(name) = proposed.get(&id).cloned() else {
            continue;
        };
        if !name.contains(' ') && !people.iter().any(|p| p.name == name) {
            continue;
        }
        if let Some(ev_idx) = row
            .evidence
            .as_ref()
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            && ev_idx < turns.len()
            && turns[ev_idx].speaker != id
            && ev_idx + 1 < turns.len()
            && turns[ev_idx + 1].speaker == id
            && norm_key(&turns[ev_idx].text).contains(&norm_key(&name))
        {
            record_clue(&mut clues, id, &name, 2, Some(ev_idx));
        }
        let kn = norm_key(&name);
        if description.contains(&kn) && !episode_credits.contains(&kn) {
            let spoken = spoken_cache.get_or_insert_with(|| {
                let mut set = BTreeSet::new();
                if let Some(rx) = &re.spoken_word_re {
                    for t in turns {
                        let kt = norm_key(&t.text);
                        for m in rx.find_iter(&kt) {
                            set.insert(sound(m.as_str()));
                        }
                    }
                }
                set
            });
            let first_sound = sound(kn.split(' ').next().unwrap_or(""));
            if !spoken.contains(&first_sound) {
                continue;
            }
        }
        let no_jr = kn.strip_suffix(" jr").unwrap_or(&kn);
        if name.contains(' ')
            && (people.iter().any(|p| p.name == name)
                || (metadata.contains(no_jr) && counts.get(&id).copied().unwrap_or(0) > 1))
            && clues.get(&id).is_none_or(BTreeMap::is_empty)
        {
            rss_only.push((id, name));
        }
    }

    if rss_only.len() == 1 {
        record_clue(&mut clues, rss_only[0].0, &rss_only[0].1, 1, None);
    }

    let strongest = |list: &[Clue]| -> Vec<Clue> {
        let Some(high) = list.iter().map(|c| c.score).max() else {
            return Vec::new();
        };
        list.iter().filter(|c| c.score == high).cloned().collect()
    };

    let mut claims: BTreeMap<String, Vec<Clue>> = BTreeMap::new();
    for table in clues.values() {
        let vals: Vec<Clue> = table.values().cloned().collect();
        let top = strongest(&vals);
        let roll_call =
            top.len() > 1 && top[0].score == 4 && top.iter().all(|c| c.index == top[0].index);
        for mut claim in top.iter().cloned() {
            let k = norm_key(&claim.name);
            if roll_call {
                claim.score = 2;
            }
            claim.mixed = top.len() > 1;
            claims.entry(k).or_default().push(claim);
        }
    }

    let mut winners: BTreeMap<i32, Clue> = BTreeMap::new();
    for list in claims.values() {
        let top = strongest(list);
        if top.len() == 1 && !top[0].mixed {
            winners.insert(top[0].id, top[0].clone());
        }
    }

    let mut result: Vec<ResolvedSpeaker> = rows
        .iter()
        .map(|row| {
            let id = row.id;
            if let Some(win) = winners.get(&id) {
                let evidence = match win.index {
                    None => format!("RSS only: {}", win.name),
                    Some(idx) => {
                        let text = turns.get(idx).map_or("", |t| t.text.as_str());
                        let given = win.name.split(' ').next().unwrap_or("").to_lowercase();
                        let low = text.to_lowercase();
                        let hit_byte = low.find(&given).or_else(|| {
                            let prefix: String = given.chars().take(5).collect();
                            low.find(&prefix)
                        });
                        let pos_ch = hit_byte
                            .map(|b| low[..b].chars().count().saturating_sub(65))
                            .unwrap_or(0);
                        format!("Turn {idx}: {}", slice_chars(text, pos_ch, 170))
                    }
                };
                ResolvedSpeaker {
                    id,
                    name: win.name.clone(),
                    role: roles
                        .get(&win.name)
                        .cloned()
                        .unwrap_or_else(|| "unknown".to_string()),
                    evidence,
                }
            } else {
                let credit = resolve_speaker_name(&row.name, "host", None, id, people, false);
                if (row.role == "music" || row.role == "clip")
                    && !clues.contains_key(&id)
                    && (!people.iter().any(|p| p.name == credit)
                        || winners.values().any(|w| w.name == credit))
                {
                    ResolvedSpeaker {
                        id,
                        name: row.name.clone(),
                        role: row.role.clone(),
                        evidence: String::new(),
                    }
                } else {
                    ResolvedSpeaker {
                        id,
                        name: format!("Speaker {id}"),
                        role: "unknown".to_string(),
                        evidence: String::new(),
                    }
                }
            }
        })
        .collect();

    let mut uses: BTreeMap<String, usize> = BTreeMap::new();
    for r in &result {
        *uses.entry(norm_key(&r.name)).or_insert(0) += 1;
    }
    for r in &mut result {
        if (r.role == "clip" || r.role == "music")
            && uses.get(&norm_key(&r.name)).copied().unwrap_or(0) > 1
        {
            r.name = format!(
                "{} {}",
                if r.role == "clip" { "Clip" } else { "Music" },
                r.id
            );
        }
    }
    result
}

// Request/Response wrappers for FFI JSON boundary
#[derive(Debug, Deserialize)]
pub struct SpeakerCandidatesRequest {
    #[serde(default)]
    pub context: SpeakerContext,
}

#[derive(Debug, Serialize)]
pub struct SpeakerCandidatesResponse {
    pub candidates: Vec<PersonCandidate>,
}

#[derive(Debug, Deserialize)]
pub struct UniqueFirstsRequest {
    #[serde(default)]
    pub candidates: Vec<PersonCandidate>,
}

#[derive(Debug, Serialize)]
pub struct UniqueFirstsResponse {
    pub firsts: Vec<CreditedFirst>,
}

#[derive(Debug, Deserialize)]
pub struct SpeakerEvidenceRequest {
    #[serde(default)]
    pub turns: Vec<SpeakerTurnInput>,
    #[serde(default)]
    pub candidates: Vec<PersonCandidate>,
}

#[derive(Debug, Serialize)]
pub struct SpeakerEvidenceResponse {
    pub picks: Vec<EvidencePick>,
}

#[derive(Debug, Deserialize)]
pub struct ResolveSpeakerNameRequest {
    pub entry: RawSpeakerRow,
    pub id: i32,
    #[serde(default)]
    pub candidates: Vec<PersonCandidate>,
    #[serde(default = "default_true")]
    pub match_role: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
pub struct ResolveSpeakerNameResponse {
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct ResolveSpeakersRequest {
    #[serde(default)]
    pub rows: Vec<RawSpeakerRow>,
    #[serde(default)]
    pub people: Vec<PersonCandidate>,
    #[serde(default)]
    pub turns: Vec<SpeakerTurnInput>,
    #[serde(default)]
    pub context: SpeakerContext,
}

#[derive(Debug, Serialize)]
pub struct ResolveSpeakersResponse {
    pub speakers: Vec<ResolvedSpeaker>,
}
