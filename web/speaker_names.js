import { publicTitle } from "./rss.js";
import { creditLine, fullIntro, signOff, introducesCreditedName, vocativeVotes } from "./speaker_evidence.js";

// Keep the feed spelling for display. Normalize only for comparison.
const key = name => name.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase()
    .replace(/['’.]/g, "").replace(/\s+/g, " ").trim();

function titleLabels(show) {
    const title = key(publicTitle(show.title));
    return new Set([title, ...title.split(/[|:]|\s[–—-]\s/).map(s => s.trim().replace(/[+ ]+$/, ""))]);
}

// Keep RSS authors and uncredited model suggestions subject to the same filter.
function publisherLabel(name, labels) {
    const normalized = key(name);
    return labels.has(normalized) ||
        /^(the |a )|\b(podcasts?|productions?|media|network|radio|studios?|sports|institution|inc|llc)\b/.test(normalized);
}

export function speakerCandidates(context) {
    const show = context?.show || {}, episode = context?.episode || {};
    const labels = titleLabels(show);
    const people = new Map();
    function add(name, role, explicit = false) {
        name = name.trim().replace(/\s+/g, " ");
        if (!name || name.length > 80 || /[@<>:/]/.test(name) || people.has(key(name))) return;
        // Author tags often contain a network or the show's title.
        if (!explicit && (publisherLabel(name, labels) ||
            !/^[\p{L}\p{M}.'’\-]+(?: [\p{L}\p{M}.'’\-]+){1,4}$/u.test(name))) return;
        people.set(key(name), { name, role });
    }
    function addAuthors(text, role = "host") {
        for (const part of (text || "").split(/\s*[,;&]\s*|\s+and\s+/i)) {
            add(part.trim().replace(/^and\s+/i, "").replace(/\.$/, ""), role);
        }
    }
    for (const source of [episode, show]) {
        for (const person of source.people || []) add(person.name, person.role, true);
    }
    const notes = (episode.show_notes || "").replace(/\(https?:\/\/\S*\)|https?:\/\/\S+/gi, "");
    const fullName = String.raw`([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)`;
    const pair = new RegExp(String.raw`\b${fullName} and ${fullName} (?:break down|discuss|talk about|recap)\b`, "u");
    const hosted = new RegExp(String.raw`\bwas hosted by ${fullName}(?=[.,]|$)`, "u");
    const interview = new RegExp(String.raw`\b${fullName}(?: \([^)]*\))? (?:speaks|talks) with (?:Prof\. |Dr\. )?${fullName}`, "u");
    const interviewer = new RegExp(String.raw`\b${fullName} talks with\b`, "u");
    // Episode-specific roles take precedence over a show's rotating roster.
    const conversation = new RegExp(fullName + "\\s+(?:conversa com|conversa con|interviews|sits down with)\\b", "u");
    let guests = false;
    for (const raw of notes.split(/\r?\n/)) {
        const line = raw.trim();
        if (!line) continue;
        if (guests && /^[-•–] /.test(line)) {
            add(line.slice(2).split(",")[0], "guest");
            continue;
        }
        const role = creditLine(line, add);
        guests = role === "guest" && /[:：]$/.test(line);
        const conversationHost = line.match(conversation);
        if (conversationHost) add(conversationHost[1], "host");
        if (role) continue;
        const hosts = line.match(pair);
        if (hosts) {
            add(hosts[1], "host");
            add(hosts[2], "host");
        }
        const host = line.match(hosted);
        if (host) add(host[1], "host");
        const discussion = line.match(interview);
        if (discussion) {
            add(discussion[1], "host");
            add(discussion[2], "guest");
        }
        const speaker = line.match(interviewer);
        if (speaker) add(speaker[1], "host");
        // "Name - Editor, Publication" credits the person, not the outlet.
        for (const [, name] of line.matchAll(/\b([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)\s+[-–—]\s+(?:[Ss]enior |[Mm]anaging |[Ee]xecutive )?(?:[Ee]ditor|[Cc]orrespondent|[Rr]eporter|[Hh]ost)\s*,/gu)) {
            add(name, "host");
        }
        const credit = line.match(/^\s*(hosts?|hosted by|guests?)\s*:?\s+(.+)/i);
        if (credit) {
            const [names, guests] = credit[2].split(/\s+with\s+/i);
            addAuthors(names, /^guest/i.test(credit[1]) ? "guest" : "host");
            if (guests) addAuthors(guests, "guest");
        }
        const guest = line.match(/\b(?:chats with|is joined by|interviews)\s+(?:\S+['’]s |[a-z]+ )?([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)\b/u);
        if (guest) add(guest[1], "guest");
    }
    const titleGuest = episode.title?.match(new RegExp(`, with ${fullName}$`, "u"));
    if (titleGuest) add(titleGuest[1], "guest");
    addAuthors(episode.author);
    for (const line of (show.description || "").split(/\r?\n/)) creditLine(line.trim(), add);
    // A French roster can follow an introductory phrase such as "Chaque matin,".
    const presenters = show.description?.match(/((?:\p{Lu}[\p{L}’'-]+ \p{Lu}[\p{L}’'-]+(?:, | et ))+\p{Lu}[\p{L}’'-]+ \p{Lu}[\p{L}’'-]+) reçoivent\b/u);
    if (presenters) for (const name of presenters[1].split(/, | et /)) add(name, "host");
    const hosts = show.description?.match(/\bhosted by\s+([^.!?\n]{2,200})/i);
    if (hosts) addAuthors(hosts[1]);
    const cohosts = show.description?.match(new RegExp("\\bco-hosts " + fullName + " and " + fullName + "\\b", "u"));
    if (cohosts) {
        add(cohosts[1], "host");
        add(cohosts[2], "host");
        const lead = show.description.match(new RegExp("\\bfrom the mind of " + fullName + "\\b", "u"));
        if (lead) add(lead[1], "host");
    }
    const roster = show.description?.match(/\bJoin ([A-Z][\p{L}’-]+(?:, [A-Z][\p{L}’-]+)+,? and [A-Z][\p{L}’-]+)\b/u);
    if (roster) {
        for (const first of roster[1].split(/,? and |, /)) {
            if (new RegExp("\\b" + first + "\\b").test(notes)) add(first, "host", true);
        }
    }
    addAuthors(show.author);
    return [...people.values()].slice(0, 20);
}

function similarGiven(a, b) {
    return a === b || (a.length >= 4 && b.length >= 4 &&
        (closeWord(a, b) || a.replace("ph", "v") === b.replace("ph", "v")));
}

function closeWord(x, y) {
    if (x.length > y.length) [x, y] = [y, x];
    if (x.length < 3 || y.length - x.length > 1) return false;
    let i = 0;
    while (i < x.length && x[i] === y[i]) i++;
    return x.slice(i + (x.length === y.length ? 1 : 0)) === y.slice(i + 1);
}

function sound(s) {
    return s.replace(/ph/g, "f").replace(/ck/g, "k").replace(/y/g, "i").replace(/(.)\1+/g, "$1");
}

// Compare full names within this feed only. Ignore middle initials and
// word breaks in surnames. A sound-alike alone cannot identify a speaker.
function similarName(first, last, given, surname) {
    const compact = s => s.replace(/(?:^| )\p{L} (?=\p{L})/gu, "").replace(/[ -]/g, "");
    const a = compact(last), b = compact(surname);
    if (!a || !b) return false;
    if (first === given && (a === b || closeWord(a, b))) return true;
    const stem = first.replace(/[aeiou]/g, "");
    if (a === b && (similarGiven(first, given) ||
            (first.length >= 5 && stem.length >= 3 && stem === given.replace(/[aeiou]/g, "")))) return true;
    if (first === given && a.length >= 5 && sound(a) === sound(b)) return true;
    // Longer surnames may have multiple vowel changes and variant spellings
    // of the same consonant. A shared ending alone is too weak.
    const consonants = s => sound(s).replace(/cz|sz|sh/g, "s").replace(/[aeiou]/g, "");
    if (first === given && Math.min(a.length, b.length) >= 7 && a.slice(-3) === b.slice(-3) &&
            consonants(a).length >= 5 && consonants(a) === consonants(b)) return true;
    return Math.min(first.length, given.length) >= 5 && Math.min(a.length, b.length) >= 6 &&
        first[0] === given[0] && a[0] === b[0] && closeWord(first, given) && closeWord(sound(a), sound(b));
}

export function resolveSpeakerName(entry, id, candidates, matchRole = true) {
    const fallback = `Speaker ${id}`;
    const raw = String(entry.name || "").trim();
    if (entry.role === "unknown") return fallback;
    if (!["host", "guest"].includes(entry.role)) return raw || fallback;
    const pool = matchRole ? candidates.filter(p => p.role === entry.role) : candidates;
    const selected = pool.find(p => p.name === entry.rssName);
    if (selected) return selected.name;
    const typed = key(raw);
    const exact = pool.find(p => key(p.name) === typed);
    if (exact) return exact.name;
    const [given, ...rest] = typed.split(" ");
    const matches = pool.filter(p => {
        const [first, ...surname] = key(p.name).split(" ");
        return (first === given && !rest.length) || similarName(given, rest.join(" "), first, surname.join(" "));
    });
    return matches.length === 1 ? matches[0].name : raw || fallback;
}

function directNames(turns, people, metadata, title, labels, roles, record) {
    const intros = new RegExp(fullIntro.source, "gu");
    const signOffs = new RegExp(signOff.source, "gu");
    const matches = turns.map(t => [...t.text.matchAll(intros), ...t.text.matchAll(signOffs)]);
    // Anchor a short roll call to the show's name or a credited host.
    const hosts = new Set();
    matches.forEach((list, i) => {
        if (list.length !== 1 || turns[i].speaker < 0) return;
        const before = key(turns[i].text.slice(0, list[0].index)).replaceAll(" ", "");
        if (!(title && before.endsWith("thisis" + title.replaceAll(" ", ""))) &&
                !people.some(p => p.role === "host" && key(p.name) === key(list[0][1]))) return;
        for (const step of [-1, 1]) {
            for (const j of [i + step, i + step * 2]) {
                if (matches[j]?.length !== 1 || turns[j].speaker < 0 || turns[j].speaker === turns[j-step].speaker ||
                        matches[j][0].index > 45 || turns[Math.min(j, j-step)].text.length > 120) break;
                hosts.add(i);
                hosts.add(j);
            }
        }
    });
    const escapeName = name => name.replace(/[.*+?^$()|[\]{}\\]/g, "\\$&");
    const contains = (text, name) => new RegExp("(?<![\\p{L}\\p{N}_])" +
        escapeName(name) + "(?![\\p{L}\\p{N}_])", "u").test(text);
    turns.forEach(({ speaker, text }, i) => {
        const id = Number(speaker);
        if (id < 0) return;
        const prev = Number(turns[i-1]?.speaker);
        const previous = prev >= 0 && prev !== id ? key(turns[i-1].text.slice(-200)) : "";
        for (const p of people) {
            if (introducesCreditedName(text, p.name)) record(id, p.name, 5, i);
        }
        for (const match of matches[i]) {
            const spoken = match[1];
            const name = resolveSpeakerName({ name: spoken, role: "guest" }, id, people, false);
            if (publisherLabel(name, labels)) continue;
            const full = key(name), given = full.split(" ")[0];
            // An explicit host introduction needs a second voice addressing
            // them by name, or supporting feed evidence. Avoid promo monologues.
            const addressedHost = /your host[, ]/i.test(match[0]) && turns.some(t =>
                t.speaker >= 0 && Number(t.speaker) !== id &&
                new RegExp(", " + escapeName(given) + "(?:[,!?]|$)", "u").test(key(t.text)));
            const host = addressedHost || hosts.has(i) || title.startsWith(full + " ") ||
                /\bwelcome (?:back )?to\b/.test(key(text.slice(0, match.index).slice(-120)));
            if (!(addressedHost || people.some(p => p.name === name) || contains(metadata, full) || contains(previous, full) || hosts.has(i) ||
                    title.startsWith(full + " ") || (host && contains(metadata, given)))) continue;
            if (!roles.has(name)) roles.set(name, host ? "host" : "guest");
            record(id, name, 5, i);
        }
        const reply = text.match(/^(?:[Hh]ello[,! .]+)*[Yy]es, ([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)[,.!]/u);
        if (reply && contains(previous, "introduce " + key(reply[1]))) {
            const name = resolveSpeakerName({ name: reply[1], role: "guest" }, id, people, false);
            if (!publisherLabel(name, labels)) {
                if (!roles.has(name)) roles.set(name, "guest");
                record(id, name, 5, i);
            }
        }
        // A panel introduction must address the person again by first name or initials.
        const handoff = text.match(/\b(?:[Ll]ast but not least,? |[Jj]oining us [^.!?]{0,85}?\bis |introduce |[Tt]hat is ([A-Z]{2,3}), )(?:Mr\. |Ms\. |Dr\. )?([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+)[.!] (?:Hello|Hi|Hey|What's up),? ([\p{L}’'-]+)[.!?]$/u);
        const next = Number(turns[i + 1]?.speaker);
        if (!(next >= 0) || next === id) return;
        // A named welcome followed by the respondent, e.g. a Dutch interview.
        const welcomeGuest = text.match(/(\p{Lu}[\p{L}’-]+ (?:de |van )?\p{Lu}[\p{L}’-]+), (?:(?:jij|je) [^!?]{1,150}[.] )?[Ww]elkom[.!]$/u);
        if (welcomeGuest) {
            const name = resolveSpeakerName({ name: welcomeGuest[1], role: "guest" }, next, people);
            if (people.some(p => p.role === "guest" && p.name === name)) record(next, name, 3, i);
        }
        if (handoff) {
            const [, alias, spoken, address] = handoff;
            if (address === (alias || spoken.split(" ")[0]) && (!alias || alias === spoken.split(" ").map(w => w[0]).join(""))) {
                const name = resolveSpeakerName({ name: spoken, role: "guest" }, id, people, false);
                if (!publisherLabel(name, labels)) {
                    if (!roles.has(name)) roles.set(name, "guest");
                    record(next, name, 3, i);
                }
            }
        }
        // A sign-off requires a confirming reply. A reporter introduction
        // requires the full name in the feed and a question or direct address.
        const address = text.match(/(?:^|[Cc]orrespondent |[Rr]eporter |[Uu]m, )([A-Z][\p{L}’'-]+ [A-Z][\p{L}’'-]+), (thank you\b|[^.!?]{0,55}\byou\b)/u);
        if (address) {
            const spoken = address[1];
            const goodbye = address[2] === "thank you" &&
                /\bthanks? (?:you )?for having me\b/.test(key(turns[i+1].text.slice(0, 100)));
            const supported = /^(correspondent|reporter) /i.test(address[0]) && contains(metadata, key(spoken));
            if ((goodbye || supported) && !publisherLabel(spoken, labels)) {
                const name = resolveSpeakerName({ name: spoken, role: "guest" }, id, people, false);
                if (!roles.has(name)) roles.set(name, "guest");
                record(next, name, 3, i);
            }
        }
        const welcome = text.match(/\bwelcome, ([A-Z][\p{L}’'-]+) [A-Z][\p{L}’'-]+[.!]$/u);
        if (welcome && /^(?:Hello|Hi|Hey)\b/.test(turns[i+1].text)) {
            const given = key(welcome[1]);
            if (![...roles.keys()].some(n => key(n).split(" ")[0] === given) && contains(metadata, given)) {
                roles.set(welcome[1], "guest");
                record(next, welcome[1], 3, i);
            }
        }
    });
}

// Rank the evidence across all voices before accepting any name. Keep in sync
// with pipeline/speakers.py. The model's cited turn is always checked locally.
export function resolveSpeakers(rows, people, turns, context = {}) {
    rows = rows.filter(row => row.id >= 0);
    const show = { ...context?.show, title: publicTitle(context?.show?.title) };
    const labels = titleLabels(show);
    const roles = new Map(people.map(p => [p.name, p.role]));
    const proposed = new Map();
    for (const row of rows) {
        if (!["host", "guest"].includes(row.role)) continue;
        // A mistaken role must not hide a uniquely credited spelling.
        const name = resolveSpeakerName(row, row.id, people, false);
        if (!roles.has(name) && (name.length > 80 || /^(unknown$|speaker )/i.test(name) ||
                publisherLabel(name, labels) ||
                !/^\p{L}[\p{L}\p{M}.'’\-]*(?: \p{L}[\p{L}\p{M}.'’\-]*){0,4}$/u.test(name))) continue;
        proposed.set(row.id, name);
        if (!roles.has(name)) roles.set(name, row.role);
    }
    const intros = new RegExp(fullIntro.source, "gu");
    const metadata = key([show, context?.episode].flatMap(src =>
        [src?.title, src?.description, src?.show_notes]).join(" ").replace(/https?:\/\/\S+/gi, ""));
    const options = new Map();
    const counts = new Map();
    const clues = new Map();
    directNames(turns, people, metadata, key(show.title), labels, roles, record);
    for (const name of roles.keys()) {
        const first = key(name).split(" ")[0];
        if (!options.has(first)) options.set(first, []);
        options.get(first).push(name);
    }
    for (const t of turns.slice(0, 40)) {
        const direct = new Set([...t.text.matchAll(intros)].map(m => m[1]));
        for (const [, given, last] of t.text.matchAll(/\b([A-Z][a-z]{3,}) ([A-Z][a-z]{2,})\b/g)) {
            if (options.has(key(given))) continue;
            const stem = key(given).replace(/[aeiou]/g, "");
            const allowVowels = direct.has(given + " " + last) && given.length >= 5 && stem.length >= 3;
            const matches = people.map(p => p.name).filter(n => {
                const parts = key(n).split(" ");
                return (closeWord(parts.at(-1), key(last)) && similarGiven(parts[0], key(given))) ||
                    (allowVowels && parts.at(-1) === key(last) && parts[0].replace(/[aeiou]/g, "") === stem);
            });
            if (matches.length === 1) options.set(key(given), matches);
        }
    }
    for (const [given, names] of options) {
        const base = given.slice(0, -1);
        if (given.length >= 4 && base.endsWith(given.at(-1)) && !options.has(base)) options.set(base, names);
    }
    const notes = (context?.episode?.show_notes || "").replace(/https?:\/\/\S+/gi, "");
    const addresses = new Map();
    for (const turn of turns) {
        for (const [, alias] of turn.text.matchAll(/(?:, |^)([A-Z][a-z]{2,}y)[?.,!]/g)) {
            addresses.set(alias, (addresses.get(alias) || 0) + 1);
        }
    }
    for (const alias of new Set(notes.match(/\b[A-Z][a-z]{2,}y\b/g))) {
        if ((addresses.get(alias) || 0) < 2) continue;
        const stem = key(alias).slice(0, -1);
        const choices = people.filter(p => key(p.name).split(" ")[0].startsWith(stem));
        if (choices.length === 1 && !options.has(key(alias)) && key(choices[0].name).split(" ")[0].length > alias.length) {
            options.set(key(alias), [choices[0].name]);
        }
    }
    function record(id, name, score, index) {
        if (id < 0) return;
        if (!clues.has(id)) clues.set(id, new Map());
        const table = clues.get(id);
        if ((table.get(name)?.score || 0) < score) table.set(name, { id, name, score, index });
    }
    turns.forEach((t, i) => {
        const id = Number(t.speaker);
        if (id < 0) return;
        counts.set(id, (counts.get(id) || 0) + 1);
        const text = key(t.text);
        const fullNames = [...t.text.matchAll(intros)].map(m => key(m[1]));
        // Only repair distinctive variants in direct opening introductions.
        if (i < 40) {
            if (text.includes("your hosts") || text.split("im ").length > 2) {
                for (const [, given] of text.matchAll(/\bim ([a-z]{6,})(?= im |$)/g)) {
                    const matches = people.filter(p => closeWord(key(p.name).split(" ")[0], given));
                    if (matches.length === 1) record(id, matches[0].name, 4, i);
                }
            }
            for (const [, given, last] of text.matchAll(/\b(?:im|i am|my name is) (?:your host[, ]+)?([a-z]{5,}) ([a-z]+)\b/g)) {
                const consonants = last.replace(/[aeiouwy]/g, "");
                if (consonants.length < 4) continue;
                const matches = people.filter(p => {
                    const [first, ...rest] = key(p.name).split(" ");
                    return first.startsWith(given) && rest.join(" ").replace(/[aeiouwy]/g, "") === consonants;
                });
                if (matches.length === 1 && key(matches[0].name).split(" ")[0] !== given) {
                    record(id, matches[0].name, 4, i);
                }
            }
        }
        for (const hit of text.matchAll(/[\p{L}\p{N}-]+/gu)) {
            const first = hit[0], choices = options.get(first);
            if (!choices) continue;
            const before = text.slice(0, hit.index), after = text.slice(hit.index);
            const exact = choices.filter(n => after.startsWith(key(n)) && !/[\p{L}\p{N}]/u.test(after[key(n).length] || ""));
            if ((exact.length || choices.length) !== 1) continue;
            const credited = choices.filter(n => people.some(p => p.name === n));
            const useCredit = credited.length === 1 && exact.length === 1 && exact[0] !== credited[0] &&
                key(exact[0]).slice(0, first.length + 3) === key(credited[0]).slice(0, first.length + 3);
            const name = useCredit ? credited[0] : exact[0] || choices[0];
            if (!credited.includes(name) && (!name.includes(" ") ||
                    (before.endsWith("this is ") && after.includes(", host of ")))) continue;
            // A different full surname must not be treated as a first-name-only introduction.
            if (!exact.length && fullNames.some(n => n.startsWith(first + " ") && after.startsWith(n))) continue;
            if (/\b(?:im|i am|my name is|this is|soy|me llamo|je suis|je mappelle|ich bin|mein name ist|sono|eu sou|ik ben|nazywam sie)\s+(?:(?:your |the )?(?:co-?)?(?:host|friend)[, ]+)?(?:(?:dr|prof|brigadier) )?$/.test(before)
                    && (exact.length || (i < 40 && !before.endsWith("this is ") && (people.some(p => p.name === name) || proposed.get(id) === name)))) {
                record(id, name, exact.length && !useCredit && name.includes(" ") ? 5 : 4, i);
                continue;
            }
            // A voice cannot hand off to its own established name.
            if (clues.get(id)?.get(name)?.score === 5) continue;
            const prev = Number(turns[i-1]?.speaker);
            if (/^(?:hello|hey|hi)[, ]+$/.test(before) && prev !== id && proposed.get(prev) === name) {
                record(prev, name, 3, i);
                continue;
            }
            const other = Number(turns[i+1]?.speaker);
            if (!Number.isFinite(other) || other === id) continue;
            // Direct questions can identify the next voice even late in the show.
            if (credited.includes(name) &&
                    /^, (?:youre |you have |can you |how do you |what do you )/.test(after.slice(first.length)) &&
                    (!before || t.text.includes(". " + name.split(" ")[0] + ","))) {
                record(other, name, 3, i);
                continue;
            }
            if (credited.includes(name) && before.endsWith(", ") &&
                    (after === first + "?" || (after.length <= 140 && after.startsWith(first + " you ") && /\byou\b/.test(before.slice(-70))))) {
                record(other, name, 3, i);
                continue;
            }
            if (credited.includes(name) && (/^, (?:explain$|where do you stand\b)/.test(after.slice(first.length)) ||
                    (!before && /^,? (?:why |you were |what do you )/.test(after.slice(first.length))) ||
                    (before.endsWith(", and that is ") && after === first) ||
                    (after === first + "?" && t.text.endsWith(". " + name.split(" ")[0] + "?")) ||
                    ((before.endsWith("love you, ") || before.endsWith("take it away, ")) && after === first))) {
                record(other, name, 3, i);
                continue;
            }
            if (i >= 40 && (!exact.length || !name.includes(" "))) continue;
            if (/\b(?:joined by|joining us is|begin with|welcome|my (?:co-?)?host|my guest(?: for that| today)? is|our old pal|its|hello|hey|hi)[, ]+(?:(?:dr|prof) )?$/.test(before)
                    || /^[^,!?]{1,45} (?:is here|joins us)\b/.test(after) || (!before && after.startsWith(first + ","))
                    || (exact.length && !before && after.startsWith(key(name) + ",") && /\b(?:you|youre|youve|thanks for|welcome)\b/.test(after))
                    || (credited.includes(name) && after === first + " " + key(name).split(" ").slice(1).join(" ") &&
                        (/\bjoined by\b.{0,120}$/.test(before) || (before.endsWith(", ") &&
                            Number(turns[i-2]?.speaker) === id && key(turns[i-2].text).includes("introductions"))))) {
                record(other, name, 3, i);
            }
        }
    });
    // Aggregate direct vocative addresses to uniquely credited first names across the episode.
    const { votes: vocVotes, addressedBy: vocBy } = vocativeVotes(turns, people);
    for (const [name, table] of vocVotes) {
        const selfAddr = vocBy.get(name) || new Map();
        const ranked = [...table.entries()]
            .filter(([id, info]) => {
                const outgoing = selfAddr.get(id) || 0;
                return outgoing === 0 || info.weight >= outgoing * 3;
            })
            .sort((a, b) => b[1].weight - a[1].weight);
        if (!ranked.length) continue;
        const [topId, topInfo] = ranked[0];
        const runnerWeight = ranked[1]?.[1].weight || 0;
        if (ranked.length === 1 || (topInfo.weight >= 2 && topInfo.weight >= runnerWeight * 2)) {
            record(topId, name, 3, topInfo.index);
        }
    }
    const episodeCredits = key([show.author, context?.episode?.author, context?.episode?.title,
        context?.episode?.show_notes, ...(show.people || []).map(p => p.name),
        ...(context?.episode?.people || []).map(p => p.name)].join(" "));
    const description = key(show.description || "");
    let spoken;
    const rssOnly = [];
    for (const { id, evidence: i } of rows) {
        const name = proposed.get(id);
        if (!name || (!name.includes(" ") && !people.some(p => p.name === name))) continue;
        if (Number.isInteger(i) && turns[i] && Number(turns[i].speaker) !== id &&
                Number(turns[i+1]?.speaker) === id && key(turns[i].text).includes(key(name))) record(id, name, 2, i);
        // A show description may list rotating presenters who are absent
        // from this episode. A model guess alone cannot place them on a voice.
        if (description.includes(key(name)) && !episodeCredits.includes(key(name))) {
            spoken ??= new Set(turns.flatMap(t => (key(t.text).match(/[\p{L}-]+/gu) || []).map(sound)));
            if (!spoken.has(sound(key(name).split(" ")[0]))) continue;
        }
        if (name.includes(" ") && (people.some(p => p.name === name) ||
                (metadata.includes(key(name).replace(/ jr$/, "")) && counts.get(id) > 1))) {
            if (!clues.get(id)?.size) rssOnly.push([id, name]);
        }
    }
    // Reject RSS-only fallback whenever two or more voices lack transcript evidence:
    // without an anchor in the audio, models guess feed order and swap speakers.
    if (rssOnly.length === 1) {
        record(rssOnly[0][0], rssOnly[0][1], 1, null);
    }
    const strongest = list => {
        const high = Math.max(...list.map(c => c.score));
        return list.filter(c => c.score === high);
    };
    const claims = new Map(), winners = new Map();
    for (const table of clues.values()) {
        const top = strongest([...table.values()]);
        // Several first names introduced in one turn tell us who is present,
        // not which voice spoke. Block model-only guesses (scores 1 and 2),
        // but let an independent direct handoff (3) identify another voice.
        const rollCall = top.length > 1 && top[0].score === 4 && top.every(c => c.index === top[0].index);
        for (const claim of top) {
            const k = key(claim.name);
            if (!claims.has(k)) claims.set(k, []);
            claims.get(k).push({ ...claim, score: rollCall ? 2 : claim.score, mixed: top.length > 1 });
        }
    }
    for (const list of claims.values()) {
        const top = strongest(list);
        if (top.length === 1 && !top[0].mixed) winners.set(top[0].id, top[0]);
    }
    const result = rows.map(({ id, name: label, role }) => {
        const win = winners.get(id);
        if (!win) {
            const credit = resolveSpeakerName({ name: label, role: "host" }, id, people, false);
            if (["music", "clip"].includes(role) && !clues.has(id) && (!people.some(p => p.name === credit) ||
                    [...winners.values()].some(w => w.name === credit))) {
                return { id, name: label, role, evidence: "" };
            }
            return { id, name: "Speaker " + id, role: "unknown", evidence: "" };
        }
        const { name, index } = win;
        const text = turns[index]?.text || "";
        const given = name.split(" ")[0].toLowerCase();
        const hit = text.toLowerCase().indexOf(given);
        const pos = Math.max(0, (hit < 0 ? text.toLowerCase().indexOf(given.slice(0, 5)) : hit) - 65);
        const evidence = index == null ? "RSS only: " + name : "Turn " + index + ": " + text.slice(pos, pos + 170);
        return { id, name, role: roles.get(name), evidence };
    });
    // Clip and music labels bypass the person ranking.
    const uses = new Map();
    for (const { name } of result) uses.set(key(name), (uses.get(key(name)) || 0) + 1);
    for (const row of result) {
        if (["clip", "music"].includes(row.role) && uses.get(key(row.name)) > 1) {
            row.name = (row.role === "clip" ? "Clip " : "Music ") + row.id;
        }
    }
    return result;
}
