# Recently transcribed performance

The first five cards used to load every saved episode's metadata, artwork and playback position. A version 3 prototype used a secondary index on `processedAt`. Firefox spent most of the first open populating that index.

## Compatible storage and rollback

Production databases stay at version 2. New installs use the same schema. The ordering cache lives under the array key `["recent-order"]` in `results`. Episode IDs are strings, so an episode cannot collide with this entry. The previous app reads only the result for a requested episode ID. It can continue reading and writing while the new code runs and after a full rollback.

The first cache fill reads metadata in batches of at most 1,024 rows under a write lock. Only IDs and timestamps remain between batches. A stable sort by descending timestamp preserves ascending ID order for ties. Each healthy refresh compares the complete set of episode keys against the cache and reads only visible metadata and positions. Checking all keys detects paired additions and removals by a legacy tab even when the count stays the same. The full-library API is unchanged.

Current saves and deletions update this record atomically with the episode. A change to membership or timestamp rewrites the record in proportion to library size. Replacing at the same timestamp and deleting an absent episode skip that write. Position and edit writes leave the cache alone. Open tabs see changes on refresh.

The reader checks array shape, sort order, duplicate IDs, membership and visible timestamps. It rebuilds a missing or inconsistent cache in a fresh transaction, then retries once. A failed repair or a second inconsistent snapshot falls back to the full reader. If an old client replaces a hidden episode at exactly the same ID without any membership change, its new date may go unnoticed until the row is requested or another change triggers a rebuild. Its recording, edits and playback data remain accessible by ID.

For a normal rollback, redeploy the previous version. No data conversion is necessary. A period on the old client can leave the unused cache behind. The next new client validates it on read. Version 1 still needs the existing upgrade to version 2. A blocked upgrade asks the user to close other app tabs and reload. If an earlier PR preview already upgraded a profile to version 3 or 4, the new code reopens that version in place. The old v2 opener still cannot downgrade those preview profiles. For those profiles roll back only `web/recent.js` and retain the compatible `web/library.js`. Never delete the database to downgrade it.

## Reproduce

Install Playwright following [Development](development.md#browser-smoke-test) and run `npx playwright install firefox webkit`. Set `PW_CHANNEL=chrome` to use an installed Chrome. The script routes local files from the working directory, seeds a synthetic library and goes offline. It needs no server, user library or model files.

```sh
node tests/recent-playwright.cjs
node tests/recent-playwright.cjs --firefox
node tests/recent-playwright.cjs --webkit
legacy=$(mktemp -d)
git show 9a9a071:web/library.js > "$legacy/library.js"
for engine in chrome firefox webkit; do
    node tests/recent-playwright.cjs --"$engine" --legacy "$legacy/library.js"
done
old_ui="$legacy/recent.js"
git show 9a9a071:web/recent.js > "$old_ui"
node tests/recent-playwright.cjs --rollback "$old_ui"
node tests/recent-playwright.cjs --firefox --rollback "$old_ui"
script="$PWD/tests/recent-playwright.cjs"
for rev in 9a9a071 87b2ef5 34c54c0 685b30b; do
    dir=$(mktemp -d)
    git archive "$rev" web/{library,recent,rss,feed,language}.js web/asr/modelstore.js web/assets/icon.svg | tar -x -C "$dir"
    (cd "$dir" && node "$script" --firefox --bench --large && node "$script" --bench --large)
done
node "$script" --firefox --bench --large
node "$script" --bench --large
```

The regression suite checks existing versions 1 to 4, abort and retry, page boundaries, tied dates, playback positions, off-screen membership, replacement, deletion, simultaneous saves in two tabs and rollback of an interrupted order update. It also checks a blocked v1 upgrade, multi-batch cache creation, missing or stale order data, interrupted repair, a concurrent save and skipped writes. The UI rollback test loads the old UI, saves and deletes episodes, then checks both changes in the new UI.

The separate `--legacy` check loads the original storage module from the base commit and the current one in different tabs on the same origin. It runs in a fresh temporary profile, stores synthetic Blobs, checks concurrent writes and offline playback data, injects an IndexedDB transaction abort during replacement, verifies recovery, closes the browser and reopens the profile using the old module. The test cleans up its own profile. WebKit uses disk-backed profiles for Blob support. These checks cover browser engines through Playwright, not a native Safari installation.

## Compatible version 2 measurements

Before this change, an actual v2 module in another tab received `VersionError` on reads and writes once the v4 preview opened. A new v2 connection after closing the v4 tab failed as well. This reproduced in Chrome 159, Firefox 159 and WebKit 27.2. The compatible build passed live reads, writes and an old-client restart in each engine.

For the refresh comparison, both UI modules used the same v2 database of 10,000 synthetic episodes without artwork. After initial load, seven offline pairs alternated which UI ran first. Each refresh included a forced layout and checked the last ID and five displayed rows. Medians in milliseconds on a heavily loaded Mac follow.

| Engine | Original full scan | Compatible cache |
|---|---:|---:|
| Chrome 159, 4× renderer CPU slowdown | 2,665.3 | 83.2 |
| Firefox 159 | 129 | 66 |
| WebKit 27.2 | 125 | 34 |

The separate `--bench --large` comparison used three fresh v2 databases per build, each with seven refreshes and seven save/delete pairs. The first open now includes cache creation with zero schema upgrade time. The pairs below show `685b30b` → compatible cache in milliseconds.

| Engine | First open | Reload | Refresh | Save | Delete |
|---|---:|---:|---:|---:|---:|
| Chrome 159, 4× | 2,917.2 → 2,358 | 34.6 → 82.6 | 35.7 → 50.5 | 25.1 → 15.9 | 26.7 → 22.6 |
| Firefox 159 | 214 → 161 | 33 → 44 | 28 → 35 | 28 → 16 | 28 → 17 |

Compatibility adds a key-only read and membership comparison over the entire library. Each healthy refresh still reads only five metadata rows and five positions for the initial view. The host was busy throughout, with one-minute load averages exceeding 300 during part of the test. Individual compatible Chrome first opens ranged from 1.75 to 12.90 seconds. Compare within each run and treat absolute numbers cautiously.

## Original offline measurements through v4 (`34c54c0`)

Headless Firefox 159 at normal speed and Chrome 159 with 4× renderer CPU slowdown on macOS. The fixture starts at version 2 with 10,000 episodes, each with a playback position and no artwork. The table gives medians in milliseconds across three fresh browser contexts. Within each context, refresh, save and delete are medians of seven operations. First open includes the upgrade and DOM update. Reload uses a new page and connection. The write test inserts and deletes a one-byte synthetic episode without refreshing the UI.

| Browser | Version | First open | Upgrade | Reload | Refresh | Save | Delete |
|---|---|---:|---:|---:|---:|---:|---:|
| Firefox | main | 49 | 0 | 39 | 36 | 1 | <1 |
| Firefox | v3 | 231 | 215 | 11 | 11 | 1 | <1 |
| Firefox | v4 | 44 | 34 | 9 | 5 | 8 | 8 |
| Chrome | main | 446.8 | 0 | 416.2 | 413.2 | 0.8 | 0.6 |
| Chrome | v3 | 438.9 | 377.8 | 22.1 | 18.3 | 0.5 | 0.8 |
| Chrome | v4 | 262.3 | 218.4 | 10.4 | 8.1 | 7.9 | 8.1 |

Firefox rounded to whole milliseconds. Refresh improved 7.2× in Firefox and 51.0× in Chrome relative to main in this run. Machine load varied between runs. The original Chrome result of 73.4× compared 1,423.1 to 19.4 ms on a different run. Compare the three versions within each browser above.

## Artwork stress case

Replace `--large` with `--art` to repeat the 2,000-entry test three times per browser. Each episode has a reference to a synthetic JPEG (33,671 bytes in Firefox and 32,541 in Chrome). The one-time metadata scan reads those references. Subsequent five-card renders only fetch five episode rows and five positions.

| Browser | Metric (ms) | main | v3 | v4 |
|---|---|---:|---:|---:|
| Firefox | First open | 74 | 54 | 71 |
| Firefox | Refresh | 67 | 4 | 2 |
| Chrome | First open | 137.2 | 147.5 | 107 |
| Chrome | Refresh | 102.9 | 12.4 | 6.6 |

Firefox first open with artwork was 17 ms slower than v3 while staying close to main. The 10,000-row measurements exclude artwork. Very large libraries still require memory for the metadata scan on upgrade, and the ordering record grows with the library. CPU throttling does not simulate storage speed or a physical older device.

## Historical hardening repeat at `685b30b`

Using the same three-context protocol, the shared machine reported one-minute load averages above 300. Chrome upgrade times for unchanged code ranged from 9.4 to 31.7 seconds. These timings in milliseconds document the variability and cannot establish a speedup or a regression. Each cell shows `34c54c0` → hardened v4.

| Browser | Episodes | First open | Upgrade | Reload | Refresh | Save | Delete |
|---|---:|---:|---:|---:|---:|---:|---:|
| Firefox | 10,000 | 790 → 493 | 611 → 286 | 43 → 53 | 41 → 98 | 170 → 107 | 73 → 122 |
| Chrome | 10,000 | 11,426.7 → 5,028.1 | 11,160 → 4,853.4 | 86.3 → 28.4 | 20.2 → 24.2 | 63.9 → 16.1 | 38.5 → 17 |
| Firefox | 2,000 with artwork | 909 → 798 | 809 → 774 | 8 → 12 | 7 → 7 | 14 → 5 | 9 → 4 |
| Chrome | 2,000 with artwork | 2,417.4 → 2,392 | 2,240.4 → 2,310.1 | 62.1 → 52.9 | 54.8 → 41.5 | 12.4 → 11.6 | 15.1 → 9.1 |

For another check on one 10,000-episode database per browser, I alternated the prior and current refresh implementations for 15 pairs, reversing order each time. Median refresh was 17 → 37 ms in Firefox and 26.5 → 23 ms in Chrome. Five interspersed full-library API reads had medians of 432 ms and 13,031.6 ms respectively, before rendering. Firefox validation overhead remains a concern. These noisy results are not a forecast for an idle device.

In all runs a healthy refresh read one order record, five metadata rows and five positions. Hardened v4 also checks the count. The batch limit bounds each metadata request. IDs, timestamps and sorting still use space proportional to library size, and the upgrade holds the database lock throughout the scan.
