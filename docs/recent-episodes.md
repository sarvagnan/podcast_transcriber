# Recently transcribed performance

The first five cards used to load every saved episode's metadata, artwork and playback position. A version 3 prototype used a secondary index on `processedAt`. Firefox spent most of the first open populating that index.

Version 4 reads the metadata in batches of up to 1,024 rows during upgrade. It retains IDs and timestamps between batches, sorts by descending timestamp and stores those parallel arrays in one record. Stable sorting preserves ascending ID order for ties. Each subsequent refresh checks the episode count and reads that record for feed membership, then only the visible metadata and positions. The full-library API is unchanged.

Saves and deletions update the order in the same transaction as the episode, including changes from other tabs. A change to membership or timestamp rewrites the compact record in proportion to library size. Replacing an episode at the same timestamp and deleting an absent episode skip that write. Playback position and edit writes never touch the record.

## Recovery and rollback

An interrupted upgrade rolls back. If an old tab blocks the upgrade, close other tabs running the app and reload. The rejected request aborts if it later gets the upgrade lock. Successful upgrades are one-way. A client requesting version 2 or 3 cannot reopen version 4.

For a UI rollback, restore only `web/recent.js` from `9a9a071` and deploy it with the current `web/library.js`. Keep the v4 opener and atomic save and delete paths. This restores the full scan and its memory cost. If the storage code itself needs a fix, ship a compatible patch that still opens v4. Never delete the database to downgrade it.

The reader checks array shape, timestamps, sorting, duplicate IDs, row count and visible rows. A detected mismatch triggers a fresh scan under a write lock, then one retry. If writing the repair fails, the page uses the full-library reader. An out-of-band change that preserves count and only affects hidden IDs or dates can escape detection until the affected rows are requested. Application writes maintain both stores atomically. Other open tabs see changes on refresh.

## Reproduce

Install Playwright following [Development](development.md#browser-smoke-test) and run `npx playwright install firefox`. Set `PW_CHANNEL=chrome` to use an installed Chrome. The script routes local files from the working directory, seeds a synthetic library and goes offline. It needs no server, user library or model files.

```sh
node tests/recent-playwright.cjs
node tests/recent-playwright.cjs --firefox
old_ui=$(mktemp -d)/recent.js
git show 9a9a071:web/recent.js > "$old_ui"
node tests/recent-playwright.cjs --rollback "$old_ui"
node tests/recent-playwright.cjs --firefox --rollback "$old_ui"
script="$PWD/tests/recent-playwright.cjs"
for rev in 9a9a071 87b2ef5 34c54c0; do
    dir=$(mktemp -d)
    git archive "$rev" web/{library,recent,rss,feed,language}.js web/asr/modelstore.js web/assets/icon.svg | tar -x -C "$dir"
    (cd "$dir" && node "$script" --firefox --bench --large && node "$script" --bench --large)
done
node "$script" --firefox --bench --large
node "$script" --bench --large
```

The regression suite checks upgrades from versions 1, 2 and 3, abort and retry, page boundaries, tied dates, playback positions, off-screen membership, replacement, deletion, simultaneous saves in two tabs and rollback of an interrupted order update. It also checks a blocked upgrade, multi-batch migration, missing or stale order data, interrupted repair, a concurrent save and skipped writes. The rollback test loads the old UI over an upgraded database, saves and deletes episodes, then checks both changes in the new UI.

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

## Hardening repeat

Using the same three-context protocol, the shared machine reported one-minute load averages above 300. Chrome upgrade times for unchanged code ranged from 9.4 to 31.7 seconds. These timings in milliseconds document the variability and cannot establish a speedup or a regression. Each cell shows `34c54c0` → hardened v4.

| Browser | Episodes | First open | Upgrade | Reload | Refresh | Save | Delete |
|---|---:|---:|---:|---:|---:|---:|---:|
| Firefox | 10,000 | 790 → 493 | 611 → 286 | 43 → 53 | 41 → 98 | 170 → 107 | 73 → 122 |
| Chrome | 10,000 | 11,426.7 → 5,028.1 | 11,160 → 4,853.4 | 86.3 → 28.4 | 20.2 → 24.2 | 63.9 → 16.1 | 38.5 → 17 |
| Firefox | 2,000 with artwork | 909 → 798 | 809 → 774 | 8 → 12 | 7 → 7 | 14 → 5 | 9 → 4 |
| Chrome | 2,000 with artwork | 2,417.4 → 2,392 | 2,240.4 → 2,310.1 | 62.1 → 52.9 | 54.8 → 41.5 | 12.4 → 11.6 | 15.1 → 9.1 |

For another check on one 10,000-episode database per browser, I alternated the prior and current refresh implementations for 15 pairs, reversing order each time. Median refresh was 17 → 37 ms in Firefox and 26.5 → 23 ms in Chrome. Five interspersed full-library API reads had medians of 432 ms and 13,031.6 ms respectively, before rendering. Firefox validation overhead remains a concern. These noisy results are not a forecast for an idle device.

In all runs a healthy refresh read one order record, five metadata rows and five positions. Hardened v4 also checks the count. The batch limit bounds each metadata request. IDs, timestamps and sorting still use space proportional to library size, and the upgrade holds the database lock throughout the scan.
