# Recently transcribed performance

The first five cards used to load every saved episode's metadata, artwork and playback position. A version 3 prototype used a secondary index on `processedAt`. Firefox spent most of the first open populating that index.

Version 4 reads the metadata once during upgrade, sorts it by descending timestamp and stores parallel arrays of IDs and timestamps in one record. Stable sorting preserves ascending ID order for ties. Each subsequent refresh reads that record for feed membership, then only the visible metadata and positions. The full-library API is unchanged.

Saves and deletions update the order in the same transaction as the episode, including changes from other tabs. This rewrites the compact record in proportion to library size. Playback position and edit writes never touch it. A failed upgrade rolls back. After a successful upgrade, older clients that request a lower version cannot open the database. A rollback must keep the version 4 opener and maintain the order record.

## Reproduce

Install Playwright following [Development](development.md#browser-smoke-test) and run `npx playwright install firefox`. Set `PW_CHANNEL=chrome` to use an installed Chrome. The script routes local files from the working directory, seeds a synthetic library and goes offline. It needs no server, user library or model files.

```sh
node tests/recent-playwright.cjs
node tests/recent-playwright.cjs --firefox
script="$PWD/tests/recent-playwright.cjs"
for rev in 9a9a071 87b2ef5; do
    dir=$(mktemp -d)
    git archive "$rev" web/{library,recent,rss,feed,language}.js web/asr/modelstore.js web/assets/icon.svg | tar -x -C "$dir"
    (cd "$dir" && node "$script" --firefox --bench --large && node "$script" --bench --large)
done
node "$script" --firefox --bench --large
node "$script" --bench --large
```

The regression suite checks upgrades from versions 1, 2 and 3, abort and retry, page boundaries, tied dates, playback positions, off-screen membership, replacement, deletion, simultaneous saves in two tabs and rollback of an interrupted order update.

## Offline measurements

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
