# Recently transcribed performance

The first five cards used to load every saved episode's metadata, artwork and playback position. The player now reads all episode IDs for feed buttons, plus five rows and five position lookups. It uses the same read transaction for both views. A descending cursor visits distinct timestamps and each group reads in ascending ID order, including ties that cross a page boundary.

## Reproduce

Use Node.js and Playwright as described in [Development](development.md#browser-smoke-test). Run from the repository root with Chrome installed. The script serves local modules from the current directory through Playwright. It creates a fresh browser context per case and switches it offline after loading the modules. No server, model or user library is needed.

```sh
export PW_CHANNEL=chrome
node tests/recent-playwright.cjs
mkdir -p runs/recent-base
git archive 9a9a071 web/{library,recent,rss,feed,language}.js web/asr/modelstore.js web/assets/icon.svg | tar -x -C runs/recent-base
(cd runs/recent-base && node ../../tests/recent-playwright.cjs --bench)
node tests/recent-playwright.cjs --bench
```

The regression test checks upgrades from versions 1 and 2, an aborted upgrade and retry, bounded reads, off-screen feed membership, position matching, tied dates, pagination, a failed page read, deletion and replacement. The benchmark seeds version 2 with one position per episode and a shared 32,541-byte synthetic JPEG per row except for the 10,000-row case, which omits artwork.

## Offline timings

Headless Chrome 159.0.8154.113 on macOS, in milliseconds. Each pair shows baseline → indexed. First open and reload measure from calling `setupRecent` until `ready` resolves, including DOM updates. Upgrade measures from `upgradeneeded` through open success and is included in first open. Reload uses a new page load and database connection with the schema already current. Refresh is the median of seven calls on that connection.

| Episodes | CPU slowdown | First open | Upgrade | Reload | Refresh |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1× | 12.1 → 11.8 | 0.9 | 2.6 → 3.8 | 2.4 → 2.8 |
| 50 | 1× | 15.0 → 12.7 | 2.5 | 6.5 → 3.1 | 8.1 → 2.5 |
| 500 | 1× | 45.6 → 29.2 | 18.4 | 32.4 → 3.3 | 29.1 → 2.7 |
| 2,000 | 1× | 123.2 → 82.3 | 69.4 | 123.4 → 5.1 | 164.0 → 4.4 |
| 2,000 | 4× | 250.0 → 157.8 | 107.4 | 252.2 → 14.4 | 136.2 → 13.8 |
| 10,000 | 4× | 1,803.4 → 502.8 | 438.6 | 2,348.3 → 21.7 | 1,423.1 → 19.4 |

These are local observations. Browser load and disk caching affect timings, especially single opens. CPU throttling applies to the renderer and does not simulate a slower disk. For a five-row library the extra cursor requests cost a little time. Larger libraries pay once to build the version 3 index and still read all IDs on each refresh. Show more rereads the expanded visible list in increments of five. The separate `recentEpisodes()` API still returns the full library.
