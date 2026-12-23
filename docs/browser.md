# Browser player

Start the server with `python3 web/serve.py --port 8765` and open [the player](http://127.0.0.1:8765/). The server listens on loopback. Opening the HTML file directly skips the download endpoints and the headers needed for browser workers.

## Choose one episode

Leave **Audio language** on **Detect automatically** for Cohere to identify speech during transcription. This applies to both uploads and RSS episodes, even when the feed declares a language. Choose a language before starting to use it for the whole recording. A manual choice can help when an intro or ad uses a different language from the show.

Browser processing detects the language of each audio chunk and lists the languages in the transcription diagnostics. Native Cohere selects the language internally and saves the requested setting. Neither mode needs a separate detector. Cohere can misidentify speech outside the 14 languages in the menu. Feed language tags such as `fr-CA` appear as a suggestion. Choose **Use French** to lock the language or leave detection on for mixed or mislabeled feeds. Missing or unclear tags leave the current choice alone. When the browser reports a mismatch or uncertain language, listen to a passage before accepting the transcript. For unsupported speech, use a compatible local model such as Whisper in native mode.

The language setting applies to transcription. Generated titles request the language of the excerpt. Published titles are preserved. Speaker naming and ad checks use language-dependent cues, so review their results, especially for mixed-language recordings. See the [language evaluation](development.md#language-detection).

Use **Search** to find a show on Apple Podcasts. Check the two-letter store country and compare the publisher and episode count for similar names. Select a result to see its feed artwork and episodes. Search queries Apple directly from your browser without credentials or referrer details. For private or unlisted podcasts and when search is unavailable, paste the feed URL and press **Load feed**. Search by title or episode number. Selecting **Transcribe** downloads that episode and starts processing. **Play** opens an existing recording and transcript. A feed can list episodes without playable audio.

For a file on disk, expand **Use an audio file**. Optionally add a feed XML file under **Show notes from an RSS file** and enter an episode number or part of the title. Without a selector the first item supplies the notes. Choose **Open player & transcribe**.

## Native processing

On an Apple Silicon Mac, install Python 3.12+, `uv`, `ffmpeg`, `ffprobe` and the Xcode Command Line Tools. From the repository root, run

```sh
uv run --locked python web/serve.py --native
```

1. Open [the local player](http://127.0.0.1:8765/). Under **Process audio**, choose **On this computer · Native** to run the Python pipeline or **In this browser · WebGPU** to use the browser models. The ordinary server command and hosted player only offer browser processing.
2. Expand **Native models** to change models. Choose a recording up to 512 MiB and click **Transcribe locally** or **Transcribe episode**, or load a feed and select an episode. The first run builds the required backends and downloads any missing local model weights. Allow several gigabytes of free space.
3. Keep the server running. It processes one episode at a time and shows the active stages. Reloading the page reconnects to an active job once the upload finishes. **Cancel** discards the unfinished run. If processing fails, check the message in the player and the terminal running the server.
4. The player opens when the transcript and chapters are ready. To reopen the episode later, use **Saved local episodes** or bookmark its player URL. Either local launch command can open completed episodes.

Native mode defaults to Cohere 2B Q8 with automatic language detection and Nemotron for numbered speakers. It keeps published MP3 chapters or timestamped show notes when available. Otherwise it uses BGE to find topic boundaries and numbers the chapters. The default settings keep the recording and transcript on this computer.

- **Transcription** offers local Cohere 2B, Cohere Nano, Whisper, Parakeet and Moondream models. Cohere on Metal supports Q4, Q8 and FP16. Selecting Deepgram Nova-3 sends the recording to Deepgram. Speaker separation always runs locally.
- **Speaker names**, **Missing chapter titles** and **Ad verification** each have their own provider and editable model ID. Choose a speaker model to enable optional proofreading with that model. Only missing chapter titles and candidate ad passages need model calls. If an optional provider fails, the player reports the issue and keeps the available results.
- Configure [provider access](cli.md#choosing-backends-and-models) before starting the server. Review the data-sharing notice and check the box for each run that uses a provider. Text providers can receive transcript text and episode details. Proofreading can send the full transcript in chunks. Providers may charge for requests already sent, even after cancellation.

The server saves completed runs under `runs/podcasts/native-<id>/`, outside browser history. Each folder includes an MP3, episode information, transcript and chapters. MP3 uploads are preserved. Other recordings are converted to MP3 for playback. Clearing browser data leaves these copies on disk. To remove one, delete its folder. Anyone with access to the local server can open the saved episodes.

## Listen and export

In browser mode, words appear as speech recognition progresses. In either mode, click a word, timestamp or chapter to play from that point. Scroll to read ahead, then turn **Follow** back on to follow playback. Click the artwork in the bottom bar to open **Now playing**. The skip buttons move back 15 seconds or forward 30 seconds.

For MP3s of at least 8 MiB, the player can start showing words while it decodes the rest of the recording. On files of at least 32 MiB it also reads a longer opening so the transcript can keep growing. There can still be a pause if transcription catches up. The player checks every early chunk against the complete audio and replaces the preview if the audio differs. This happens after the episode downloads. The shortcut runs on desktops reporting at least 8 GiB of memory. When both memory and mobile hints are missing, it can also run on non-touch Mac, Windows and Linux desktops with WebGPU and at least eight logical processors. These browsers use a smaller opening of at most 12 MiB. For MP3s of 64 MiB or larger, they start the opening preview and Nano setup together, then wait for Nano to load before decoding the full recording. This reduces memory pressure during setup and may delay speaker separation on a slow connection. Other devices and file types follow the usual full-file path.

For episodes of at least 15 minutes, supported desktops can start preparing chapters while speech recognition and speaker separation are both running. The language model can start naming speakers as soon as one of those two tasks finishes. After eight minutes of audio, the player uses only the portions both stages have processed. It checks the transcript and speaker evidence again before reusing any work. **Transcript first** keeps speaker inference queued until transcription finishes.

When no early batches are available, supported desktops can split chapter embeddings across three workers. The player preserves batch boundaries and retries with one worker if a secondary worker fails.

The time estimate covers speech recognition. Speaker separation runs alongside it and can finish later. Speaker names appear as soon as the player checks them against the complete transcript and feed credits. You can keep listening and searching while the model finishes chapter titles and any remaining checks. Wait for those stages to finish before exporting the complete results.

Choose **Export** next to **Edit episode** after processing. Save or cancel an open draft first. Downloads use the current saved version, including restored originals, without rerunning transcription.

- **Markdown** includes full speaker names, timestamps and chapters. **SRT** uses visible speaker labels. **WebVTT** uses voice tags for caption players.
- **Podcast JSON** follows [Podcasting 2.0 JSON Chapters](https://podcasting2.org/docs/podcast-namespace/examples/chapters/jsonChapters) with fractional seconds and extra ad information. **Timestamp list** gives one chapter per line with ad markers. Separate ad JSON is still under **Open episode** → **Processing details and exports**.
- **MP3 with chapters** writes a copy with [ID3 chapter frames](https://id3.org/id3v2-chapters-1.0). It preserves the MP3 audio without re-encoding. For an uncompressed ID3v2.2 tag, the exported copy uses ID3v2.3 and keeps standard metadata and cover art. Unrecognized frames are stored as private data. Compressed ID3v2.2 tags are unsupported. Browser uploads in other formats can use the standalone files. Native processing makes an MP3 for playback even when the source uses another format.

## Edit an episode

Choose **Edit episode** under the episode title once processing finishes. The player stays open and playback continues. Use the timestamps to listen while you edit. On a phone, switch between **Transcript** and **Chapters** without leaving edit mode.

- Select a **speaker name** to rename that voice throughout the episode. The transcript shows the full name on first appearance and the first name thereafter. Searching for the surname finds every appearance.
- Select a **passage** to correct its text. Press Enter or move to another field to finish the correction. Escape cancels the current field. Unchanged words keep their audio positions. New words use estimated times within the passage.
- Edit a **chapter title**, toggle **Ad** or choose **+ Add chapter**. The start time defaults to the current playback position. You can enter seconds, minutes and seconds, or hours, minutes and seconds.
- **Undo** and **Redo** act on one correction at a time. Use Ctrl+Z or ⌘Z to undo and add Shift to redo. A speaker rename counts as one action across all turns. Saving keeps up to 50 actions with the episode, including any actions available to redo.
- **Restore original** brings back the original speaker names, transcript, chapters and ad labels without rerunning the models. You can undo the entire restore in one step.

**Save changes** updates the player and future downloads. **Cancel** returns to the last save. Markdown uses full speaker names. Saved browser episodes store edits and history separately from the original results in this browser. With browser saving turned off, changes last for the current session, so export them before leaving. For **Saved local episodes**, the server writes a separate `player-edits.json` in the episode folder. The original transcript, chapter files and audio remain unchanged.

## Recently transcribed

In browser mode the player saves each completed transcription by default, including files opened from disk. Clear **Save audio and results in this browser** before starting to opt out. This preference is remembered when browser storage is available. Wait for processing to finish before closing the tab. A partial browser transcript cannot resume processing after a reload.

Choose **Open episode**, then **Play** or **Resume** under **Recently transcribed**. The player restores the original recording, transcript, speaker labels, chapters, summaries, ad results and playback position. Reopening skips the download and model runs, so changed ads cannot shift the timestamps. Feed items match on feed URL and episode GUID, or on the audio URL if no GUID exists. **Remove** deletes the saved copy and lets you transcribe the feed item again.

History belongs to this browser profile and site. Other devices, browsers and the local server have separate histories. Anyone using the same profile can open saved episodes. Browsers may clear data under storage pressure or when private browsing ends. If saving fails, the player shows a warning and you can still play and export your results. Export important transcripts for safekeeping.

## Generation settings

- **Speaker ID** matches voices to names. A speaker number is local to the episode. One voice can be split across IDs, or two people can share one ID. Dynamically inserted ad blocks and promo-only voices are masked before naming (while staying intact in the transcript) so cross-promos do not hijack episode speaker labels. Unclear matches stay numbered. The transcript can misspell names, especially when the feed has no credits.
- **Generate missing chapters** controls the fallback. The player prefers ID3v2.3 or ID3v2.4 CHAP frames, then a list of at least two increasing timestamps with titles in the notes. Published titles and start times are preserved. When generating chapters, the player looks for topic changes and splits stretches longer than ten minutes where the transcript provides a suitable boundary.
- **External Ads** is off by default. Embedded or show-note chapters labeled `Ad` or `Sponsor` are still tagged deterministically without running any model. Enable **External Ads** to classify dynamically inserted ads and sponsor reads locally using the shared Rust/WebAssembly multimodal classifier (reusing the BGE beat embeddings, 16 kHz audio features, speaker patterns, and lexical cues with zero LLM calls). Hiding a detected ad leaves the recording intact.
- **Diarize** selects the speaker separation backend. WebAssembly uses a smaller quantized model. Other stages may still require WebGPU. If scores freeze, the player retries once and marks unresolved spans as unknown.
- **Fused speaker separation** is an experimental WebGPU option in the same menu. It uses the same FP32 weights and combines several attention operations. Speaker probabilities may differ slightly. Check the processing log for the graph used. This option is off by default.
- **Transcript first** in the same menu gives transcription priority on WebGPU. Speaker preparation starts immediately, but the speaker model waits for the transcript before running its GPU steps. Choose this to read or search the full text sooner. Leave the default selected if you need the speaker labels as soon as possible.
- The default language model is Qwen3 1.7B via WebLLM. On WebGPU adapters that expose exactly nine storage buffers per shader stage, the player loads the [bundled WebLLM runtime with a compatible buffer limit](third-party.md) for this model. Firefox 157 on the M2 uses this path without browser preference changes. Long prompts use shorter excerpts from each voice. If naming fails, chapter titling can continue with numbered speakers.

## Data and network access

The player serves its own JavaScript and WebAssembly. The tab downloads model weights and configuration from Hugging Face. It reuses cached model files when browser storage permits. The local server checks the Hugging Face cache for the speech and speaker models first. Clearing site data may trigger a fresh download.

On page load, the player checks how quickly WebGPU returns results. When reads are consistently slow, Nano reads up to 64 tokens at once. On eligible desktops with slow reads it can also process two chunks together after the first chunk. With faster reads it uses up to eight tokens per read. This check runs in the background on each page load. You can select an episode immediately.

Compatible browsers also compare two GPU encoder kernels using synthetic data. The browser saves its kernel choice locally when possible and checks again when the reported GPU, browser version or shaders change. Neither check downloads models or episode audio. On eligible desktops without GPU subgroups or browser memory and mobile hints, the encoder test can run in the background for up to four seconds. Nano can use a verified result that arrives while it loads. It keeps the default kernel if no winner is available when it prepares the encoder. The choice stays fixed for that transcription.

After you choose an episode, some browsers also test faster GPU operations while loading the speaker model. The player uses each operation only if it gives identical results on test inputs and consistently runs faster. This check repeats for each episode.

On WebGPU devices without subgroups where the browser gives no memory estimate, the speaker worker also shares rotation calculations across layers to reduce temporary GPU memory. The log calls this graph `shared-rotation`. It uses the same FP32 weights. If the model is unfamiliar, initialization fails or the player retries on the page, the player uses the original graph.

Loading or searching a feed does not download model weights. When you select an episode for browser processing, Nano starts loading while the recording downloads. Canceling the download also cancels model preparation.

When the browser gives no memory estimate and the player can open the local recording, the tab releases its decoded audio after the ad scan finishes or is skipped. Speaker, chapter and ad previews then play from the same local file. If the player cannot open it, the tab keeps the decoded audio for previews.

On the nine-buffer Qwen3 path, the loader can read one more cached weight file of up to 32 MiB while it uploads the current file to the GPU. This applies only when the model is already cached.

The server receives the feed and selected audio URLs to fetch them from the publisher. Feed artwork may load directly from the publisher. A private feed link can contain an access token. Use the local server or open a file from disk for private material. The [hosted setup](cloudflare.md) uses a Cloudflare Worker for public feeds. Browser transcripts are not saved to the server.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| Feed does not load | Use the RSS XML URL instead of a show page. The local proxy supports public HTTP and HTTPS addresses on standard ports. The Worker requires HTTPS. Feeds are limited to 64 MiB. |
| Episode download fails | Check that the enclosure is accessible and no larger than 512 MiB. Some publishers block proxy downloads. Download the file separately and open it locally. |
| Model fails to load | Check the WebGPU status in **Generation settings**, available storage and network access. Try a shorter episode or disable optional stages. |
| No saved CLI episodes appear | **Saved local episodes** is only available on the Python server with a populated `runs/podcasts/<slug>/` directory. Browser sessions do not populate it. |

For a saved episode, put `episode.mp3`, `base/corrected.json` and `base/chapters.json` in its folder. Open `http://127.0.0.1:8765/?episode=<slug>` or select it from the list. See the [CLI guide](cli.md) to produce these files.
