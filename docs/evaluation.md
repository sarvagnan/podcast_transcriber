# Reviewing results and testing speaker changes

These tools are optional. They use saved runs and local audio that are excluded from Git. For a new review collection, put each MP3 at `runs/podcasts/<slug>/episode.mp3` and run the [CLI](cli.md) with `--out-dir runs/podcasts/<slug>/base` and the corresponding RSS metadata. Use a separate directory for each recording. The review tools also recognize older benchmark layouts if present.

## Reviewing processed episodes

The [Missing names queue](http://127.0.0.1:18767/#missing) shows each recording once, sorted by the number of transcript words on numbered voice IDs. Filter for [no names](http://127.0.0.1:18767/#unnamed) or [partial labels](http://127.0.0.1:18767/#partial). These counts exclude unassigned speech (ID −1) and include numbered clips and music. The optional local file `runs/episode-review-notes.json` supplies observations and passage links only when the transcript and current labels still match the reviewed version.

Run `.venv/bin/python pipeline/episode_review.py --serve` and open [Episode review](http://127.0.0.1:18767/). Restart the command to pick up new results. It reads saved local episodes under `runs/podcasts/*/base`, a legacy run at `runs/atp720` and browser results in `runs/podlist50`. Alternate model benchmarks for the same audio are omitted. Separate feed entries stay available for comparison.

Select **Recovered** to compare the original transcript with a successful CPU retry from `runs/voice-lab/recovery-test`. Run `pipeline/correct.py` with `--speakers-only` on the recovered `<slug>-cpu.json` and save the output under `checked/<slug>-cpu-named.json` in that directory. The review uses those labels only when the episode title and every turn's voice ID, times and text match the retry. Otherwise it shows numbered speakers.

**Updated labels** shows browser runs where rechecking the saved speaker labels against the RSS credits and transcript changed a name. The resolver looks through the entire transcript for introductions, handoffs and short co-host roll calls. Names inferred from dialogue alone can retain speech recognition errors. Use **View original** to compare. **Original duplicates** lists runs where the original output assigned a name to multiple IDs. The episode view shows the affected IDs and whether the updated labels kept the name on one voice.

Local recordings support direct seeking. Browser recordings are requested from the publisher only when you select **Load audio from publisher**. Expired links and changed ads can affect playback. Run the command without `--serve` to create a private, text-only copy in `runs/episode-review.html`. The copy contains the full transcripts and chapters. Keep it private.

Speaker identification uses only the current transcript and feed. The browser and native pipeline share the role labels and phrases in [speaker_cues.json](../web/speaker_cues.json). They scan the entire episode for introductions, sign-offs and exchanges, keeping the original turn numbers when selecting short excerpts for the model. The resolver can use a unique feed spelling to correct a transcription error. A show description may list rotating hosts, so check that the episode supports each name. The shared [speaker cases](../tests/speaker-cases.json) cover ambiguous matches and voices that should stay numbered.

## Reviewing speaker changes by ear

The single-episode and batch runners check for frozen speaker scores after speech recognition finishes. If all speaker scores repeat exactly below 0.30 for at least ten seconds with three or more word starts, the combine stage retries speaker separation once. Native runs retry on CPU, and Transformers runs use a fresh Transformers process. Speech recognition does not run again. A healthy retry replaces the speaker assignments for the whole episode because a new run can number voices differently. Its raw output is saved alongside the combined transcript as `combined_recovered.json` and `combined_recovered_probs.npy`. The original scores stay unchanged.

If recovery fails or the WAV is missing, the affected passage displays **Unknown speaker** (ID -1). Elsewhere a low-confidence word can inherit the previous speaker for up to two seconds after the last confident word. The default `--smoothing confidence` protects a short interjection if either word leads the next most likely speaker by 0.80 or more. Use `--smoothing baseline` for the previous sentence smoothing or `--smoothing none` to disable smoothing. Both keep the two-second limit.

Cached transcripts stay unchanged. To rebuild a saved run, select `--combine --force` and include the subsequent stages you want regenerated. For a standalone comparison, give `combine.py` its own output path and pass `--retry-audio` to enable recovery.

```bash
.venv/bin/python pipeline/combine.py runs/podcasts/example/base/transcript.json \
  runs/podcasts/example/base/diarization.json runs/example-confidence.json \
  --retry-audio runs/podcasts/example/base/audio_16k.wav

.venv/bin/python pipeline/speaker_review.py build \
  --predictions runs/speaker-test/v2-Qwen3/validated \
  --predictions runs/speaker-test/v2-LFM3/validated
.venv/bin/python pipeline/speaker_review.py serve
.venv/bin/python pipeline/speaker_review.py score
```

The builder reads `runs/podcasts/<episode>/base` by default. Each folder needs the saved transcript, diarization JSON, probability array and 16 kHz WAV. It verifies the saved smoothing mode against the combined transcript and reproduces the historical fallback for older runs. Omit the optional prediction directories to skip sampling raw name conflicts and duplicates. The build writes a manifest and summary in `runs/speaker-review`. It leaves the source episodes and existing labels alone. Restart the server after rebuilding.

Open [speaker review](http://127.0.0.1:18766/). Play the highlighted phrase and compare it with the numbered voice samples, which are selected separately within each episode. Select a voice, optionally record a known name, then save. Other voice, Overlapping and Unsure are excluded from assignment scores. An episode can contain merged voices or several IDs for the same voice. Mark ambiguous cases as Unsure. A new visit resumes at the first unanswered clip.

The server saves human decisions in `labels.json`. The score command reports them separately from any assistant listening checks in `listening-checks.json`. It matches labels by episode, word position, timestamp, text and reference samples. A new set of voice references requires review again. Only random controls sample the full episode, with two word positions per episode. Changed clips isolate disagreements between baseline and confidence. Smoothed clips isolate disagreements between confidence and no smoothing. Keep these groups separate when interpreting results. The optional names are for later auditing.

Run `node tests/review-playwright.cjs` with Playwright installed or set `PW` to a local Playwright package directory. The test runs the app with a disposable copy of the manifest in Chromium, Firefox and WebKit.

## Testing voice embeddings on saved audio

The optional experiment uses the same saved episodes as speaker review. It keeps all reports, embeddings and audio references local in `runs/voice-lab`. Run the audit alone to check for repeated low scores during transcribed speech.

```bash
.venv/bin/python pipeline/voice_audit.py
lab=runs/voice-lab
uv venv --python 3.12 "$lab/env"
uv pip install --python "$lab/env/bin/python" numpy==2.5.5 scipy==1.18.1 kaldi-native-fbank==1.23.3 onnxruntime==1.32.0
mkdir -p "$lab/models"
curl -fL https://huggingface.co/Wespeaker/wespeaker-voxceleb-ecapa-tdnn512/resolve/89426e111abc9ffcc40279baf808e087693c6e9b/voxceleb_ECAPA512.onnx -o "$lab/models/ecapa.onnx"
curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx -o "$lab/models/wespeaker.onnx"
"$lab/env/bin/python" pipeline/voice_experiment.py
"$lab/env/bin/python" pipeline/voice_recluster.py
```

Extraction verifies both model hashes, then samples up to 2.8 seconds per turn or 24-second block. Turns under 1.5 seconds keep their previous assignment. To compare fresh probabilities, put matching arrays in `diagnostics/<episode>-metal_probs.npy` under the lab directory and run both experiment commands again with `--refresh`. The refreshed report combines those episodes with untouched originals. Use `--force` on extraction if the underlying audio changes, and discard stale listening judgments for replaced audio.

To score pairs, listen to the two WAV intervals in each `pairs.json` entry without viewing predictions. Save a mapping from pair ID to `same`, `different` or `unsure` in `runs/voice-lab/pair-checks.json`, then rerun clustering. The report in `results.json` separates controls from disagreements. These deliberately sampled pairs measure agreement with the listener on selected clips. They cannot estimate overall diarization accuracy.

## Testing speaker identification on saved transcripts

Use the existing combined turns and RSS context to test just the naming step. With a local OpenAI-compatible server already running, write to a separate file to preserve a proofread transcript.

```bash
uv run python pipeline/correct.py runs/episode/combined.json runs/episode/named.json \
  --context runs/episode/context.json --speakers-only \
  --adapter openai --model Qwen3-1.7B --base-url http://127.0.0.1:8080/v1
```

The output includes the original words and timestamps. The adjacent `named_edits.json` records the raw proposals and final speaker labels. Each model proposal cites a turn number. The resolver checks introductions, replies and credits across all IDs. A full self-introduction has priority. A name can belong to only one speaker ID per episode. A direct question ending in a unique credited first name or an explicit “take it away” handoff supports the next speaker. When several hosts introduce themselves by first name in a single merged turn, that voice stays numbered. A separate, unambiguous handoff can still identify another voice. The resolver never assigns the last remaining name by elimination. If the strongest claims tie, including two matching self-introductions, both voices stay numbered. A label marked `RSS only` has weaker support and is worth checking.

The single and batch runners accept `--correct --speakers-only` to skip proofreading. They use the usual correction output paths and caching rules. To test chapter generation against publisher chapters, use `--blind-chapters`. To import embedded chapters when resuming, include the original audio path. The chapter stage uses `ffprobe` and falls back to a list of at least two increasing timestamps with titles from the notes. The method in `chapters.json` records the source.
