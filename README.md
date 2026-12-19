# Podcast Transcriber

Turn a podcast episode into a searchable transcript you can listen to. Paste a podcast RSS feed, pick an episode and click any word to hear it in context. You can also open an audio file from your device.

The player uses chapters embedded in the MP3 first, then timestamped topics from the show notes. If neither is available, it can generate chapters from the conversation. Speaker names are estimates based on the audio, introductions and feed credits.

## Try it locally

Use Python 3.12 or newer and a recent version of Chrome or Edge with WebGPU. The browser player needs no Python packages or API key.

```sh
git clone https://github.com/sarvagnan/podcast_transcriber.git
cd podcast_transcriber
python3 web/serve.py
```

1. Open [Podcast Transcriber](http://127.0.0.1:8765/). Search Apple Podcasts by name, paste a podcast RSS feed URL or choose **Use an audio file**.
2. Select an episode. The first run downloads the models and can use several gigabytes of storage. Keep the tab open while it works.
3. Search the transcript, jump to a chapter or turn on **Follow** to keep the current passage in view. Once processing finishes, choose [**Edit episode**](docs/browser.md#edit-an-episode) to identify speakers, correct text, add chapters or label ads.
4. Choose **Open episode** to find **Recently transcribed** and resume playback. Completed episodes include the original audio and results in this browser. Clear **Save audio and results in this browser** before transcribing to skip saving.
5. Choose [**Export**](docs/browser.md#listen-and-export) for Markdown, SRT, WebVTT, chapter JSON, timestamps or a chaptered MP3. Clearing site data removes saved episodes.

The browser runs the models on your device. The server fetches the requested feed and episode, so use the local version for private feed links. Opening a file in browser mode keeps it on your device. Check important quotes and speaker names against the recording.

## Run native transcription from the player

On an Apple Silicon Mac with [the native tools](docs/cli.md#requirements) installed, start the player with this command. No LLM account is required.

```sh
uv run --locked python web/serve.py --native
```

Open [the local player](http://127.0.0.1:8765/), leave **Process audio** set to **On this computer · Native**, choose an audio file and click **Transcribe locally**. You can also select a feed episode. The Python pipeline saves the audio, transcript and chapters on disk and opens the completed episode in the player. See [native processing](docs/browser.md#native-processing) for model downloads, storage and limits. Other local apps can [submit recordings and fetch transcript and chapter JSON](docs/native-api.md).

Expand **Native models** to change transcription models or select separate providers for speaker names, proofreading, chapter titles and ad checks. The player defaults to local processing. Deepgram receives audio when selected. Text providers can receive transcript excerpts and show notes. See [model selection and credentials](docs/cli.md#choosing-backends-and-models) or run `uv run python pipeline/run.py --list-models`.

## More guides

- [Browser player](docs/browser.md) covers settings, downloads, privacy and troubleshooting.
- [Command line](docs/cli.md) covers batch processing, resumable runs and standalone players.
- [How it works](docs/architecture.md) explains the stages and links to [performance measurements](docs/benchmarks.md).
- [Speaker review](docs/evaluation.md) explains how to check labels and compare models.
- [Development](docs/development.md) and [Cloudflare Workers](docs/cloudflare.md) cover testing and hosting.

## License

Podcast Transcriber is released under the [MIT License](LICENSE). Bundled libraries, fonts and downloaded models have [separate terms](docs/third-party.md).
