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

1. Open [Podcast Transcriber](http://127.0.0.1:8765/). Paste an RSS URL such as `https://relay.fm/material/feed`, or choose **Use an audio file**.
2. Select an episode. The first run downloads the models and can use several gigabytes of storage. Keep the tab open while it works.
3. Search the transcript, jump to a chapter or turn on **Follow** to keep the current passage in view.
4. Choose **Open episode** to return to **Processing details and exports**. Download the Markdown transcript and chapter JSON before closing the tab.

The browser runs the models on your device. The server fetches the requested feed and episode, so use the local version for private feed links. Files you open from disk stay on your device. Check important quotes and speaker names against the recording.

## More guides

- [Browser player](docs/browser.md) covers settings, downloads, privacy and troubleshooting.
- [Command line](docs/cli.md) covers batch processing, resumable runs and standalone players.
- [How it works](docs/architecture.md) explains the stages and links to [performance measurements](docs/benchmarks.md).
- [Speaker review](docs/evaluation.md) explains how to check labels and compare models.
- [Development](docs/development.md) and [Cloudflare Workers](docs/cloudflare.md) cover testing and hosting.

## License

Podcast Transcriber is released under the [MIT License](LICENSE). Bundled libraries, fonts and downloaded models have [separate terms](docs/third-party.md).
