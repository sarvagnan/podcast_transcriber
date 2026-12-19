"""Speech presets shared by the CLI and the loopback player. No model imports."""

import os
import re

if __package__:
    from .adapters import ADAPTERS
    from .transcribe import COHERE_LANGUAGES, DEFAULT_MODELS, default_language, default_transcribe_backend
else:
    from adapters import ADAPTERS
    from transcribe import COHERE_LANGUAGES, DEFAULT_MODELS, default_language, default_transcribe_backend


COHERE = default_transcribe_backend()
SPEECH = {
    "cohere": ("Cohere 2B", COHERE, DEFAULT_MODELS[COHERE]),
    "nano": ("Cohere Nano", COHERE, "CohereLabs/cohere-transcribe-2.0-nano"),
    "whisper": ("Whisper large-v3 turbo", "whisper", DEFAULT_MODELS["whisper"]),
    "parakeet": ("Parakeet TDT v3 · MLX", "parakeet-mlx", DEFAULT_MODELS["parakeet-mlx"]),
    "moondream": ("Moondream Parakeet Ultra", "moondream", DEFAULT_MODELS["moondream"]),
    "deepgram": ("Deepgram Nova-3 · External", "deepgram", DEFAULT_MODELS["deepgram"]),
}
DIARIZATION = ("metal", "cpu", "transformers") if COHERE == "cohere-metal" else ("transformers",)
PRECISIONS = ("q8", "q4", "fp16")
TEXT_STAGES = ("correct", "chapters", "ads")


def catalog():
    return {
        "speech": [{"id": key, "label": label, "backend": backend, "model": model}
                   for key, (label, backend, model) in SPEECH.items()],
        "diarization": DIARIZATION, "precision": PRECISIONS, "adapters": ADAPTERS,
    }


def list_models():
    print("Transcription presets (--transcribe-backend, --transcribe-model)")
    for label, backend, model in SPEECH.values():
        print(f"  {label:32} {backend:20} {model}")
    print("Deepgram uploads audio. All other listed speech models run locally.")
    print("Nemotron (--diarize-backend):", ", ".join(DIARIZATION))
    print("Text providers (--adapter, --chapter-adapter, --ads-adapter):", ", ".join(ADAPTERS))
    print("Supply provider model IDs with --model, --chapter-model and --ads-model.")
    print("External providers may receive transcript text and show notes.")


def player_models(options):
    """Accept only built-in speech models and provider IDs, never paths, keys or URLs."""
    allowed = {"speech", "language", "precision", "diarization", "proofread", "allowExternal", *TEXT_STAGES}
    if not isinstance(options, dict) or options.keys() - allowed:
        raise ValueError("Unknown native model settings.")
    speech = options.get("speech", "cohere")
    precision = options.get("precision", "q8")
    diarization = options.get("diarization", DIARIZATION[0])
    if (not isinstance(speech, str) or speech not in SPEECH
            or precision not in PRECISIONS or diarization not in DIARIZATION):
        raise ValueError("Select a supported speech model and speaker backend.")
    backend = SPEECH[speech][1]
    language = options.get("language", default_language(backend))
    if "language" in options and not (backend == "whisper" and language == "auto") and (
            backend != COHERE or language not in ("auto", *COHERE_LANGUAGES)):
        raise ValueError("Choose automatic detection or a supported Cohere language.")
    result = dict(speech=speech, language=language, precision=precision, diarization=diarization)
    external = speech == "deepgram"
    for stage in TEXT_STAGES:
        if stage not in options:
            continue
        choice = options[stage]
        if not isinstance(choice, dict) or choice.keys() != {"adapter", "model"}:
            raise ValueError("Select a provider and model ID.")
        adapter, model = choice["adapter"], choice["model"]
        if (adapter not in ADAPTERS or not isinstance(model, str)
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:@+\-]{0,159}", model)
                or ".." in model or "://" in model):
            raise ValueError("Choose a supported provider and enter a valid model ID.")
        external = True
        result[stage] = choice
    if options.get("proofread") is True and "correct" in result:
        result["proofread"] = True
    if external and options.get("allowExternal") is not True:
        raise ValueError("Confirm the use of external models in Native models.")
    keys = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "compatible": "PODCAST_LLM_BASE_URL"}
    for stage in TEXT_STAGES:
        key = keys.get(result.get(stage, {}).get("adapter"))
        if key and not os.environ.get(key):
            raise ValueError(f"Set {key} in the server environment and restart the local player.")
    if speech == "deepgram" and not os.environ.get("DEEPGRAM_API_KEY"):
        raise ValueError("Set DEEPGRAM_API_KEY in the server environment and restart the local player.")
    return result
