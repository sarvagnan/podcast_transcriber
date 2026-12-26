"""One local player job at a time. Only completed episodes enter the sample library."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
import wave

from .build_player import timed_words
from .model_choices import SPEECH, player_models

ROOT = Path(__file__).resolve().parents[1]
# Limit media tools to standalone files. In particular, never follow playlists.
INPUT_FLAGS = ["-protocol_whitelist", "file", "-format_whitelist",
               "mp3,wav,flac,ogg,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aiff"]


class NativeError(Exception):
    pass


def read_context(raw):
    try:
        fields = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise NativeError("Invalid episode information. Select the recording again.") from None
    if not isinstance(fields, dict) or any(not isinstance(fields.get(k), str) for k in ("title", "show", "notes")):
        raise NativeError("Expected an episode title, show and notes.")
    context = {"show": {"title": fields["show"][:500]},
               "episode": {"title": fields["title"].strip()[:500] or "Untitled episode",
                           "show_notes": fields["notes"]}}
    try:
        return context, player_models(fields.get("models", {}))
    except ValueError as exc:
        raise NativeError(str(exc)) from exc


def native_episode_files(source):
    """All inputs to native_episode, also used to invalidate cached edit limits."""
    base = source / "base"
    return {
        "context": base / "context.json", "meta": source / "episode_meta.json",
        "corrected": base / "corrected.json", "combined": base / "combined.json",
        "ads": base / "ads.json", "chapters": base / "chapters.json",
    }


def native_episode(source):
    files = native_episode_files(source)
    context = json.loads(files["context"].read_text())
    meta = json.loads(files["meta"].read_text())
    corrected = files["corrected"].is_file()
    transcript = json.loads(files["corrected" if corrected else "combined"].read_text())
    if corrected:
        for turn in transcript["turns"]:
            turn["words"] = timed_words(turn)
    ads = json.loads(files["ads"].read_text()) if files["ads"].is_file() else {}
    chapters = json.loads(files["chapters"].read_text())
    return {"native": True, "title": context["episode"]["title"], "show": context["show"]["title"],
            "notes": context["episode"]["show_notes"], "turns": transcript["turns"],
            "speakers": transcript.get("speakers", {}), "adReport": ads or None,
            "models": meta.get("models"), "warnings": meta.get("warnings", []),
            "chapters": chapters["chapters"], "duration": chapters["duration"],
            "method": chapters["method"]}


class NativeJobs:
    def __init__(self, library):
        self.library = library
        self.lock = threading.Lock()
        self.current = None

    def status(self):
        with self.lock:
            return self.current.status() if self.current else None

    def start(self, stream, size, context, models=None):
        with self.lock:
            if self.current and self.current.state == "running":
                return None
            self.current = job = Job(self.library, context, self.lock, models or player_models({}))
        try:
            job.receive(stream, size)
            job.thread.start()
        except (OSError, NativeError) as exc:
            job.fail(str(exc) if isinstance(exc, NativeError) else "Could not save audio. Check disk space and permissions.")
            job.cleanup()
            raise NativeError(job.error) from exc
        return job.status()

    def cancel(self, job_id):
        with self.lock:
            job = self.current
            if job and job.id == job_id and job.state == "running":
                job.cancelled.set()
                return True
        return False

    def close(self):
        with self.lock:
            job = self.current
            if job:
                job.cancelled.set()
        if job and job.thread.is_alive():
            job.thread.join()


class Job:
    def __init__(self, library, context, lock, models):
        self.lock = lock
        self.models = models
        self.warnings = []
        self.id = "native-" + uuid.uuid4().hex
        self.library = library
        self.context = context
        self.state = "running"
        self.stage = "upload"
        self.error = None
        self.folder = None
        self.cancelled = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def status(self):
        stage = self.stage
        if stage == "speech":
            transcribed = (self.base / "transcript.json").exists()
            separated = (self.base / "diarization.json").exists()
            if transcribed and separated:
                stage = "combine"
            elif transcribed:
                stage = "diarize"
            elif separated:
                stage = "transcribe"
        return dict(id=self.id, state=self.state, stage=stage, error=self.error, models=self.models,
                    title=self.context["episode"]["title"])

    def receive(self, stream, size):
        self.library.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(dir=self.library.parent, prefix=".upload-"))
        with (self.folder / "input").open("wb") as dest:
            while size:
                block = stream.read(min(size, 1024 * 1024))
                if not block or self.cancelled.is_set():
                    raise NativeError("Audio upload interrupted. Select the file and try again.")
                dest.write(block)
                size -= len(block)

    def cleanup(self):
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)

    def fail(self, message):
        self.error = message
        self.state = "failed"

    def command(self, args, advice):
        if self.cancelled.is_set():
            raise NativeError("Cancelled")
        with (self.folder / "run.log").open("ab") as log:
            with subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=log, start_new_session=True) as process:
                while process.poll() is None:
                    if self.cancelled.wait(0.25):
                        # The CLI launches speech recognition and diarization as children.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        raise NativeError("Cancelled")
                if process.returncode:
                    raise NativeError(advice)

    def optional_stage(self, command, stage, output):
        self.stage = stage
        choice = self.models[stage]
        args = [*command, "--stages", stage, "--adapter", choice["adapter"], "--model", choice["model"]]
        if stage == "correct" and not self.models.get("proofread"):
            args.append("--speakers-only")
        label = "Speaker identification" if stage == "correct" else "Ad verification"
        try:
            self.command(args, label + " failed.")
        except NativeError:
            if self.cancelled.is_set():
                raise
            (self.base / output).unlink(missing_ok=True)
            self.warnings.append(f"{label} failed. Check the {choice['adapter']} model and credentials.")
            return
        if stage == "correct":
            audit = json.loads((self.base / "corrected_edits.json").read_text())
            if (audit.get("stage1_usage") or {}).get("speaker_error"):
                self.warnings.append("The speaker model returned invalid names. Numbered labels were kept.")
        elif json.loads((self.base / output).read_text()).get("llm_errors"):
            self.warnings.append("Some ad checks failed. Check the model and credentials.")

    def process(self):
        self.stage = "audio"
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise NativeError("Install ffmpeg and ffprobe on the server, then restart it.")
        self.base = self.folder / "base"
        self.base.mkdir()
        audio = self.folder / "episode.mp3"
        upload = self.folder / "input"
        wav = self.base / "audio_16k.wav"
        context = self.base / "context.json"
        context.write_text(json.dumps(self.context))
        invalid = "Cannot decode this audio. Try a playable MP3, WAV or M4A file."
        try:
            container = subprocess.check_output(
                ["ffprobe", "-v", "error", *INPUT_FLAGS,
                 "-show_entries", "format=format_name", "-of", "csv=p=0", str(upload)],
                stderr=subprocess.DEVNULL, timeout=30).strip()
        except subprocess.SubprocessError as exc:
            raise NativeError(invalid) from exc
        if not container:
            raise NativeError(invalid)
        # Keep original MP3 bytes, including ID3 chapter labels and seek offsets.
        decode = ["ffmpeg", "-nostdin", "-v", "error", *INPUT_FLAGS, "-i", str(upload),
                  "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-map_metadata", "-1", str(wav)]
        if container != b"mp3":
            decode += ["-map", "0:a:0", "-map_chapters", "0", "-c:a", "libmp3lame", "-q:a", "2", str(audio)]
        self.command(decode, invalid)
        if container == b"mp3":
            upload.rename(audio)
        else:
            upload.unlink()
        with wave.open(str(wav)) as f:
            duration = f.getnframes() / f.getframerate()
        if not duration:
            raise NativeError(invalid)
        self.stage = "speech"
        command = [sys.executable, "pipeline/run.py", str(audio), "--out-dir", str(self.base)]
        label, backend, model = SPEECH[self.models["speech"]]
        self.command([*command, "--transcribe-backend", backend, "--transcribe-model", model,
                      "--language", self.models["language"],
                      "--transcribe-quant", self.models["precision"], "--diarize-backend", self.models["diarization"],
                      "--stages", "transcribe,diarize,combine"],
                     f"Speech processing failed with {label}. Check the server log, dependencies and model access.")
        combined = self.base / "combined.json"
        if not json.loads(combined.read_text())["turns"]:
            raise NativeError("No speech detected. Try a recording with clear spoken audio.")
        if "correct" in self.models:
            self.optional_stage(command, "correct", "corrected.json")
        corrected = self.base / "corrected.json"
        transcript = corrected if corrected.exists() else combined
        self.stage = "chapters"
        titler = self.models.get("chapters")
        options = ["--adapter", titler["adapter"], "--model", titler["model"]] if titler else ["--no-titles"]
        self.command([sys.executable, "pipeline/chapterize.py", str(transcript), str(self.base / "chapters.json"),
                      "--audio", str(audio), "--context", str(context), "--method", "local-dp", *options],
                     "Chapter generation failed. Check the server log and the BGE model download.")
        chapters = json.loads((self.base / "chapters.json").read_text())
        if not chapters["chapters"]:
            raise NativeError("No chapters were produced. Check the recording and try again.")
        if chapters.get("title_errors"):
            self.warnings.append("Some chapters could not be titled. Check the model and credentials.")
        if "ads" in self.models:
            self.optional_stage(command, "ads", "ads.json")
        elif chapters.get("method") in ("embedded", "show-notes"):
            self.command([*command, "--ads"], "Published chapter ad tagging failed.")
        wav.unlink()
        (self.folder / "episode_meta.json").write_text(json.dumps({
            "show_title": self.context["episode"]["title"], "probed_duration_seconds": duration,
            "models": self.models, "warnings": self.warnings,
        }))
        (self.folder / "run.log").unlink()
        # Acknowledging Cancel and publishing an episode must be mutually exclusive.
        with self.lock:
            if not self.cancelled.is_set():
                self.folder.rename(self.library / self.id)
                self.state = "complete"

    def run(self):
        try:
            self.process()
        except (OSError, ValueError, KeyError, wave.Error, EOFError, NativeError) as exc:
            if not self.cancelled.is_set():
                self.fail(str(exc) if isinstance(exc, NativeError) else
                          "Could not finish processing. Check server logs, disk space and file permissions.")
                print(f"[native] {self.id} ({self.stage}): {exc}", file=sys.stderr)
                log = self.folder / "run.log"
                if log.exists():
                    with log.open("rb") as f:
                        f.seek(max(0, log.stat().st_size - 2000))
                        print(f.read().decode(errors="replace"), file=sys.stderr)
        finally:
            if self.state == "running":
                if self.cancelled.is_set():
                    self.state = "cancelled"
                else:
                    self.fail("Processing stopped unexpectedly. Check the server terminal and try again.")
            self.cleanup()
