"""Pluggable agent adapters inspired by AgentExpense.

Supports the coding-agent CLIs already installed and signed in on this machine
(claude, codex, pi, opencode) with tools/shell disabled and strict JSON Schema
structured outputs, plus direct HTTP APIs (openai, anthropic, ollama).
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path


def extract_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _require_bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        for extra in (Path.home() / ".local/bin" / name, Path("/opt/homebrew/bin") / name):
            if extra.is_file() and os.access(extra, os.X_OK):
                return str(extra)
        raise FileNotFoundError(f"Adapter executable {name!r} not found on PATH")
    return path


def _run_claude(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None,
    effort: str | None,
    timeout: int,
) -> tuple[dict, dict]:
    binary = _require_bin("claude")
    cmd = [
        binary,
        "-p",
        "--tools",
        "",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--no-chrome",
        "--permission-mode",
        "dontAsk",
        "--system-prompt",
        system_prompt,
        "--json-schema",
        json.dumps(schema),
        "--output-format",
        "json",
    ]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]

    env = os.environ.copy()
    env.update(
        CLAUDE_CODE_DISABLE_CLAUDE_MDS="1",
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
        CLAUDE_CODE_DISABLE_WORKFLOWS="1",
        DISABLE_AUTOUPDATER="1",
    )

    with tempfile.TemporaryDirectory(prefix="pod-claude-") as work:
        proc = subprocess.run(
            cmd,
            input=user_prompt,
            cwd=work,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        try:
            env_json = json.loads(proc.stdout)
            if env_json.get("result"):
                detail = str(env_json["result"])
        except Exception:
            pass
        raise RuntimeError(f"claude exited {proc.returncode}: {detail[:500]}")

    envelope = json.loads(proc.stdout)
    if envelope.get("is_error"):
        raise RuntimeError(f"claude returned error: {envelope.get('result', '')[:500]}")

    answer = envelope.get("structured_output")
    if answer is None:
        answer = extract_json_object(envelope.get("result", ""))
    usage = envelope.get("usage") or {}
    if "total_cost_usd" in envelope:
        usage = {**usage, "cost_usd": envelope["total_cost_usd"]}
    return answer, usage


def _run_codex(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None,
    effort: str | None,
    timeout: int,
) -> tuple[dict, dict]:
    binary = _require_bin("codex")
    combined_prompt = f"{system_prompt}\n\n{user_prompt}"

    with tempfile.TemporaryDirectory(prefix="pod-codex-") as work:
        work_path = Path(work)
        schema_path = work_path / "schema.json"
        answer_path = work_path / "answer.json"
        schema_path.write_text(json.dumps(schema))

        cmd = [
            binary,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--ignore-user-config",
            "--ignore-rules",
            "--disable",
            "shell_tool",
            "--disable",
            "unified_exec",
            "--disable",
            "plugins",
            "--disable",
            "apps",
            "--disable",
            "memories",
            "--disable",
            "hooks",
            "-c",
            "skills.include_instructions=false",
            "-c",
            'web_search="disabled"',
            "--json",
            "--output-schema",
            str(schema_path),
            "-o",
            str(answer_path),
        ]
        if model:
            cmd += ["-m", model]
        if effort:
            cmd += ["-c", "model_reasoning_effort=" + json.dumps(effort)]
        cmd.append("--")

        proc = subprocess.run(
            cmd,
            input=combined_prompt,
            cwd=work,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"codex exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:500]}")

        usage = {}
        m_model = re.search(r"^model:\s*(\S+)", proc.stderr, re.M)
        if m_model:
            usage["model"] = m_model.group(1)
        for line in proc.stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                usage.update(ev["usage"])

        if not answer_path.is_file():
            raise RuntimeError("codex finished without writing answer.json")
        answer = json.loads(answer_path.read_text())
        return answer, usage


def _run_pi(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None,
    effort: str | None,
    timeout: int,
) -> tuple[dict, dict]:
    binary = _require_bin("pi")
    full_prompt = (
        f"{system_prompt}\n\n{user_prompt}\n\n"
        f"Return ONLY one JSON object matching this JSON Schema:\n{json.dumps(schema)}"
    )
    cmd = [
        binary,
        "--print",
        "--no-session",
        "--no-tools",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
    ]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--thinking", effort]

    with tempfile.TemporaryDirectory(prefix="pod-pi-") as work:
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            cwd=work,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"pi exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:500]}")
    return extract_json_object(proc.stdout), {}


def _run_opencode(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None,
    effort: str | None,
    timeout: int,
) -> tuple[dict, dict]:
    binary = _require_bin("opencode")
    full_prompt = (
        f"{system_prompt}\n\n{user_prompt}\n\n"
        f"Return ONLY one JSON object matching this JSON Schema:\n{json.dumps(schema)}"
    )
    cmd = [binary, "run", "--standalone", "--archived", "--format", "json"]
    if model:
        cmd += ["--model", f"{model}#{effort}" if effort else model]
    cmd.append("--")

    with tempfile.TemporaryDirectory(prefix="pod-opencode-") as work:
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            cwd=work,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"opencode exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:500]}")

    texts = []
    usage: dict = {}
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        ev_type = ev.get("type")
        part = ev.get("part") or {}
        if ev_type == "text":
            if isinstance(part, dict) and part.get("text"):
                texts.append(part["text"])
            elif isinstance(ev.get("text"), str):
                texts.append(ev["text"])
        elif ev_type == "step_finish" and isinstance(part, dict):
            if isinstance(part.get("tokens"), dict):
                usage["tokens"] = part["tokens"]
            if "cost" in part:
                usage["cost_usd"] = part["cost"]
    raw = "".join(texts) if texts else proc.stdout
    return extract_json_object(raw), usage


def _run_ollama(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None,
    base_url: str | None,
    timeout: int,
) -> tuple[dict, dict]:
    url = (base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
    payload = {
        "model": model or "qwen3.5:latest",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": schema,
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": 16384},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return extract_json_object(data["message"]["content"]), {
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "completion_tokens": data.get("eval_count", 0),
    }


def _run_openai(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None,
    base_url: str | None,
    timeout: int,
    compatible: bool = False,
) -> tuple[dict, dict]:
    if compatible:
        base_url = base_url or os.environ.get("PODCAST_LLM_BASE_URL")
        if not base_url or not model:
            raise ValueError("Set PODCAST_LLM_BASE_URL and specify the compatible server's model.")
        key = os.environ.get("PODCAST_LLM_API_KEY")
    else:
        base_url = base_url or "https://api.openai.com/v1"
        key = os.environ.get("OPENAI_API_KEY")
        if base_url.rstrip("/") == "https://openrouter.ai/api/v1":
            key = os.environ.get("OPENROUTER_API_KEY") or key
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {
        "model": model or "gpt-5-mini",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "response", "strict": True, "schema": schema},
        },
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return extract_json_object(data["choices"][0]["message"]["content"]), data.get("usage") or {}


def _run_anthropic(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None,
    base_url: str | None,
    timeout: int,
) -> tuple[dict, dict]:
    url = (base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"
    key = os.environ.get("ANTHROPIC_API_KEY") or ""
    payload = {
        "model": model or "claude-sonnet-4-6",
        "max_tokens": 4096,
        "temperature": 0.0,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = "".join(b["text"] for b in data["content"] if b.get("type") == "text")
    return extract_json_object(text), data.get("usage") or {}


ADAPTERS = ("claude", "codex", "pi", "opencode", "ollama", "openai", "anthropic", "compatible")


def resolve_models(args):
    """Inherit model IDs and effort only within the same provider."""
    def stage(adapter, model, effort, previous):
        if adapter and adapter != previous[0]:
            previous = (adapter, None, None)
        return previous[0], model or previous[1], effort or previous[2]

    correction = stage(args.adapter, args.model, args.effort, ("codex", "gpt-6.1-terra", "medium"))
    chapters = stage(args.chapter_adapter, args.chapter_model, args.chapter_effort, correction)
    ads = stage(args.ads_adapter, args.ads_model, args.ads_effort, chapters)
    return correction, chapters, ads


def run_agent(
    adapter: str,
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    model: str | None = None,
    effort: str | None = None,
    base_url: str | None = None,
    timeout: int = 300,
) -> tuple[dict, dict]:
    if adapter == "claude":
        return _run_claude(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            model=model,
            effort=effort,
            timeout=timeout,
        )
    if adapter == "codex":
        return _run_codex(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            model=model,
            effort=effort,
            timeout=timeout,
        )
    if adapter == "pi":
        return _run_pi(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            model=model,
            effort=effort,
            timeout=timeout,
        )
    if adapter == "opencode":
        return _run_opencode(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            model=model,
            effort=effort,
            timeout=timeout,
        )
    if adapter == "ollama":
        return _run_ollama(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            model=model,
            base_url=base_url,
            timeout=timeout,
        )
    if adapter in ("openai", "compatible"):
        return _run_openai(
            compatible=adapter == "compatible",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            model=model,
            base_url=base_url,
            timeout=timeout,
        )
    if adapter == "anthropic":
        return _run_anthropic(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            model=model,
            base_url=base_url,
            timeout=timeout,
        )
    raise ValueError(f"Unsupported adapter: {adapter}")
