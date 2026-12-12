"""Refresh the checked-in browser runtimes. No build step is required to serve them."""

import gzip
import hashlib
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "web" / "runtime"
ORT = ROOT / "ort-1.31.1"
TRANSFORMERS = ROOT / "transformers-4.3.2"
WEBLLM = ROOT / "web-llm-0.2.89"
QWEN = "Qwen3-1.7B-q4f16_1_cs1k-webgpu.wasm"
GITHUB = "https://raw.githubusercontent.com/"


def download(url, sha256):
    with urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Unexpected SHA-256 for {url}")
    return data


def package(path, sha256):
    data = download("https://registry.npmjs.org/" + path, sha256)
    return tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")


def main():
    for folder in (ORT, TRANSFORMERS, WEBLLM):
        folder.mkdir(parents=True, exist_ok=True)

    with package(
        "onnxruntime-web/-/onnxruntime-web-1.31.1.tgz",
        "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c",
    ) as archive:
        base = "ort-wasm-simd-threaded.asyncify"
        for name in ("ort.webgpu.min.mjs", base + ".mjs"):
            (ORT / name).write_bytes(archive.extractfile("package/dist/" + name).read())
        wasm = archive.extractfile("package/dist/" + base + ".wasm").read()
        (ORT / (base + ".wasm.gz")).write_bytes(gzip.compress(wasm, compresslevel=9, mtime=0))

    upstream = GITHUB + "microsoft/onnxruntime/v1.31.1/"
    (ORT / "LICENSE.txt").write_bytes(download(
        upstream + "LICENSE", "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c"))
    (ORT / "ThirdPartyNotices.txt").write_bytes(download(
        upstream + "ThirdPartyNotices.txt", "143764b952fdb1a7c69ce653bfba74a7744d6a8a573bfb73e235fba356c83de3"))

    with package(
        "@huggingface/transformers/-/transformers-4.3.2.tgz",
        "5414fb47b11ae2a8c10a3aac68f833e6fb6e9bde03e9e612ad7da3ea9e9d2663",
    ) as archive:
        (TRANSFORMERS / "LICENSE.txt").write_bytes(archive.extractfile("package/LICENSE").read())
        # The web build leaves ONNX external. Workers cannot use page import maps.
        js = archive.extractfile("package/dist/transformers.web.min.js").read().decode()
        for name in ("onnxruntime-web/webgpu", "onnxruntime-common"):
            specifier = f'from"{name}"'
            if js.count(specifier) != 1:
                raise ValueError(f"Check the Transformers.js import for {name}")
            js = js.replace(specifier, 'from"../../asr/ort.js"')
        (TRANSFORMERS / "transformers.web.min.js").write_text(
            "// Modified by Podcast Transcriber to use the bundled ONNX Runtime.\n" + js, encoding="utf-8")

    with package(
        "@mlc-ai/web-llm/-/web-llm-0.2.89.tgz",
        "26cfeff1c687dbe3257a6e41db86a1ea454644e05a928e05c66f6fc7cafffd4a",
    ) as archive:
        (WEBLLM / "LICENSE.txt").write_bytes(archive.extractfile("package/LICENSE").read())
        (WEBLLM / "index.js").write_bytes(archive.extractfile("package/lib/index.js").read())

    # Match the prebuilt model entry in the pinned WebLLM release.
    (WEBLLM / QWEN).write_bytes(download(
        GITHUB + "mlc-ai/binary-mlc-llm-libs/main/web-llm-models/v0_2_87/base/" + QWEN,
        "363f4dbb789f0518e52295d1f4685d2d61feae4ac4e2a6a95621e4af29450bd7"))


if __name__ == "__main__":
    main()
