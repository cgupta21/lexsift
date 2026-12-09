"""Installs pinned official llama.cpp Windows CUDA binary and downloads ONLY the 2 approved models."""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_GEN = ROOT / "research" / "local_gen"
LLAMA_DIR = LOCAL_GEN / "llama_cpp"
MODELS_DIR = LOCAL_GEN / "models"
MANIFEST_PATH = LOCAL_GEN / "setup_manifest.json"
USER_AGENT = "LexsiftSetup/1.0"

LLAMA_ASSETS = [
    (
        "llama-b13043-bin-win-cuda-12.4-x64.zip",
        "https://github.com/ggml-org/llama.cpp/releases/download/b13043/llama-b13043-bin-win-cuda-12.4-x64.zip",
        376353870,
    ),
    (
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
        "https://github.com/ggml-org/llama.cpp/releases/download/b13043/cudart-llama-bin-win-cuda-12.4-x64.zip",
        391443627,
    ),
]

APPROVED_MODELS = [
    {
        "id": "qwen3_4b_instruct_2507",
        "repo": "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF",
        "revision": "ae44f08e1392f39c0e474af10c3ff8355c8b6688",
        "filename": "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "expectedBytes": 2497280736,
        "expectedSha256": "2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e",
        "license": "Apache-2.0",
    },
    {
        "id": "llama32_3b_instruct",
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "revision": "5ab33fa94d1d04e903623ae72c95d1696f09f9e8",
        "filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "expectedBytes": 2019377696,
        "expectedSha256": "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
        "license": "Llama-3.2-Community-License",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, expected_bytes: int | None = None) -> None:
    if dest.exists() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        print(f"[SKIP] {dest.name} already present ({dest.stat().st_size} bytes)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"[DOWNLOAD] {dest.name} ...", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        downloaded = 0
        while chunk := resp.read(2 * 1024 * 1024):
            out.write(chunk)
            downloaded += len(chunk)
            if downloaded % (200 * 1024 * 1024) < 2 * 1024 * 1024:
                print(f"  {dest.name}: {downloaded / (1024**2):.1f} MB", flush=True)
    tmp.replace(dest)
    print(f"[DONE] {dest.name}: {dest.stat().st_size} bytes", flush=True)


def main() -> None:
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Install llama.cpp b13043 Windows CUDA
    llama_server = LLAMA_DIR / "llama-server.exe"
    if not llama_server.exists():
        for name, url, size in LLAMA_ASSETS:
            zpath = LLAMA_DIR / name
            _download_file(url, zpath, size)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(LLAMA_DIR)
            zpath.unlink(missing_ok=True)
    assert llama_server.exists(), f"Missing {llama_server}"

    # 2. Download & verify ONLY the 2 approved models at immutable revisions
    verified_models = []
    for m in APPROVED_MODELS:
        dest = MODELS_DIR / m["filename"]
        url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['filename']}"
        _download_file(url, dest, m["expectedBytes"])
        actual_size = dest.stat().st_size
        actual_sha = _sha256_file(dest)
        if actual_size != m["expectedBytes"] or actual_sha != m["expectedSha256"]:
            raise RuntimeError(
                f"Checksum/size mismatch for {m['filename']}: "
                f"size={actual_size} vs {m['expectedBytes']}, sha={actual_sha} vs {m['expectedSha256']}"
            )
        verified_models.append({**m, "actualBytes": actual_size, "actualSha256": actual_sha, "localPath": str(dest)})
        print(f"[VERIFIED] {m['filename']} sha256={actual_sha}", flush=True)

    MANIFEST_PATH.write_text(
        json.dumps({"llamaCppTag": "b13043", "models": verified_models}, indent=2),
        encoding="utf-8",
    )
    print("SETUP COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
