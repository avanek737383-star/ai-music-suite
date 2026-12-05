"""Download a complete, pinned MusicGen Stereo model for offline app use."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

REVISION = "3a110c0092820d470372c880c5ea06ce21a78ddd"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "musicgen-stereo-small"
FILES = ["config.json", "generation_config.json", "model.safetensors",
         "preprocessor_config.json", "special_tokens_map.json", "spiece.model",
         "tokenizer.json", "tokenizer_config.json"]


def download(filename):
    target = MODEL_DIR / filename
    if target.exists():
        return
    partial = target.with_name(target.name + ".download")
    print(f"Downloading {filename}…", flush=True)
    subprocess.run([
        "curl", "--fail", "--location", "--retry", "3",
        "--connect-timeout", "20", "--max-time", "3600",
        "--speed-limit", "1024", "--speed-time", "30", "--retry-all-errors",
        "--continue-at", "-", "--silent", "--show-error",
        f"https://huggingface.co/facebook/musicgen-stereo-small/resolve/{REVISION}/{filename}",
        "--output", str(partial),
    ], check=True)
    partial.replace(target)
    print(f"Ready: {filename} ({target.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, FILES))
    (MODEL_DIR / ".ready").write_text(REVISION + "\n")
    print(f"MusicGen Stereo ready at {MODEL_DIR}", flush=True)
