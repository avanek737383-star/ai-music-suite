#!/usr/bin/env python3
"""AI Music Generator stats collector.
Prints: <track_count> <total_seconds> <source label>
Primary source: Google Drive archive "06. Music Auditing/AI Generated".
Fallback: local outputs/ — unique song stems, longest file per stem."""
import os
import subprocess
import sys

gd_dir, local_dir, ffprobe = sys.argv[1], sys.argv[2], sys.argv[3]
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}


def duration(path):
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def audio_files(folder):
    try:
        return [os.path.join(folder, n) for n in sorted(os.listdir(folder))
                if os.path.splitext(n)[1].lower() in AUDIO_EXTS and not n.startswith(".")]
    except Exception:
        return []


count = 0
total = 0.0
source = ""
gd_files = audio_files(gd_dir) if os.path.isdir(gd_dir) else []
if gd_files:
    count = len(gd_files)
    total = sum(duration(p) for p in gd_files)
    source = "Google Drive archive"
else:
    stems = {}
    for p in audio_files(local_dir):
        stem = os.path.splitext(os.path.basename(p))[0]
        for suffix in ("_mastered", "_raw"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        stems[stem] = max(stems.get(stem, 0.0), duration(p))
    count = len(stems)
    total = sum(stems.values())
    source = "local outputs - Drive unreachable"

print(f"{count} {total:.1f} {source}")
