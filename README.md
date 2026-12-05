# ai-music-suite

Private backup of Andrew's AI music tooling on the Mac: the AI Music
Generator app and the ACE-Step music-generator server.

## Layout

- `generator/` — the AI Music Generator (`~/ai-music-generator`):
  `app.py` (the generator service), album/video builders
  (`build_full_videos.py`, `build_before_after_albums.py`,
  `render_*.py`), `memory_guard.py`, `prepare_musicgen.py`,
  `launch.py`, helper scripts, and tests.
- `server/` — the music-generator server (`~/music-generator-server`):
  `server.py` (ACE-Step backend service, port 7860), the web UI in
  `public/`, and setup/install scripts.

## NOT in this repo (by design)

- **`.env` — EXCLUDED, contains a live Hugging Face token**
  (`HF_TOKEN`). The generator reads the token from the environment at
  runtime; the value is not stored in this repo. A **`.env.example`**
  is included in `generator/` documenting the expected variable with
  a dummy placeholder only (`HF_TOKEN=<your api key here>`).
- `venv/`, `__pycache__/`, `models/`, `outputs/`, `backups/`,
  `soundfonts/`, `logs/`, `scratch/` — environments, model weights,
  generated media, and runtime state; they live only on the Mac.
- `server/repos/ACE-Step-1.5/` — the upstream ACE-Step clone
  (third-party code, not Andrew's); only his wrapper/service code is
  backed up here.
- `server/public/saved/` and `saved_tracks.json` — generated tracks and
  runtime state.
- Icon images and `*.bak-*` / `*.backup` / `*.before-*` files — binary
  artifacts and dated backup copies.

## Audit note

All files were scanned for embedded credentials before pushing
(Dec 5, 2026). One secret was found: a Hugging Face token in the
generator's `.env` file — that file was excluded from this repo (the
code reads the token from the environment). No other literal passwords,
API keys, or tokens were found. The live folders on the Mac remain the
source of truth; this repo is a safety copy, not a deploy source.
