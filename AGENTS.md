# AGENTS.md

## What this is

- `musicmap/` is a Python acquisition + embedding pipeline: Spotify catalog -> YouTube Music resolution -> yt-dlp audio -> Essentia/TensorFlow embeddings -> per-album and flat artifacts.
- `docs/objective/` is the product spec for the full album map. Clustering, PCA, UMAP, and the frontend are **not implemented yet**; do not assume code exists for those stages.
- No `pyproject.toml` or `setup.py`. Run the package from the repo root without installing. `README.md` is the project entry point; keep its commands in sync with `musicmap/cli.py`.
- Git repository, default branch `main`. Conventional Commits only, no AI attribution trailers.
- Secrets live in a gitignored root `.env` (template: `.env.example`). Never commit `.env`, `.cache`, `tests/.cache`, or `tests/oauth.json`.

## Run everything inside WSL

- `.venv/` was created by uv inside WSL Ubuntu (`bin/`, CPython 3.12.3, `home=/usr/bin`). It does **not** run from Windows PowerShell or Git Bash; there is no `Scripts/python.exe`.
- Use WSL directly or from Windows:
  `wsl -d Ubuntu -- bash -lc 'cd /mnt/d/Mariano/Code/python-data-science/music-map-vector && .venv/bin/python -m musicmap doctor'`
- In WSL keep `--scratch-dir` on the Linux filesystem (`~/.cache/musicmap`). `/mnt/d` uses 9p and slows ffmpeg noticeably.

## Commands

Run from the repo root with the WSL venv:

```bash
cp .env.example .env                      # then fill in the Spotify credentials
.venv/bin/python scripts/fetch_models.py  # downloads the .pb checkpoints (~39 MB, not versioned)
.venv/bin/python -m musicmap --help
.venv/bin/python -m musicmap doctor
.venv/bin/python -m musicmap resolve "The Beatles"   # writes data/catalog.jsonl
.venv/bin/python -m musicmap run --workers 4 --scratch-dir ~/.cache/musicmap
.venv/bin/python -m musicmap assemble                 # writes data/assembled/
.venv/bin/python -m musicmap report [--json]
.venv/bin/python -m musicmap bench --video-id <id> --runs 3
```

- Pipeline order is `resolve` -> `run` -> `assemble`: `run` needs `catalog.jsonl`, `assemble` needs album artifacts.
- `data/` is runtime state/artifacts, not fixtures.

## Tests

- Runner is stdlib `unittest`; there is no pytest/tox/CI config.
- Full suite: 32 tests, ~1 s, offline, no TensorFlow.
- The ffmpeg decode test self-skips when `ffmpeg` is not on PATH.
- `tests/models/` (the three `.pb` checkpoints) and `tests/metadata.json` are the default asset locations configured in `musicmap/config.py`. Do not delete, move, or "clean" them. The `.pb` files are not versioned; `python scripts/fetch_models.py` restores them after a clone.
- `tests/music/` and `tests/compare_embeddings.py` are manual experiments, not discovered tests.
- `tests/pipeline_test.ipynb` and `tests/music-embedding.ipynb` are legacy prototypes replaced by `musicmap/`; do not extend them.

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py"           # full suite
.venv/bin/python -m unittest discover -s tests -p "test_matching.py"    # one module
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -k <name> # one test
```

## Constraints that silently corrupt output

- Decode with ffmpeg to `float32` 16 kHz mono (`musicmap/audio.py`). Never use Essentia `MonoLoader` ("Unsupported codec").
- Keep `patchHopSize=128` in `musicmap/embed.py`. With `essentia-tensorflow==2.1b6.dev1389`, `0` silently drops incomplete 64-patch batches: tracks under ~131 s produce no patches, and longer tracks keep only the first ~131 s per batch.
- `ytmusicapi==1.12.4`'s `get_artist_albums()` raises `KeyError: musicCarouselShelfRenderer`; enumerate through the `MPAD<channelId>` discography page (`musicmap/ytmusic.py`).
- Album matching never falls back to the first search result: results are `exact`, `edition`, or `unmatched`. Edition matching is track-level title+duration and becomes `unmatched` below 50% coverage.
- Resume source of truth is the artifact tree, not `state.db`. An album is done only when `album.json` says `status: done`; per-track `.npz` files are reused only when their `patch_hop` stamp matches. Audio is deleted after `done` unless `--keep-audio`.
- Downloads are named by video id, never by track title (titles hit `File name too long`).
- Keep the `requirements.txt` pins (Essentia 2.1b6.dev1389, ytmusicapi 1.12.4, yt-dlp). The quirks above are tied to those versions; do not bump casually. `essentia-tensorflow` bundles its own TensorFlow runtime; the Python `tensorflow` package is unused and its 2.12 pin has no wheels for Python 3.12, so it is intentionally not listed.

## Credentials and secrets

- `SPOTIFY_CLIENT_ID` / `SPOTIFY_CLIENT_SECRET` come from the environment or a root `.env` (auto-loaded). Optional: `YTMUSIC_AUTH` (ytmusicapi oauth), `YTDLP_COOKIES`.
- The root `.cache` file contains a Spotify access token: treat it as a secret and never print, copy, or commit it.
- `tests/pipeline_test.ipynb` and `tests/spotify-test.ipynb` now read the credentials from `.env` via `os.getenv`. Credentials previously hardcoded there were exposed; the runbook still requires rotating them in the Spotify dashboard. If you rotate, update `.env` only.

## Read before changing pipeline behavior

- `docs/pipeline-runbook.md`: file layout, resume semantics, matching rules, benchmarks, troubleshooting table.
- `docs/objective/09-decisions.md`, then `01-pipeline.md`: settled vs Open decisions and stage contracts. `source-brief.md` is the frozen Spanish brief; never edit it.
- `odd/tasks/youtube-pipeline-parallel.md`: S1-S9 specs, decisions, and benchmark evidence for the implemented pipeline.
- `docs/discogs-effnet-embeddings.md` and `docs/discogs-400-classifier.md`: model output names and aggregation details.
- Repo docs are in English; only `docs/objective/source-brief.md` stays in Spanish.
