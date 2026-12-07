# music-map-vector

Turns a Spotify album catalog into audio embeddings that a two-dimensional album
map can be built from. Each album becomes a vector learned from its audio, so
albums that sound alike land near each other regardless of genre labels.

**This repository is the acquisition and embedding pipeline.** Clustering, PCA,
UMAP, and the web frontend are specified in [`docs/objective/`](docs/objective/)
but not implemented yet.

## Status

| Stage | Command | State |
| --- | --- | --- |
| Spotify catalog → YouTube Music album matching | `resolve` | Working |
| Parallel audio download + EffNet embeddings | `run` | Working |
| Flat matrices for the map (`data/assembled/`) | `assemble` | Working |
| Progress from `state.db` and artifacts | `report` | Working |
| Clustering, PCA, UMAP | — | Not implemented |
| Web frontend | — | Not implemented |

## Requirements

| Requirement | Notes |
| --- | --- |
| Linux or WSL | The committed `.venv` was built by `uv` inside WSL Ubuntu (CPython 3.12.3). It does not run from Windows PowerShell or Git Bash. |
| `ffmpeg` on `PATH` | Audio is decoded through ffmpeg, never Essentia's `MonoLoader` (`Unsupported codec`). |
| Spotify app credentials | Create an app at <https://developer.spotify.com/dashboard>. |
| ~39 MB of model checkpoints | Not versioned; `scripts/fetch_models.py` downloads them. |

## Quick start

Run every command from the repository root.

```bash
# 1. Environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Credentials
cp .env.example .env      # then fill in SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET

# 3. Model checkpoints into tests/models/ (~39 MB)
.venv/bin/python scripts/fetch_models.py

# 4. Verify ffmpeg, models, credentials and paths
.venv/bin/python -m musicmap doctor

# 5. Build the catalog, then download and embed
.venv/bin/python -m musicmap resolve "The Beatles" "Radiohead"
.venv/bin/python -m musicmap run --workers 4 --scratch-dir ~/.cache/musicmap
.venv/bin/python -m musicmap assemble
```

`doctor` prints one line per check and exits non-zero on any failure, so it is the
fastest way to learn what is missing.

Keep `--scratch-dir` on the Linux filesystem. Audio under `/mnt/c` or `/mnt/d`
goes through 9p and slows ffmpeg noticeably.

## Commands

| Command | What it does |
| --- | --- |
| `resolve ARTIST...` | Spotify artist → albums → YouTube Music match, writes `data/catalog.jsonl` |
| `run` | Downloads and embeds every unresolved album in the catalog |
| `assemble` | Builds the flat matrices the map will consume |
| `report [--json]` | Progress table from `state.db` and artifact presence |
| `bench --file PATH` or `--video-id ID` | Measures decode and both embedding passes on one track |
| `doctor` | Checks ffmpeg, models, credentials and paths |

Useful flags: `--limit N`, `--artist NAME`, `--album-id ID`, `--workers N`,
`--download-workers N`, `--keep-audio`, `--force`, `--refresh`, `--data-dir`,
`--scratch-dir`, `--log-level DEBUG`.

`run` is resumable and safe to interrupt: an album is done only when its
`album.json` says `status: done`, and per-track embeddings are reused when their
`patch_hop` stamp matches the current config.

## Where files go

| Path | Content |
| --- | --- |
| `data/catalog.jsonl` | Albums with match evidence, YouTube album, selected tracks |
| `data/cache/` | Raw YouTube Music artist and album API responses |
| `data/albums/<spotify-id>/album.json` | Album metadata, timings, `top_styles`, `diversity` |
| `data/albums/<spotify-id>/track_###.npz` | Per-track vectors and 400-class profile (resume unit) |
| `data/albums/<spotify-id>/album.npz` | Album vector, style vector, track matrices |
| `<scratch>/work/<spotify-id>/` | Downloaded audio, deleted when the album reaches `done` |
| `data/state.db` | Status, elapsed time, failures (reporting only; artifacts win) |
| `data/assembled/` | `album_*.npy`, `track_*.npy`, `albums.jsonl`, `tracks.jsonl`, `manifest.json` |

Everything under `data/` is runtime state and is not versioned.

## How it works

1. **Resolve.** Spotify supplies the discography and applies the edition filter
   (newest remaster per base title). YouTube Music supplies the audio source via
   the artist discography page. Results are `exact`, `edition`, or `unmatched`;
   there is no "first search result" fallback, and `unmatched` albums are never
   downloaded.
2. **Embed.** yt-dlp downloads the matched tracks, ffmpeg decodes each to
   `float32` 16 kHz mono, and both EffNet-Discogs checkpoints plus the
   400-class head run at `patchHopSize=128`. Track vector = mean of normalized
   patches, then L2. Album vector = mean of track vectors, then L2.
3. **Assemble.** Per-album artifacts collapse into flat `.npy` matrices and
   `.jsonl` sidecars for clustering and layout.

## Constraints that corrupt output silently

These are pinned to the versions in `requirements.txt`. Do not change them
casually.

| Trap | Why |
| --- | --- |
| `patchHopSize=0` | With `essentia-tensorflow==2.1b6.dev1389` it drops incomplete 64-patch batches: tracks under ~131 s produce nothing, longer tracks keep only their first ~131 s per batch. Keep `128`. |
| Essentia `MonoLoader` | Raises `Unsupported codec`. Decode with ffmpeg. |
| `ytmusicapi.get_artist_albums()` | Raises `KeyError: musicCarouselShelfRenderer`. Enumerate the `MPAD<channelId>` discography page instead. |
| Naming downloads by track title | Hits `File name too long`. Downloads are named by video id. |
| Trusting `state.db` for resume | The artifact tree is the source of truth; `state.db` is reporting only. |

## Tests

Stdlib `unittest`, offline, no TensorFlow, ~1 s:

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py"           # full suite
.venv/bin/python -m unittest discover -s tests -p "test_matching.py"    # one module
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -k <name> # one test
```

The ffmpeg decode test self-skips when `ffmpeg` is not on `PATH`.

## Documentation

| Start here | Why |
| --- | --- |
| [`docs/objective/09-decisions.md`](docs/objective/09-decisions.md) | What is settled and what is still open |
| [`docs/objective/01-pipeline.md`](docs/objective/01-pipeline.md) | Stage contracts end to end |
| [`docs/pipeline-runbook.md`](docs/pipeline-runbook.md) | File layout, resume semantics, matching rules, benchmarks, troubleshooting |
| [`docs/models/`](docs/models/) | EffNet output names and aggregation details |
| [`odd/tasks/youtube-pipeline-parallel.md`](odd/tasks/youtube-pipeline-parallel.md) | Specs and benchmark evidence for the implemented pipeline |

## Model attribution

The `.pb` checkpoints come from the Essentia / MTG Discogs-EffNet models and are
downloaded, not redistributed. Model license:
<https://essentia.upf.edu/models/LICENSE>.

The target application is non-commercial; audio acquisition and licensing
constraints are documented in
[`docs/objective/03-audio.md`](docs/objective/03-audio.md).
