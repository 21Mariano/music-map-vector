# Acquisition pipeline runbook

`musicmap` replaces the prototype notebooks in `tests/pipeline_test.ipynb` and
`tests/music-embedding.ipynb`. It resolves a Spotify catalog to YouTube Music,
downloads raw audio in parallel, runs both Effnet-Discogs checkpoints plus the
400-class head, and writes per-album and flat artifacts.

Run every command from the repository root with the project venv
(`.venv/bin/python`), on WSL/Linux:

```bash
python -m musicmap --help
python -m musicmap doctor
```

## Credentials

Spotify client-credentials are read from the environment or a `.env` file in the
repository root:

```bash
SPOTIFY_CLIENT_ID=...
SPOTIFY_CLIENT_SECRET=...
# optional
YTMUSIC_AUTH=/path/to/oauth.json      # ytmusicapi browser auth
YTDLP_COOKIES=/path/to/cookies.txt    # age/region restricted videos
```

The credentials hardcoded in `tests/pipeline_test.ipynb` are exposed in the
repository history: rotate them in the Spotify dashboard and put the new pair in
`.env`. `.env` must stay untracked.

## Commands

```bash
# 1. Catalog: Spotify artist -> albums -> YouTube Music match + track list
python -m musicmap resolve "The Beatles" "Radiohead"

# 2. Download + embed. Resume is automatic; audio defaults under <data>/work
python -m musicmap run --workers 4 --scratch-dir ~/.cache/musicmap

# 3. Flat matrices for the map: data/assembled/*.npy + *.jsonl
python -m musicmap assemble

# 4. Progress table from state.db and artifact presence
python -m musicmap report

# 5. Single-track timing (download once, then measure decode + both passes)
python -m musicmap bench --video-id dQw4w9WgXcQ --runs 3
```

Useful flags: `--limit N`, `--artist NAME`, `--album-id ID`, `--keep-audio`,
`--force`, `--refresh`, `--data-dir`, `--scratch-dir`, `--log-level DEBUG`.

## Where files go

| Path | Content |
|---|---|
| `data/catalog.jsonl` | Albums with match evidence, YouTube album, selected tracks |
| `data/cache/` | Raw YouTube Music artist/album API responses |
| `data/albums/<spotify-id>/album.json` | Album metadata, per-track timings, `top_styles`, `diversity` |
| `data/albums/<spotify-id>/track_###.npz` | Per-track vectors and 400-class profile (resume unit) |
| `data/albums/<spotify-id>/album.npz` | Album vector, style vector, track matrices |
| `<scratch>/work/<spotify-id>/` | Downloaded raw audio, deleted when the album reaches `done` |
| `data/state.db` | Status, elapsed time, failures (reporting only; artifacts win) |
| `data/assembled/` | `album_*.npy`, `track_*.npy`, `albums.jsonl`, `tracks.jsonl`, `manifest.json` |

On WSL, keep `--scratch-dir` on the Linux filesystem (`~/.cache/...`). Audio on
`/mnt/c` or `/mnt/d` goes through 9p and slows ffmpeg noticeably.
`doctor` warns when the scratch path is a mounted Windows drive.

## Resume and failure semantics

- The source of truth is the artifact tree, not SQLite. An album is skipped only
  when `album.json` says `status: done`; a `partial` album is retried and only
  the missing tracks are downloaded/embedded.
- Per-track `.npz` files are reused when their stamped `patch_hop` matches the
  current config, so a crashed album does not redo finished tracks.
- Audio is deleted only after `status: done`, unless `--keep-audio`.
- A failed track does not kill the album: it is recorded in `failures`, the
  album stays `partial`, and the next `run` retries it.
- `--force` re-downloads and re-embeds the album.

## Matching rules

- Spotify is the album source (`artist_albums`, `limit=10` pages) and applies
  the original edition filter (newest remaster per base title, else plain title).
- YouTube albums come from the artist discography page
  (`MPAD<channelId>` browse), because `ytmusicapi==1.12.4::get_artist_albums`
  raises `KeyError: musicCarouselShelfRenderer` when the artist page starts with
  a "Top songs" shelf.
- `exact`: normalized base title matches and `|YouTube trackCount - Spotify
  total_tracks| <= 1`. `edition`: track-level title+duration match with at least
  50% coverage; only matched tracks are downloaded. `unmatched`: nothing is
  downloaded. There is no "first search result" fallback.
- Abbey Road (Remastered 2009, 17 tracks) resolves to Abbey Road (2019 Mix, 17),
  not the Super Deluxe edition. Sgt. Pepper's Deluxe Edition contributes only
  its 13 core tracks, not the outtakes.

## Embedding settings

- `patchHopSize=128` (2.048 s, non-overlapping) for both checkpoints.
  Do **not** use `0` with `essentia-tensorflow==2.1b6.dev1389`: it silently
  returns only complete 64-patch batches, so tracks shorter than ~131 s produce
  no embeddings and longer tracks keep only their first 131 s per batch.
- Patch-normalize -> mean -> L2 for the track vector; mean of track vectors ->
  L2 for the album vector. Album profile = mean of track 400-class scores.
- Decoding is one ffmpeg pipe per track to `float32` 16 kHz mono; the downloaded
  container (webm/m4a) is never re-encoded to MP3.

## Throughput and workers

Measured on a 12-vCPU WSL box (CPU-only):

- Raw download: ~1.5 s/track. The MP3 transcode in the old prototype cost
  ~5.3 s/track, which is why it was removed.
- Embedding: ~4.4 s/track at hop 62 on a 4:18 track; hop 128 is ~2.5x faster
  (~3.2 s release + ~3.2 s style + decode). Essentia/TF already uses several
  cores per process, so album-process scaling saturates around 2–4 workers.
- Default: 4 album workers x 4 download threads. Six workers give marginal
  gains; lowering to 2–3 helps only if the machine is shared.

A GPU (GTX 1050 Ti) is visible to TensorFlow but unusable in this environment:
`libcudart.so.11.0`, `libcublas.so.11` and `libcudnn.so.8` are missing. `doctor`
does not fail on this; installing the CUDA runtime is optional future work and
does not change the pipeline code.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `KeyError: musicCarouselShelfRenderer` | `get_artist_albums` bug; the client already uses the discography page |
| `File name too long` | track titles in paths; downloads are named by video id |
| `cannot convert argument VECTOR_REAL to MATRIX_REAL` | `patchHopSize=0` truncation; use 128 |
| `MonoLoader: Unsupported codec` | never decode with Essentia; the pipeline decodes with ffmpeg |
| Album `unmatched` | edition has <50% track coverage; inspect `candidates` in `catalog.jsonl` |
| No audio after `done` | expected: audio is deleted on completion |
| TF GPU warnings | harmless on CPU; see the GPU note above |
