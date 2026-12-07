# YouTube acquisition pipeline — correctness and throughput

Feature: replace the notebook prototype with a resumable, parallel acquisition +
embedding pipeline. Branch: none (repository is not a git repo). Delivery:
`ask-on-risk`. Test runner: `python -m unittest discover -s tests -p "test_*.py"`.

## Specs

- **S1 — Album enumeration must not use `get_artist_albums()`.**
  `ytmusicapi==1.12.4` raises `KeyError: 'musicCarouselShelfRenderer'` because the
  artist page returns a `musicShelfRenderer` ("Top songs") as section 0. Enumerate
  through the artist discography page (`MPAD<channelId>` + `params` from
  `get_artist()['albums']`), parse its `gridRenderer`, follow continuations.
  Acceptance: The Beatles returns 42 albums in one call series, cached; no
  per-album free-text search is required.

- **S2 — Album resolution must never fall back to the first search result.**
  Match Spotify album to YouTube album by normalized base title, release year and
  track count (`get_album().trackCount`). Return `exact`, `edition` or `unmatched`
  with the candidate evidence. Forbidden: `album_results[0]` fallback.
  Acceptance: The Beatles' "Abbey Road (Remastered 2009)" (17 tracks) resolves to
  "Abbey Road (2019 Mix)" (17), not "Abbey Road (Super Deluxe Edition)" (40+).

- **S3 — Edition mismatches are resolved track by track.**
  When no candidate has `|trackCount - total_tracks| <= 1`, fetch the Spotify
  tracklist and match Spotify tracks to YouTube album tracks by normalized title
  and duration. Download only the matched YouTube tracks; record `coverage` and
  `unmatched_tracks`. If coverage < 0.5 the album is `unmatched`.

- **S4 — Downloads run in parallel and store raw audio.**
  Album-level process workers plus track-level thread downloads. No MP3
  transcode: keep the yt-dlp container (webm/m4a) and decode it once with ffmpeg.
  Album paths use video ids, never track titles (a title hit
  `File name too long` before). Retries with backoff; a failed track does not
  kill the album.

- **S5 — One decode feeds both embedding passes.**
  Per track: ffmpeg pipe -> `float32` 16 kHz mono -> release checkpoint
  (`PartitionedCall:1`) -> style checkpoint (`PartitionedCall:1`) ->
  `genre_discogs400` head (`PartitionedCall:0`). `patchHopSize=128`
  (non-overlapping, whole track). `patchHopSize=0` is forbidden: on
  `essentia-tensorflow==2.1b6.dev1389` it drops every partial 64-patch batch,
  returns zero patches below ~131 s and only the first 131 s per batch above it.
  Persist per-track vectors (`release_vec`, `style_vec`, `track_scores`), not
  patch matrices. Album vector = mean of track vectors, L2-renormalized.
  Diversity = mean `1 - cos(track, album)`. Album 400 profile = mean track scores.

- **S6 — Throughput.** Measured defaults must beat the serial notebook path.
  Acceptance on this 12-vCPU WSL box: The Beatles' 19 filtered albums complete
  end to end (download + both passes + artifacts + audio deleted) with 4 album
  workers, and `report` shows embedded/attempted tracks and elapsed time.

- **S7 — Resume.** Completed albums are skipped by artifact presence; failed
  albums retry; audio is deleted only after the album reaches `done`; partial
  albums record the contributing track count. State is per album in SQLite plus
  on-disk artifacts.

- **S8 — CLI and credentials.** `resolve`, `run`, `assemble`, `report`, `bench`,
  `doctor`. Spotify credentials come from `SPOTIFY_CLIENT_ID` /
  `SPOTIFY_CLIENT_SECRET` (`.env` supported); no hardcoded secrets in the new
  code. All API responses that are expensive are cached.

- **S9 — Tests.** Pure matching/aggregation tests, ffmpeg decode test, state
  store test, and a gated network test that proves S2 on The Beatles.

## Tasks

| ID | Work | Specs | Route | Status |
|---|---|---|---|---|
| T1 | Feature doc, package skeleton, normalized-title matcher + unit tests | S2, S3, S9 | inline | done |
| T2 | YT Music discography client + Spotify client + catalog resolution with cache | S1, S2, S3, S8 | inline | done |
| T3 | Audio decode, embedders, aggregation, artifact/state store | S5, S7 | inline | done |
| T4 | Parallel worker + orchestrator + CLI (`resolve`/`run`/`report`) | S4, S6, S7 | inline | done |
| T5 | Assemble, bench, doctor, runbook, full Beatles end-to-end run | S6, S8 | inline | done |

## Log

- **L1 (user, verbatim):**
  "Bueno, te comento que estuve haciendo varias pruebas sobre el scraping de
  YouTube y la descarga de audios, además de la inferencia de los embeddings, y
  noté varios problemas. Uno, que la API de YouTube Music falla. Hay un error en
  la API que no me permite obtener los álbumes de los artistas, así que tuve que
  usar la API de Spotify para obtener el artista y luego todos sus álbumes. Luego
  de ahí tuve que obtener todos los álbumes desde YouTube y hacer ciertos filtros
  para encontrar el álbum específico y que no me traiga otro que no tiene nada que
  ver. También utilicé la librería para descargar los audios de YouTube y la
  realidad es que tarda bastante, aproximadamente un álbum lo suele descargar en
  un minuto, un minuto y diez segundos, dependiendo la cantidad de canciones.
  Incluso con varias mejoras que hice para que sea más eficiente. Pero la realidad
  es que si no incluimos un correcto pipeline paralelizado con cuatro, cinco o
  seis workers laburando al mismo tiempo y descargando las cosas en paralelo, esto
  va a tardar completo, todo el pipeline completo que pensamos, diez días por lo
  menos. Tarda mucho, también tarda mucho la búsqueda de YouTube, el hecho de
  buscar los álbumes, filtrarlos y demás, suele tardar 20 segundos más o menos,
  dependiendo la cantidad de álbumes que haya que buscar. Así que bueno, eso es un
  problema. Hay que ver de solucionar esos problemitas que te comenté.
  si es necesario, usa sub agentes para explorar codigo, y demas"

- **L2 (evidence, reproduction).** `get_artist_albums` fails with
  `KeyError: "Unable to find 'musicCarouselShelfRenderer'"` because the response's
  `sectionListRenderer.contents[0]` is the "Top songs" shelf. The `MPAD` discography
  page returns a `gridRenderer` with 42 Beatles albums in 0.22 s; `get_artist` took
  0.80 s. The notebook's `album_results[0]` fallback swapped Abbey Road Remastered
  for Super Deluxe (371 files / 494 MB downloaded) and hit `File name too long`.

- **L3 (benchmarks, this machine, WSL, 12 vCPU, 7 GB).** Raw remuxed audio:
  1.5 s/track; current MP3 transcode: 5.3 s/track. Opus→f32 pipe: ~1.3–2.6 s for
  4:18. Release inference 4:18 track: 7.7 s at `patchHopSize=62`, 2.2 s at
  `patchHopSize=0`; track-vector cosine between the two aggregations:
  0.9876–0.9975. Style pass ≈ 2.2 s; 400 head ≈ 0.07 s. Process scaling (release
  only) saturates near 2–4 workers: 14.7 → 25.0 → 26.5 → 27.3 tracks/min for
  1/2/4/6 processes. CPU is the wall; downloads are not.
  GPU present (GTX 1050 Ti) but unusable: missing `libcudart.so.11.0`,
  `libcublas.so.11`, `libcudnn.so.8`.

- **L4 (decisions).** Keep Spotify as catalog/metadata source. Enumerate YouTube
  via discography page. Use track-count/year matching; track-level selection on
  edition mismatch. Download container as-is; decode once. `patchHopSize=0` for
  both passes. Default 4 album workers, 4 track downloads per album. Do not add
  GPU libraries automatically; expose `doctor` + runbook instructions.

- **L5 (correction, 2026-12-03).** `patchHopSize=0` is unusable in
  `essentia-tensorflow==2.1b6.dev1389`: across 5–467 s probes it returns only
  complete 64-patch batches. A 258 s track produced 64 patches (first 131 s) and
  every track under ~131 s raised `cannot convert argument VECTOR_REAL to
  MATRIX_REAL`; 6 of 17 Abbey Road tracks failed this way. Explicit
  `patchHopSize=128` returns all patches for all durations (5 s → 2, 258 s →
  126, 467 s → 227), costs ~3.2 s per 4:18 track instead of ~8 s at hop 62, and
  track-vector cosine against hop 62 was 0.99917–0.99972 on real tracks. S5 and
  both embedding docs updated; existing `patch_hop=0` artifacts are invalidated
  by the per-track `patch_hop` stamp and recomputed on resume.
