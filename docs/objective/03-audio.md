# Audio — Acquisition, Identity, Ingest

How the pipeline gets audio for ~10,000 albums, verifies each download is the right recording, and processes it without storing the catalog on disk.

**Status: Partially decided.** Audio source decided (YouTube). Metadata API,
identity thresholds, partial-album policy, and legal review are Open.

---

## Decision

| Question | Decision |
|---|---|
| Where does audio come from? | YouTube downloads, one per track |
| Where does album/track metadata come from? | A separate metadata API — not YouTube |
| Which metadata API? | **Open** (brief §3 candidates: MusicBrainz, Discogs, Spotify) |
| Is audio retained? | No — deleted once the album is embedded and classified |
| What is stored? | Vectors, labels, coordinates, metadata; never audio |

Metadata resolution and audio acquisition are two separate problems (brief §4).
YouTube supplies audio only. The metadata API supplies the catalog, tracklists,
and track durations used to verify each download. Resolving one does not resolve
the other.

## Evidence

Measured on this repository's audio with the release checkpoint, per-patch L2
normalization, and cosine similarity (`tests/compare_embeddings.py`):

| Comparison | Cosine | Reading |
|---|---:|---|
| YouTube-transcoded vs non-YouTube mp3, same song | 0.9986 | Transcoding moves the vector by ~0.001 |
| Same recording, two copies | 0.9997 | Noise floor of the comparison |
| Distinct songs | 0.40–0.70 | Song identity dominates the distance |

- Script: `tests/compare_embeddings.py`
- YouTube pair: `tests/music/comparisons/inmigrant-song-yt.mp3` and
  `tests/music/comparisons/inmigrant-song-no-yt.mp3`

The script scans `tests/music/comparisons/`, groups files by base name (for
example `inmigrant-song-yt.mp3` and `inmigrant-song-no-yt.mp3`), prints one
`full`/`head` cosine per pair and writes
`tests/music/comparisons-results/comparisons.csv` with one row per file.

**Interpretation:** YouTube's lossy transcode is not a signal-quality problem. The
gap between 0.9986 and 0.9997 is more than two orders of magnitude smaller than
the gap to a different song. The real risk is **content identity**: the download
may be a different video, version, or edit than the track the metadata describes.

## Content identity

Wrong-video risk is the dominant audio risk, and it is not detectable from the
embedding alone — a cover, a live take, or a sped-up upload is a coherent audio
signal that embeds cleanly.

Two checks are planned per track:

| Check | Signal | Threshold |
|---|---|---|
| Duration match | Downloaded duration vs metadata API track duration | **Open** (tolerance) |
| Preview embedding | Cosine between the downloaded track vector and the vector of the track's Spotify 30 s preview | **Open** |

The acceptance rule — both must pass, either may pass, or a weighted score — is
**Open**. The preview check is coarse: 30 s covers one section of the track, and
the preview may be a different master or edit. It is an identity check only. The
catalog vector is always computed from the full downloaded track, never from the
preview.

## Licensing

Constraints, not legal advice:

| Item | Constraint |
|---|---|
| YouTube audio | Not licensed for redistribution. Downloading and processing it is a legal question for the owner to review. |
| Spotify previews | Verification only — not redistributed and not embedded into the catalog. |
| Essentia models | The Discogs-400 head is CC BY-NC-SA 4.0: attribution, share-alike, non-commercial. Verify the same for each embedding checkpoint. Commercial use needs a separate MTG license. |

The pipeline does not redistribute audio: files are deleted after processing and
only derived outputs are stored. Model use is non-commercial unless a commercial
license is obtained. Legal review of both points is **Open**.

## Ingest strategy

Stream one album at a time:

```text
for each album:
  download tracks → embed (release) → classify (style + 400 head) → delete audio
```

Holding ~10,000 albums of full-length audio would need roughly 1 TB. The pipeline
only needs each album's vectors and labels, so disk usage stays bounded by the
albums in flight instead of the catalog size.

Per-album state machine:

| State | Work | On success | On error |
|---|---|---|---|
| `pending` | queued | `downloading` | — |
| `downloading` | fetch audio, run identity checks | `embedding` | `failed` |
| `embedding` | release embeddings, patch → track → album | `classifying` | `failed` |
| `classifying` | style embeddings + 400 scores | `done` | `failed` |
| `done` | vectors and labels persisted, audio deleted | — | — |
| `failed` | error and reason recorded | — | requeue → `pending` |

- The state is the unit of resume: a restart skips `done` albums and retries
  `failed` ones.
- Audio is deleted only when the album reaches `done`, so a failure in
  `embedding` or `classifying` can retry without downloading again.
- State is per album, so albums can be processed in parallel without shared
  mutable state: each worker owns one album row.
- Two model passes run per track: the release checkpoint for the map vector
  (`./04-embeddings.md`) and the style checkpoint for the genre head
  (`./05-genre-labels.md`). The head cannot consume release embeddings
  (`../discogs-400-classifier.md` §2.3).

## Failure modes

| Failure | Effect | Handling |
|---|---|---|
| Video unavailable, geo-blocked, or age-restricted | Track missing | Album marked `failed` with the reason; retry or drop is **Open** |
| Partial tracklist | Album vector over fewer tracks | Record the contributing track count; policy **Open** |
| Duration mismatch | Possible wrong version | Identity check fails → `failed`; thresholds **Open** |
| Duplicate uploads | Same album processed twice | Catalog-level dedupe by release ID; duplicate detection **Open** |
| Decode or model error | Track or album aborted | `failed` with the error; per-album retry |

Recovery is always the per-album state: a failure costs the album in flight, and
completed albums are never reprocessed.

## Open questions

- Which metadata API, and whether it needs a second source for durations.
- Duration tolerance and preview-cosine threshold, plus the acceptance rule when
  the two checks disagree.
- Policy for albums with missing tracks: embed over the surviving tracks, or
  hold the album back.
- Duplicate-upload detection beyond catalog release IDs.
- Legal review of YouTube sourcing and of non-commercial model use.

Full list: `./09-decisions.md`.
