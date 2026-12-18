# Pipeline — End-to-End Stages

How one catalog entry becomes a point on the map: the 16 stages, the artifact each
one persists, and how settled each stage is.
Status: **Partially decided** — audio acquisition, both embedding passes, and album
vectors are decided; catalog source, PCA, clustering, UMAP parameters, and storage
format are Open. Canonical decisions live in [`./09-decisions.md`](./09-decisions.md).

## At a glance

```text
 catalog + metadata                  (source Open)
        │
        ▼
 album resolution ──► tracklist resolution
        │
        ▼
 audio acquisition                   (YouTube; one album at a time)
        │
        ├──► release pass ──► per-track release embeddings ──► album vector
        │                                                     (mean, renormalized)
        │
        └──► style pass ────► per-track style embeddings
                              └──► 400-class scores ──► album labels
        │
        ▼
 preprocessing (matrix, missing values) ──► PCA (optional)
        │
        ├──► clustering ──► cluster assignments ──► cluster profiles
        │
        └──► UMAP 2D ──► coordinates
        │
        ▼
 persisted artifacts ──► frontend
```

Both passes run per album; audio is deleted once the passes finish. Album vectors
and album labels are joined by album id before persistence.

## Stages

| # | Stage | Input | Output | Persisted artifact | Status | Details |
|---:|---|---|---|---|---|---|
| 1 | Catalog sampling | Brief §2 quotas, catalog source | Album candidates with artist and genre tags | Catalog snapshot | Open | ~10,000 albums, stratified; source undecided ([dataset](./02-dataset.md)). |
| 2 | Entity resolution | Candidates | One row per album entity | Album table | Partially decided | Dedupe unit follows the catalog source (Release Group on MusicBrainz, Master on Discogs); edition/reissue policy Open. |
| 3 | Tracklist resolution | Album ids | Ordered tracks with title, duration, position | Track table | Open | Metadata API not yet named. |
| 4 | Audio acquisition | Tracklist | One audio file per track (transient) | None — deleted when the album completes | Partially decided | YouTube downloads; licensing and legal basis Open. |
| 5 | Audio validation | Audio + expected track | Accept/reject per track | Fields in the per-album state record | Partially decided | Duration match plus Spotify 30 s preview embedding; tolerances Open. |
| 6 | Release embedding pass | Audio | Per-patch `[n, 1280]` → one 1280-d track vector | Track embedding matrix (map) | Partially decided | Release checkpoint; per-patch L2, mean, renormalize ([notes](../discogs-effnet-embeddings.md)). Release-vs-style comparison Open. |
| 7 | Style embedding + 400 scoring | Audio | Per-track style embedding + per-patch `[n, 400]` scores | Per-track genre scores | Decided | Style checkpoint feeding the Discogs-400 head; per-patch sigmoid ([notes](../discogs-400-classifier.md)). |
| 8 | Album vector | Track embeddings | 1280-d album vector + diversity scalar | Album vector | Decided | Mean of track vectors, renormalized; diversity is mean distance to centroid; no std concatenation. |
| 9 | Album label aggregation | Per-track 400 scores | Album labels | Album labels | Partially decided | Patches → track → album; top-k / relative thresholds, never a universal 0.5; exact rule Open. |
| 10 | Preprocessing | Album vectors | Clean matrix ready for PCA | Embedding matrix | Partially decided | Vectors arrive L2-normalized; matrix assembly, missing-value and outlier policy Open. |
| 11 | PCA | Embedding matrix | Reduced matrix + explained variance | PCA artifact | Open | Whether to apply it, and how many components (64–512 in the brief), Open. |
| 12 | Clustering | Embedding space (optionally after PCA) | Cluster assignment | Cluster assignment | Open | Algorithm and k Open; UMAP is never an input. |
| 13 | Cluster interpretation | Clusters + album labels | Dominant styles/genres, representative albums | Cluster profile | Open | Brief §10 method; no selection rule chosen. |
| 14 | UMAP 2D | Embedding space | `[N, 2]` coordinates | 2D coordinates | Partially decided | Visualization only; parameters Open. |
| 15 | Persistence | All artifacts | Structured store | Dataset files or database | Partially decided | Artifact list defined below; schema and format Open. |
| 16 | Frontend | Persisted artifacts | Interactive map | Web application | Partially decided | Consumes precomputed results only; deck.gl is the leading candidate; tech Open ([frontend](./07-visualization-app.md)). |

The brief (§13) lists clustering before genre classification. Labels are computed
before cluster interpretation here because interpretation consumes them; the stage
set is the same 16. The incremental roadmap still validates clustering (M3) before
the classifier (M4), so dominant-style cluster profiles are completed at M4.

## Stage contracts

Artifact shapes below name fields, not a final schema. Every schema is Open until
[`./09-decisions.md`](./09-decisions.md) records one.

### Per-album state record

- Keyed by album entity id (release group or master, depending on the catalog source).
- Holds the current stage, per-stage status, attempt count, last error, and
  start/finish timestamps.
- Exists so an interrupted ingest resumes and so albums process in parallel; the
  album is the unit of work.
- Schema Open.

### Track embedding matrix

- One row per track, 1280-d, release-checkpoint space, keyed by album id and
  track position.
- Kept after album aggregation so album vectors can be rebuilt and outliers
  audited.
- Storage format Open.

### Album vector

- 1280-d mean of its track vectors, L2-renormalized.
- Diversity descriptor: mean distance from track vectors to their centroid. A
  scalar stored beside the vector, not concatenated into it.
- No per-dimension standard deviation in the similarity vector: 1280 dimensions
  from ~10 tracks are too noisy and would dominate cosine.

### Per-track genre scores

- 400-d mean over patches; class order comes from the model metadata.
- Sigmoid activations, not calibrated probabilities; rows do not sum to 1.
- Top-k kept alongside the full vector for display.

### Album labels

- Aggregated from track scores into top-k styles and parent genres.
- Thresholds are relative and per class or per album; the exact rule is Open.
- Independent of cluster id: labels describe style, clusters describe geometry.

### Cluster assignment

- Album id → cluster id, plus a noise label for density-based algorithms and a
  membership score when the algorithm provides one.
- Never written back as a genre.

### 2D coordinates

- Album id → x, y from UMAP.
- Used for drawing only; distances on the map are not the embedding distances.

### Frontend payload

- Per album: coordinates, artist, title, cover reference, labels, cluster id, and
  optionally the diversity descriptor.
- Read-only and fully precomputed; the browser runs no model and no clustering.
- Schema Open.

## Cross-cutting constraints

### Two checkpoints per track

The map and the labels come from different spaces. Geometry uses
`discogs_release_embeddings-effnet-bs64-1.pb`; labels use
`discogs-effnet-bs64-1.pb` plus the `genre_discogs400` head. The head accepts
1280-d vectors of the wrong space without error and collapses the scores, so the
two passes must stay separate ([classifier notes](../discogs-400-classifier.md)).

### Streaming ingest

Process one album at a time: download → embed → classify → delete audio. Keeping
the full corpus would need roughly 1 TB; streaming avoids it. Per-album state makes
the ingest resumable and lets several albums run in parallel.

### Audio identity risk

YouTube is the audio source, and the measured degradation is small:

| Comparison | Cosine |
|---|---:|
| YouTube-transcoded vs non-YouTube mp3, same song | 0.9986 |
| Same recording | 0.9997 |
| Distinct songs | 0.40–0.70 |

The risk is therefore content identity — the wrong video, a live take, a remix, a
different edit — not signal quality. Mitigation: duration match plus an embedding
comparison against the Spotify 30 s preview. Evidence: `tests/compare_embeddings.py`.

### WSL execution

Windows Python has no `essentia`; the checked-in `.venv` is a Linux venv. Run
scripts through WSL, from `tests/`, because model paths are relative:

```bash
wsl -e bash -lc "cd /mnt/d/Mariano/Code/python-data-science/music-map-vector/tests && ../.venv/bin/python <script>"
```

### Model licenses

The Discogs-400 head is CC BY-NC-SA 4.0: non-commercial, attribution,
share-alike. Verify the same for every checkpoint before redistributing weights or
building a commercial service.

### Clusters are not genres

The cluster structure and the genre taxonomy stay independent. A cluster may mix
several related styles, and one style may span several clusters; the UI must not
present a cluster as a genre.

## Open questions

- Catalog source, sampling frame, and the unnamed metadata API ([dataset](./02-dataset.md)).
- Audio licensing and legal basis for YouTube downloads.
- Release vs style checkpoint comparison for the map.
- Whether Discogs-MAEST variants are compared against EffNet (brief §5).
- Album label aggregation rule and thresholds.
- Whether PCA is applied, and how many components.
- Clustering algorithm and k.
- UMAP parameters.
- Storage format and artifact schemas.
- Frontend technology.

All of them are tracked in [`./09-decisions.md`](./09-decisions.md).
