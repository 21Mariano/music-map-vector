# Music Map — Project Objective

A web application that maps ~10,000 albums in two dimensions from Essentia audio embeddings, unsupervised clustering, and UMAP. An album's position comes from its audio, not from its genre labels.

**Status: methodological definition.** The core pipeline decisions are settled; the catalog source, identity thresholds, model comparisons, and frontend technology remain Open.

## Goal

Represent each album as a point in a 2D space learned from audio. Albums that sound similar should land near each other; albums that differ should land apart. The map is a discovery tool, not a genre browser: cluster structure and genre taxonomy are independent.

## Scope

| In scope | Out of scope |
|---|---|
| Building the album catalog and tracklists | Organizing the map by genre |
| Acquiring and processing audio | Manual feature engineering (tempo, loudness, MFCC) |
| Extracting embeddings and genre labels | Real-time audio processing in the browser |
| Clustering, PCA, UMAP | Using UMAP coordinates as the clustering input |
| Interactive web visualization | Treating clusters as genres |

## Success criteria

- ~10,000 albums with broad genre coverage and stratified quotas.
- Musically similar albums are near each other; dissimilar albums are far apart, confirmed by inspection.
- The map supports pan, zoom, album selection, covers, genre/subgenre filters, cluster highlighting, and zoom-dependent granularity.
- Clusters are musically coherent and can be described by their dominant styles without collapsing into the taxonomy.
- The pipeline is validated at 200, 500, and 1,000 albums before the 10,000-album run.

## Status snapshot

| Area | Status | Where |
|---|---|---|
| Audio source | YouTube downloads, decided | `03-audio.md` |
| Metadata API | Open — source not named | `02-dataset.md`, `09-decisions.md` |
| Map embeddings | Release EffNet 1280-d in use; release vs style Open | `04-embeddings.md` |
| Album vector | Mean of track vectors, renormalized; std rejected | `04-embeddings.md` |
| Genre labels | Discogs-400 head on style embeddings; thresholds and aggregation Open | `05-genre-labels.md` |
| Clustering | On the embedding space; algorithm and PCA size Open | `06-clustering.md` |
| 2D layout | UMAP only; parameters Open | `06-clustering.md` |
| Frontend | Features defined; technology Open | `07-visualization-app.md` |
| Licensing | Non-commercial constraints; legal review Open | `03-audio.md`, `09-decisions.md` |

## Doc map

| File | Contents |
|---|---|
| `source-brief.md` | The owner's brief, verbatim in Spanish. Frozen baseline; do not edit. |
| `01-pipeline.md` | End-to-end stages, artifact contracts, and per-stage status. |
| `02-dataset.md` | Catalog source, stratified sampling, deduplication, taxonomy. |
| `03-audio.md` | Acquisition, identity verification, licensing, streaming ingest. |
| `04-embeddings.md` | Patch → track → album aggregation, diversity descriptor, alternatives. |
| `05-genre-labels.md` | Discogs-400 classifier, thresholds, album-level label aggregation. |
| `06-clustering.md` | Matrix assembly, PCA, algorithms, evaluation, cluster interpretation, UMAP. |
| `07-visualization-app.md` | Frontend features, technology options, data contract. |
| `08-roadmap.md` | Incremental milestones and exit criteria. |
| `09-decisions.md` | Settled decisions, brief amendments, open questions, provenance. |

## How to read this folder

1. `09-decisions.md` — current state: what is settled and what is not.
2. `01-pipeline.md` — how the stages connect.
3. The stage doc for the area you are working on.
4. `source-brief.md` — only when you need the owner's original wording.

## Conventions

- Docs are in English; the source brief stays in Spanish verbatim.
- Status labels: **Settled**, **Partially decided**, **Open**.
- Every settled decision and open question lives in `09-decisions.md` with provenance.
- Model internals are not duplicated here; see the model notes in `docs/` (`discogs-effnet-embeddings.md`, `discogs-400-classifier.md`).

## Next step

Resolve O1 (catalog and metadata API) and run the 200-album pilot. See `08-roadmap.md` and `09-decisions.md`.
