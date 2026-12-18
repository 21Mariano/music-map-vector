# Decision Log

Living document: every settled decision and every open question for the project lives here.
Amendments to the brief are recorded in "Brief items amended"; the brief itself stays frozen in `source-brief.md`.

## How to read this log

| Status | Meaning |
|---|---|
| Settled | Decided, with evidence or an explicit owner decision. |
| Partially decided | Direction chosen; parameters or a sub-decision remain open. |
| Open | No decision yet. |

Provenance tags: `Brief §N` (source brief section), `Memory 2026-12-01` (design conversation persisted in Engram), `Experiment` (measured in this repository), `Doc` (existing model notes in `docs/`).

## Settled decisions

| ID | Decision | Evidence / rationale | Provenance |
|---|---|---|---|
| D1 | Target dataset of ~10,000 albums with broad genre coverage. | Project scope. | Brief §2, §15 |
| D2 | Audio acquisition uses YouTube downloads; album and track metadata come from a separate metadata API. | The metadata API is not named yet, so only the acquisition mechanism is settled. | Memory 2026-12-01 |
| D3 | YouTube transcoding does not bias the embedding space. | Cosine 0.9986 between YouTube and non-YouTube mp3 of the same song, vs 0.9997 for the same recording, vs 0.40–0.70 between distinct songs. The actual files are `tests/music/comparisons/inmigrant-song-yt.mp3` and `inmigrant-song-no-yt.mp3`; the script scans that directory, groups files by base name and writes `tests/music/comparisons-results/comparisons.csv`. | Experiment: `tests/compare_embeddings.py`, `tests/music/comparisons/` |
| D4 | Ingest streams one album at a time: download → embed → classify → delete audio, with per-album state for resume and parallelism. | Avoids storing ~1 TB of audio and makes failures resumable. | Memory 2026-12-01 |
| D5 | Map embeddings use the Essentia Discogs-EffNet release checkpoint, 1280-d, cosine similarity, with each patch L2-normalized before averaging. | Release-level training objective matches album-level similarity. Current choice; O2 may revise it. | Memory 2026-12-01; Doc: `discogs-effnet-embeddings.md` |
| D6 | Album vector = mean of per-track vectors (one vote per track), then renormalized. | Robust when track lengths vary; the duration-weighted alternative (mean of all patches) is a variant, not the default. | Memory 2026-12-01; Doc §6.2 |
| D7 | Per-dimension standard deviation is not concatenated to the album vector. Diversity is a scalar: mean distance to the album centroid. | A 1280-d std with ~10 tracks is noise and would dominate cosine. | Memory 2026-12-01; Doc §6.3 |
| D8 | Clustering runs on the embedding space, optionally after PCA. UMAP is only the 2D visualization step. | UMAP preserves local structure, not the distances clustering should operate on. | Memory 2026-12-01 |
| D9 | Genre labels use the Discogs-400 classifier head fed by the style EffNet embeddings (`discogs-effnet-bs64-1.pb`), not the release embeddings. | The head is the final layer of the style model; release embeddings are semantically incompatible even though shapes match. | Doc: `discogs-400-classifier.md` §2.3 |
| D10 | Classifier scores are per-patch sigmoid scores, not calibrated probabilities; label selection uses top-k or relative thresholds, not a universal 0.5. | Rows do not sum to 1 and scores are not calibrated. | Doc: `discogs-400-classifier.md` §5.1 |
| D11 | Cluster structure and genre taxonomy remain independent structures. | Clusters may split one genre or mix several; the map is not a genre browser. | Brief §9 |
| D12 | Development is incremental: 200 → 500 (models) → 500 (clustering) → 500 (classifier) → 1,000 (visualization) → 10,000 albums. | Detect methodological and technical problems before scaling. | Brief §14 |
| D13 | Essentia scripts run from the Linux venv through WSL, from the `tests/` directory. | Windows Python has no essentia; model paths are relative (`models/*.pb`). | Memory 2026-12-01 |

## Brief items amended

| Brief | Original proposal | Current decision | Why |
|---|---|---|---|
| §4 | Audio source undetermined (FMA, MTG-Jamendo, own files, downloaders). | YouTube downloads, validated empirically. | D3: transcoding degradation is negligible; the remaining risk is content identity. |
| §7 | Album vector `[μ, σ]`. | `μ` only; `σ` becomes a scalar diversity descriptor. | D7: the std block is noisy and scale-incompatible with the mean block. |
| §7 | Alternative B: process the whole album as one model input. | Rejected. | The model is patch-level (2.048 s windows) and has no album-level notion; see `discogs-effnet-embeddings.md` §7. |
| §8 | Embeddings of 1,280 or 2,560 dimensions. | 1,280. | D5 + D7: no std concatenation. |
| §9, §11 | UMAP for the 2D map. | UMAP stays, but only as the visualization step; clustering never runs on UMAP coordinates. | D8. |
| §6 | Discogs-400 classifier. | Confirmed, with the style-embedding dependency made explicit. | D9: the head cannot use the release checkpoint. |

## Open questions

| ID | Question | Options / current thinking | Next experiment | Blocks |
|---|---|---|---|---|
| O1 | Which source provides the catalog and tracklists? | MusicBrainz (Release Group), Discogs (taxonomy), Spotify (Artist IDs, no audio), or a combination. | Prototype the catalog query for one genre and measure coverage and tracklist completeness. | Dataset construction |
| O2 | Release or style checkpoint for the map embeddings? | Release is in use; style is the classifier backbone. | Embed a fixed sample with both checkpoints and compare retrieval coherence on known albums. | D5 finalization |
| O3 | EffNet or MAEST for the map embeddings? | EffNet is in use; MAEST offers 5/10/20/30 s variants. | Same sample, compare embedding quality, processing time, and similarity coherence. | D5 finalization |
| O4 | What rule accepts a downloaded track as the correct recording? | Duration match plus Spotify 30 s preview embedding comparison; thresholds unknown. | Measure duration and embedding agreement on a labeled sample of correct/incorrect matches. | Audio pipeline |
| O5 | Which threshold strategy selects genre labels? | Top-k per track, relative threshold, or parent-genre max. | Compare label sets against a hand-checked sample of albums. | Album labels |
| O6 | How are track-level scores aggregated to album labels? | Mean, median, or proportion of tracks above a threshold; whether low-energy patches are filtered first. | Evaluate the options on albums with known style mixtures. | Album labels |
| O7 | How many PCA components? | 64, 128, 256, 512. | Variance explained plus cluster stability and musical coherence. | Clustering |
| O8 | Which clustering algorithm and hyperparameters? | K-Means, GMM, DBSCAN, HDBSCAN, Agglomerative. | Silhouette / Davies-Bouldin / Calinski-Harabasz plus inspection of representative albums. | Clustering |
| O9 | Which UMAP parameters and input space? | `n_neighbors`, `min_dist`, metric, seed; input is the full album matrix or its PCA space. | Stability of the 2D layout across seeds and parameter values. | Visualization |
| O10 | Which frontend technology? | deck.gl (WebGL, main option), D3.js (control, more work), Plotly.js (prototype). | Prototype the 1,000-album map with the two strongest options. | Frontend |
| O11 | How do the brief's parent genres map to the Discogs-400 taxonomy, and which label source do UI filters use? | The brief list is a starting proposal; it contains duplicates and non-standard names. Filters could use source tags, classifier labels, or both. | Normalize the list against Discogs genres/styles, record the mapping, and decide the filter source. | Sampling, filters |
| O12 | What are the licensing constraints? | YouTube audio is not licensed for redistribution; the Discogs-400 head is CC BY-NC-SA 4.0 (non-commercial), and the embedding checkpoints need the same verification. | Legal review of the dataset and the published map. | Publication |
| O13 | What persistence schema stores results? | Database or structured files; fields still undefined; whether the 1280-d style embedding is persisted beside the 400-d profile. | Define the frontend payload and the per-album state record. | Pipeline, frontend |
| O14 | What are the exact quotas and the per-artist cap? | Stratified quotas by genre/subgenre; cap albums per artist. | Calibrate on the 200-album pilot. | Sampling |
| O15 | Which dedupe unit identifies an album? | Release Group on MusicBrainz, Master on Discogs; the unit must be fixed before sampling. | Choose the catalog source, then test the unit on albums with many reissues. | Dataset construction |
| O16 | How are 400 style scores collapsed to parent genres? | Max per parent vs mean of the top-3 per parent; never a raw sum. | Compare both profiles on albums with known genre mixtures. | Filters, cluster interpretation |
| O17 | What share makes a style "dominant" in a cluster profile? | Minimum share of cluster albums carrying the label; the threshold is unknown. | Test candidate shares on the 500-album clustering stage. | Cluster interpretation |
| O18 | What changes with zoom in the map? | Candidate levers: point → cover thumbnail, label density, cluster hull at intermediate zoom. | Prototype the 1,000-album map and inspect which levers help discovery. | Frontend |
| O19 | Do M2–M4 share one 500-album sample? | One reused sample vs three independent samples; whether the 200-album pilot is a subset. | Fix the sampling frame before M1 and record it in the roadmap. | Roadmap execution |
| O20 | What acceptance criteria apply to neighbor plausibility (M1) and label quality (M4)? | No numeric threshold yet; depends on O4 and O5/O6. | Define a hand-checked sample and a pass rule at each milestone. | Milestone gates |

## Provenance

| Source | Content |
|---|---|
| Engram #1 (2026-12-01) | YouTube source degradation experiment. |
| Engram #2 (2026-12-01) | WSL venv execution model. |
| Engram #3 (2026-12-01) | Six locked pipeline decisions (audio source, ingest, embeddings, clustering/UMAP, std rejection, album mean). |
| `tests/compare_embeddings.py` | Reproducible cosine comparisons. |
| `docs/discogs-effnet-embeddings.md` | Patch/track/album aggregation, model scope and limits. |
| `docs/discogs-400-classifier.md` | Classifier head, style-embedding dependency, thresholds, license. |

## Changelog

- 2026-12-02: initial decision log, reconciled from the project brief and Engram observations.
