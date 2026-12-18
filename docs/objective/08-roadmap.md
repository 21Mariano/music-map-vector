# Roadmap — Incremental Validation

Six milestones take the pipeline from 200 to 10,000 albums. Each one closes a
methodological question and leaves a persisted artifact before the next scale-up
starts.

**Status: Partially decided.** The sequence is settled (D12, brief §14). Most exit
thresholds depend on Open questions and are marked as such.

---

## Principles

| Principle | Consequence |
|---|---|
| Validate each stage before scaling | Every milestone answers one question; the next scale assumes the answer holds |
| Detect problems early | A wrong aggregation, threshold, or model choice is cheap at 200–500 albums and expensive at 10,000 |
| Stream the audio | One album in flight: download → embed → classify → delete (D4). Only vectors, labels, coordinates, and metadata persist |
| Gate on artifacts | A milestone is done when its artifact exists and has been inspected, not when its run finished |
| No new method at scale | The 10,000-album run executes the pipeline fixed by earlier milestones; it does not reopen model or clustering choices |

## Milestones

The six stages of brief §14. `Albums` is the approximate size of the stage.

| Milestone | Albums | What it validates | Exit criteria |
|---|---:|---|---|
| M1 — Audio and embeddings | 200 | Audio acquisition, identity checks, and the release embedding pass, end to end | 200 albums pass through the per-album state machine; every album with at least one embedded track has a 1280-d vector; audio is deleted; nearest neighbors are inspected and musically plausible. Identity thresholds (O4) must be fixed first |
| M2 — Models and album representation | 500 | Which checkpoint and model produce the map space (O2, O3), and how the album aggregation behaves on real data | Release vs style compared on the same sample; EffNet vs MAEST compared on coherence, processing time, and similarity quality; one space chosen; 500 album vectors built in it |
| M3 — Clustering | 500 | PCA size (O7), algorithm and hyperparameters (O8), geometric cluster coherence | Cluster assignments for the sample; the algorithm is chosen on internal metrics plus musical inspection; `N` and the noise share are reported. Dominant-style profiles wait for M4: they consume album labels |
| M4 — Classifier and labels | 500 | Threshold strategy (O5), track → album aggregation (O6), label quality | Album labels persisted; O5 and O6 closed; label sets checked against a hand-labeled sample; cluster profiles with dominant styles produced from those labels |
| M5 — Visualization | 1,000 | Frontend technology (O10), payload schema (O13), every brief §12 feature | An interactive map of 1,000 albums with pan, zoom, selection, covers, filters, and cluster highlighting; technology and schema fixed; the UMAP layout (O9) is stable enough to publish |
| M6 — Final dataset | 10,000 | The complete pipeline at scale: throughput, resumability, storage, publication | All artifacts persisted for ~10,000 albums; `N` and coverage reported; licensing cleared (O12) before the map is published |

Notes:

- The brief's "strategies for album representation" (§14) is partly settled: D6
  fixes the mean of track vectors and D7 rejects the std block. M2 therefore
  closes the model choice (O2, O3) and exercises the settled rule on real data.
- **O19** — the brief repeats 500 for three stages without saying whether that is
  one sample or three, and does not say whether the 200-album pilot is a subset.
- Cluster interpretation (stage 13) consumes album labels, so a cluster profile
  with dominant styles is completed once M4 closes the label rule; M3 validates the
  geometry and the assignment. The brief orders clustering before classification
  (§14); the pipeline doc already notes that labels are computed before
  interpretation ([`./01-pipeline.md`](./01-pipeline.md)).
- M1 is blocked until O1 (catalog and metadata API) is resolved; every later
  milestone inherits that dependency.

## Exit criteria

A milestone advances only when its artifact exists and its evidence is recorded.
Where an exit criterion depends on an Open question, that question is closed at
the milestone, not deferred.

| Milestone | Artifact that must exist | Evidence recorded |
|---|---|---|
| M1 | Per-track release embeddings and one album vector per album, for 200 albums; per-album state records | Attempted vs embedded albums; rejected tracks with reasons; neighbor inspection notes |
| M2 | The chosen map space, 500 album vectors in it, and the comparison results | O2/O3 comparison table (coherence, processing time); the chosen checkpoint named |
| M3 | Cluster assignment for the 500-album sample and representative albums per cluster (centroid and periphery) | O7/O8 decision with metrics and inspection; `N` and the noise share |
| M4 | Per-track 400 scores, album labels, and cluster profiles with dominant styles | O5/O6 decision; agreement against the hand-labeled sample |
| M5 | Frontend payload and a working map for 1,000 albums | O9/O10/O13 decisions; the §12 feature checklist |
| M6 | The full artifact set for ~10,000 albums and the published map | `N`, coverage, failures; O12 clearance |

## Risks

| Risk | Where it bites | Mitigation | Status |
|---|---|---|---|
| Content identity | A wrong video, live take, remix, or different edit embeds cleanly and raises no error | Duration match plus a Spotify 30 s preview embedding per track; acceptance rule and thresholds Open (O4) | Open |
| Two checkpoints per track | Every track is embedded twice — release for the map, style for the labels — roughly doubling embedding compute | One 16 kHz decode feeds both passes; `patchHopSize=0` for aggregate-only profiles; the 400-class head itself is cheap | Accepted cost |
| Embedding quality | The space may not separate the styles the map should show; clusters and neighborhoods are only as good as the vectors | Inspection at M1 and M2; release vs style (O2); EffNet vs MAEST (O3) | Under evaluation |
| Taxonomy mapping | The brief's 12 parents and the classifier's 15 differ, and `Metal` is not a Discogs parent. Quotas, filters, and cluster profiles all depend on the crosswalk | Normalize the brief list against Discogs and record the mapping (O11) | Open |
| Licensing | YouTube audio is not licensed for redistribution; the Discogs-400 head is CC BY-NC-SA 4.0 (non-commercial), and the embedding checkpoints need the same verification | No audio is stored or redistributed; legal review before publication (O12) | Open |
| Catalog source | No catalog or tracklist source is chosen, so sampling cannot start | Prototype the catalog query for one genre and measure coverage (O1) | Open, blocks M1 |

Tracked in their own documents, not repeated here: duplicate editions
([`./02-dataset.md`](./02-dataset.md)), partial albums
([`./04-embeddings.md`](./04-embeddings.md)), and UMAP layout stability
([`./06-clustering.md`](./06-clustering.md)).

## Open questions

- **O1** — catalog and metadata source: blocks M1 and every later milestone.
- **O4** — identity thresholds: must be fixed before M1's results are
  interpretable.
- **O2, O3** — checkpoint and model: closed at M2.
- **O7, O8** — PCA size, clustering algorithm and hyperparameters: closed at M3.
- **O5, O6** — label thresholds and aggregation: closed at M4.
- **O9, O10, O13, O18** — UMAP parameters, frontend technology, payload schema,
  zoom granularity: closed at M5.
- **O11** — taxonomy mapping: needed before quotas are set, so before M1 sampling.
- **O12** — licensing: gates publication, not development.
- **O19** — whether M2–M4 reuse one 500-album sample or three, and whether the
  200-album pilot is part of it.
- **O20** — no exit threshold exists yet for neighbor plausibility (M1) or label
  quality (M4); both depend on O4 and O5/O6.

Full list: [`./09-decisions.md`](./09-decisions.md).
