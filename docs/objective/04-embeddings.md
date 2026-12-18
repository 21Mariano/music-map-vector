# Embeddings — Audio to Album Vectors

How audio becomes one 1280-d vector per album: patch aggregation, track aggregation, and what stays out of the similarity vector.

**Status: Partially decided.** The map pipeline is fixed. Release-vs-style
checkpoint comparison, MAEST, and edge cases remain Open.

---

## Decision

| Layer | Decision |
|---|---|
| Checkpoint for the map | `discogs_release_embeddings-effnet-bs64-1.pb` |
| Vector size | 1280 floats at every level (patch, track, album) |
| Patch → track | L2-normalize each patch → mean → L2-normalize |
| Track → album | Mean of track vectors, one vote per track → L2-normalize |
| Similarity | Cosine |
| Diversity | Mean distance to centroid — a scalar, not part of the vector |
| Alternative under evaluation | `discogs-effnet-bs64-1` (style) embeddings for the map |

The release checkpoint is trained so patches from tracks of the same release are
close, which makes averaging inside an album coherent with its objective. All
vectors stay in one embedding space; never mix checkpoints
(`../discogs-effnet-embeddings.md` §2.2).

## Model options

| Option | Training objective | Role |
|---|---|---|
| Discogs-EffNet general (`discogs-effnet-bs64-1`) | Style classification; also exposes 1280-d embeddings | Alternative for the map; required for the genre pass |
| Discogs Artist Embeddings | Same-artist positives | Not used |
| **Discogs Release Embeddings** | Same-release positives | **In use for the map** |
| Discogs Track Embeddings | Segments of the same recording | Not used |
| Discogs Multi Embeddings | Multiple relation types | Not used |
| Discogs-MAEST (5 / 10 / 20 / 30 s) | Transformer trained on Discogs styles | Alternative under evaluation |

Brief §5 lists these as candidates; only the release checkpoint is in use. The
style checkpoint is not a drop-in substitute: it defines a different space, and
it is the only valid input to the 400-class head
(`../discogs-400-classifier.md` §2.3).

## Patch → track

The model is patch-level: 2.048 s windows, one 1280-d vector per window, no
notion of a track. A track vector is an aggregate:

```text
patches (n × 1280) → L2-normalize each row → mean → L2-normalize → track vector (1280)
```

Per-patch normalization stops loud patches from dominating the mean.
Use `patchHopSize=128`: non-overlapping 2.048 s windows over the whole track,
~2.5x faster than the default 62 and cosine ≥ 0.999 against it. Do not use
`patchHopSize=0` with `essentia-tensorflow==2.1b6.dev1389`: it silently drops
the last partial batch, so tracks under ~131 s return zero patches and longer
tracks keep only their first 131 s per batch.

Patch counts and the full aggregation snippet: `../discogs-effnet-embeddings.md` §6.

## Track → album

```text
track vectors (N × 1280) → mean → L2-normalize → album vector (1280)
```

| Aggregation | Weight per track | Status |
|---|---|---|
| Mean of track vectors | Equal — one vote per track | **Chosen** |
| Mean of all patches | Proportional to track duration | Alternative |

One vote per track is preferred because track lengths vary: a 15-minute track
next to two-minute interludes would otherwise dominate the album vector. When
track lengths are similar the two aggregations nearly coincide. The
duration-weighted mean is what you get when an album arrives as a single file
and track boundaries are not used.

## Diversity descriptor

Do not concatenate a per-dimension standard deviation with the mean.

| Problem | Effect |
|---|---|
| Scale | A 1280-d std block has a different scale from the mean block; cosine is dominated by the mean unless both blocks are standardized or weighted |
| Noise | With ~10 tracks, each of 1280 std values is estimated from ~10 samples; the block is mostly noise |
| Dimensionality | 1280 → 2560, doubling storage and diluting distances |

Use one scalar instead — the mean distance from the album vector to its track
vectors:

```text
diversity = mean_i (1 - cos(e_i, c))     # c = renormalized album vector
```

It measures how heterogeneous the album is. It can color or size points on the
map, but it is not part of the similarity vector and does not enter clustering.
Per-patch std inside a track measures intra-track variation, which is a different
quantity and not album diversity.

## Alternative B

Processing the whole album as one input is rejected.

| Reason | Detail |
|---|---|
| Patch-level model | The model consumes 2.048 s windows and emits one vector per window; there is no album-level head |
| No album notion | A multi-hour file simply yields more patches; their mean is the duration-weighted average, not a new representation |
| No checkpointing | One pass over a multi-hour file is a single long job with no per-track state; a failure loses the whole pass |

The brief already warns that a segment model cannot be assumed to accept an album.
Album-length audio is mechanically accepted, but it produces nothing the
track-level aggregation does not already give. See
`../discogs-effnet-embeddings.md` §1 and §7.

## Normalization

- Vectors are L2-normalized at every level, so cosine similarity equals the dot
  product and Euclidean distance on normalized vectors ranks identically.
- Raw vectors are comparable only within the same checkpoint. The map uses one
  checkpoint end to end.
- An album with no successfully embedded track has no vector and is excluded
  from the matrix.
- Partial albums: failed tracks are excluded from the mean and the contributing
  track count is stored. Whether a partial album enters the map is **Open**;
  the working assumption is that it does, with the count recorded.
- PCA, matrix-level scaling, and other preprocessing before clustering are
  covered in `./06-clustering.md`.

## Open questions

- Release vs style checkpoint for the map: which yields more coherent
  neighborhoods? Same pipeline, different space; their vectors are not
  comparable.
- MAEST (5 / 10 / 20 / 30 s): representation quality versus processing cost.
- Dimensionality of the similarity vector: full 1280 or reduced. PCA lives in
  `./06-clustering.md`, but the size of the vector is decided here.
- Albums with very few tracks (1–2): whether the mean is meaningful and whether a
  minimum track count applies.
- Policy for partial albums.

Full list: `./09-decisions.md`.
