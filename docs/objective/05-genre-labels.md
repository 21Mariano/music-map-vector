# Genre Labels — Discogs-400 Classification

How each album gets style labels: the Discogs-400 head, the style embeddings it
requires, and the patch → track → album chain that turns 400 scores into labels.
The map vector is [`./04-embeddings.md`](./04-embeddings.md); model internals are
[`../discogs-400-classifier.md`](../discogs-400-classifier.md).

**Status: Partially decided.** The model chain is fixed (style checkpoint → 400-class
head). Threshold strategy (O5) and album aggregation (O6) are Open.

---

## Decision

| Layer | Decision |
|---|---|
| Classifier head | `genre_discogs400-discogs-effnet-1.pb` — a linear 1280→400 layer plus sigmoid, packaged on its own |
| Required input | 1280-d embeddings from the **style** checkpoint `discogs-effnet-bs64-1.pb` |
| Forbidden input | `discogs_release_embeddings-effnet-bs64-1.pb` — same shape, different space |
| Output | `[n_patches, 400]` sigmoid scores over 400 Discogs `(genre, style)` pairs |
| Label selection | Top-k or relative thresholds, never a universal `0.5` (**Open**, O5) |
| Album labels | Aggregate track profiles: mean, median, or proportion (**Open**, O6) |
| License | CC BY-NC-SA 4.0 — non-commercial, attribution, share-alike; commercial use needs a separate MTG license |

Labels are descriptive metadata. They never become the clustering input and never
define a cluster (D11).

## Why two checkpoints

The map and the labels are two readings of the same audio:

```text
audio (16 kHz mono, one decode)
  ├─► release checkpoint ──► [n_patches, 1280] ──► album vector   → ./04-embeddings.md
  └─► style checkpoint ────► [n_patches, 1280] ──► 400-class head → this document
```

The head is the final layer of the **style** model, so it expects the style
embedding space. Release embeddings come from a contrastive release-similarity
objective; the vector size matches, the space does not. Feeding them to the head
does not raise an error — it silently collapses the scores:

| Head input | Mean row sum over 400 classes | Top mean score |
|---|---:|---:|
| Style embeddings | ~2.4 | ~0.14 |
| Release embeddings | ~0.1–0.2 | ~0.03 |

Measured on 30 s of `tests/music/song.mp3`; source
[`../discogs-400-classifier.md`](../discogs-400-classifier.md) §2.3.

Consequences:

- Both passes run per track. The map pass cannot be reused for labels, and the
  genre pass cannot supply map vectors.
- Vectors from the two checkpoints are never compared, concatenated, or stored in
  the same matrix.
- A wrong-checkpoint run looks healthy: shapes match and values stay in `[0, 1]`.
  Validate by the aggregate score level, not by the absence of an exception.

## Output semantics

| Property | Meaning |
|---|---|
| Shape | `[n_patches, 400]` — one row per 2.048 s patch |
| Columns | 400 classes in metadata order, each a `Genre---Style` string |
| Taxonomy | 15 parent genres and 384 unique style names; 16 style names appear under two parents |
| Activation | Sigmoid per class; independent binary decisions, not softmax |
| Range | Values in `[0, 1]` |
| Row sum | Not 1 — roughly 2–3 in observed samples; never a distribution |
| Calibration | None in the checkpoint; a score is an activation, not a probability |
| Granularity | Patch only. No track or album output; both are aggregations |
| Coverage | Top 400 Discogs styles only, with no “unknown” class |

A score of `0.538` for `Jazz---Hard Bop` means the sigmoid for that class,
averaged over patches, is `0.538`. It does not mean 53.8% of the track is Hard
Bop, nor a 53.8% probability. There is no calibrated confidence, and the model
has no “none of the above”: audio outside the taxonomy is forced into the closest
available style ([`../discogs-400-classifier.md`](../discogs-400-classifier.md) §5.1, §5.5).

Class names split on exactly three hyphens: `parent, style = name.split("---", 1)`.
Style names themselves contain single hyphens, slashes, ampersands, and Unicode,
so do not normalize the strings.

## Aggregation

```text
patches [n, 400] → track profile [400] → album profile [400] → labels
```

**Patches → track.** Mean over patches is the default. Filter very low-energy
patches first: silence and gaps still produce scores and dilute the profile.

| Aggregation | Captures | Role |
|---|---|---|
| Mean | Overall tendency, duration-weighted inside the track | Default track profile |
| Median | Robust central tendency | Tracks with noisy or outlier sections |
| Max | Whether a style appears anywhere | Localized passages |
| Top-k per patch, then vote | How often a class enters a patch's top-k | Turns patch scores into a track label set without a threshold |
| Std | Per-class temporal variation | Descriptor, not a label |

**Tracks → album.** The brief names mean, median, and proportion of tracks above
a threshold. The choice is **Open** (O6); mean is the natural starting point
because it matches the album-vector rule (D6), but it is not a decision.

| Option | What it computes | Strengths | Weaknesses |
|---|---|---|---|
| Mean of track profiles | Per-class mean over tracks | Stable; one vote per track; matches the album vector | Hides minority styles; one outlier track moves the profile |
| Median of track profiles | Per-class median over tracks | Ignores one or two bad tracks | Ignores a style carried by a minority of tracks; discards magnitude |
| Proportion of tracks above a threshold | Share of tracks that selected the class | Reads directly as “how much of the album is this style” | Needs a per-track selection rule first (O5); sensitive to the threshold; coarse on short albums |

Track-level top-k votes are a variant of the proportion row. Evaluate the options
on albums with known style mixtures before choosing (O6).

## Thresholds

`0.5` is a probability cut applied to values that are not probabilities:

- **Class priors differ.** `0.4` can be strong for a niche style and weak for a
  dominant one.
- **No calibration.** The checkpoint has no calibration layer, and training
  labels are release-level and noisy.
- **Empty results.** Many tracks never reach `0.5` for any class, so a fixed cut
  can return an empty label set.
- **Wrong question.** A threshold asks “is this class present?”, but the model
  only ranks classes for this patch.

| Strategy | Rule | Strengths | Weaknesses |
|---|---|---|---|
| Top-k per track | Keep the `k` highest classes | Adapts to the track's score scale; always returns `k` labels | Forces labels onto single-style or out-of-taxonomy audio; `k` is arbitrary |
| Relative threshold | Keep classes at or above `α × top1` | Adapts to scale; label count varies naturally | `α` needs validation; near-tied classes pass or fail together |
| Parent-genre max | Take each parent's best style score; select the top parents | Robust to class-count skew; stable broad label | Loses style detail; only 15 candidates |
| Per-class calibrated cutoff | Threshold each class on a labeled subset | Closest to a real decision rule | Needs labeled data from this collection; not available yet |

If binary tags are required, calibrate on a labeled subset of the collection and
state the operating point. Until then, compare rankings, margins, and profiles,
not absolute scores. Never apply softmax: the output is already sigmoid and
multi-label.

Useful confidence heuristics that need no calibration: the margin between top-1
and top-2, the fraction of tracks that agree on a parent genre, and the entropy of
the normalized top-k. These also serve the UI.

Full options: **O5** in [`./09-decisions.md`](./09-decisions.md).

## Parent genres

Collapsing 400 styles to parents is a **derived profile**, not a model output.
Two rules are viable ([`../discogs-400-classifier.md`](../discogs-400-classifier.md) §7.3):

| Option | Rule | Strength | Risk |
|---|---|---|---|
| Max per parent | Highest style score inside each parent | Insensitive to how many classes a parent has (`Electronic` 106, `Children's` 3) | One spiky class defines the parent; breadth is ignored |
| Mean of top-3 per parent | Mean of the three highest scores inside each parent | Rewards several strong styles rather than one spike | Parents with only 3–4 classes (`Children's`, `Brass & Military`, `Stage & Screen`) make “top-3” the whole parent |

Do **not** use a raw sum per parent. Class counts are heavily skewed, so a sum
rewards `Electronic` (106 classes) over `Children's` (3 classes) by construction.
For the 16 style names that appear under two parents, either keep the parent
entries separate or combine them explicitly (`max` or sum, depending on the
question).

Why the parent profile earns its storage:

- **Filters.** The UI filters by genre and subgenre (brief §12); parent genres are
  the coarse level of that filter.
- **Cluster interpretation.** “This cluster is mostly Rock” is a parent-level
  statement ([`./06-clustering.md`](./06-clustering.md)).
- **Stability.** When the top-1 style is ambiguous, the parent is often
  unambiguous: `Hard Bop 0.538` over `Bop 0.373` is still decisively Jazz.

The brief's parent list and the classifier's are not the same taxonomy: the brief
proposes 12 parents including `Metal`; Discogs has 15 and no `Metal` parent —
metal styles are Rock styles there. The crosswalk is **Open** (O11) and belongs
to [`./02-dataset.md`](./02-dataset.md).

## Cost

The genre pass is a second full embedding pass per track. The head itself is
cheap — a 1280→400 matmul plus sigmoid per patch — so the cost sits in the EffNet
forward pass, not in the classifier.

| Factor | Effect |
|---|---|
| Second pass | Roughly doubles embedding compute versus a map-only pipeline; downloads are unchanged |
| Shared decode | Both passes can read one 16 kHz mono decode; only the TensorFlow graph differs |
| Patch overlap | `patchHopSize=0` roughly halves patches for aggregate-only profiles; it changes the patch-to-time mapping, so do not mix hop settings |
| Batch size | Fixed at 64 in the frozen graph; `batchSize` changes throughput and memory, not scores |
| Streaming | The album is already in flight; audio is deleted after both passes ([`./03-audio.md`](./03-audio.md)) |
| Storage | 400 floats per track for the profile; the 1280-d style embedding is 3.2× larger and is read only by this head |

If the 1280-d style embedding is not persisted, the style checkpoint's
`PartitionedCall:0` produces the 400 scores directly and the separate head can be
skipped — the outputs are numerically equivalent
([`../discogs-400-classifier.md`](../discogs-400-classifier.md) §2.2, §7.2). Ingest
and per-album state: [`./03-audio.md`](./03-audio.md).

## Open questions

- **O5** — which threshold strategy selects labels: top-k per track, relative
  threshold, or parent-genre max, and with which `k` or `α`.
- **O6** — which track → album aggregation: mean, median, or proportion above a
  threshold.
- **O16** — parent collapse: max per parent vs mean of the top-3.
- Low-energy patch filtering before aggregation: a sub-question of O6.
- **O13** — whether the 1280-d style embedding is persisted beside the 400-d profile.

Full list: [`./09-decisions.md`](./09-decisions.md).
