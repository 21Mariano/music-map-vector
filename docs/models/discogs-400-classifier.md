# Discogs-400 Genre Classifier — Model and Usage Notes

Reference notes for `genre_discogs400-discogs-effnet-1` and its use with
Essentia's Discogs-EffNet embeddings.

- **Checkpoint:** `genre_discogs400-discogs-effnet-1.pb`
- **Embedding model:** `discogs-effnet-bs64-1.pb`
- **Essentia algorithms:** `TensorflowPredictEffnetDiscogs`, `TensorflowPredict2D`
- **Papers:** Alonso-Jiménez, Serra, Bogdanov, ISMIR 2022 and ISMIR 2023
- **Verified against:** Essentia 2.1b6.dev1389, model metadata v1 (2023-05-04)

These notes are repository-specific. The authoritative source for class names,
input/output node names, and reported metrics is the model metadata JSON:

- [`tests/metadata.json`](../tests/metadata.json)
- [Official metadata](https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json)

---

## 1. TL;DR

| Item | Value |
|---|---|
| Task | Multi-label music style classification |
| Classes | 400 Discogs `(genre, style)` pairs |
| Audio backbone | EfficientNet-B0 |
| Audio input | 16 kHz mono |
| Classifier input | `[n_patches, 1280]` embeddings |
| Classifier output | `[n_patches, 400]`, sigmoid, independent per class |
| Patch | 128 frames × 96 mel bands = **2.048 s** |
| Default patch hop | 62 frames = **0.992 s** (about 51.6% overlap) |
| Embedding size | 1280 floats per patch |
| Track/album aggregation | Mean over patches; std, max, or top-k as needed |
| Probability semantics | **Sigmoid scores, not calibrated probabilities; rows do not sum to 1** |
| Album support | None directly; album predictions are aggregations |
| Compatible embeddings | Semantically, only `discogs-effnet-bs64-1` |
| License | CC BY-NC-SA 4.0 (non-commercial; separate license for commercial use) |

The most important practical points:

1. `genre_discogs400` is a **classifier head**, not a standalone audio model.
2. It must be fed with the 1280-d embeddings from `discogs-effnet-bs64-1`.
   It does **not** work correctly with `discogs_release_embeddings-effnet-bs64-1`,
   even though the shapes match.
3. The output is a matrix of per-patch sigmoid scores. It is **not** a softmax
   distribution and the scores do not sum to 1.
4. There is no track- or album-level output. Aggregate the per-patch scores.
5. Use top-k / relative thresholds, not a universal `0.5` threshold.

---

## 2. What the model is

`genre_discogs400-discogs-effnet-1.pb` is the final classification layer of the
Discogs-EffNet style model, packaged as a separate 1280→400 classifier head.
The complete inference pipeline is:

```text
audio (16 kHz mono)
  └─► log-mel spectrogram: 96 bands, 512-sample frames, 256-sample hop
        └─► patches of 128 frames = 2.048 s, default hop 62 frames = 0.992 s
              └─► EfficientNet-B0
                    └─► 1280-d embedding per patch
                          └─► linear layer 1280→400 + sigmoid
                                └─► 400 style scores per patch
```

It predicts **style-level** labels such as `Jazz---Hard Bop` or
`Electronic---Deep House`, not the 15 broad Discogs genres directly. The broad
genre is encoded as the prefix of each class name.

The model is trained from audio only. It does not use artist, album, year,
country, lyrics, or any other metadata at inference time.

### 2.1 Files and roles

| File | Size | Role | Relevant outputs |
|---|---:|---|---|
| `discogs-effnet-bs64-1.pb` | ~18 MB | Audio embedding model + built-in style classifier | `PartitionedCall:1` → `(n_patches, 1280)` embeddings; `PartitionedCall:0` → `(n_patches, 400)` scores |
| `genre_discogs400-discogs-effnet-1.pb` | ~2 MB | Portable classifier head | `PartitionedCall:0` → `(n_patches, 400)` scores |
| `discogs_release_embeddings-effnet-bs64-1.pb` | ~19 MB | Contrastive release-similarity embedding model | `PartitionedCall:1` → `(n_patches, 1280)`; `PartitionedCall:0` → `(n_patches, 512)` release-similarity projection |
| `genre_discogs400...json` | ~15 KB | Metadata: class order, schema, metrics, citation | — |
| `discogs-effnet-bs64-1.json` | ~15 KB | Metadata for the audio model: 400 classes and metrics | — |

### 2.2 The head is the same final classifier

The head is not an independent model or an ensemble. In this version it is
numerically equivalent to the built-in classifier output of
`discogs-effnet-bs64-1`.

With 20 seconds of `tests/music/song.mp3`:

- `head(embeddings)` produced shape `(19, 400)`.
- `discogs-effnet-bs64-1` with `output="PartitionedCall:0"` produced shape
  `(19, 400)`.
- Maximum absolute difference: `1.49e-7`.
- Mean absolute difference: `1.39e-8`.

This is consistent with the file size (`2,057,977` bytes; a 1280×400 float32
matrix is `2,048,000` bytes) and with the graph structure, which is essentially
`Reshape → MatMul → Sigmoid`, with no hidden layers.

**Implications:**

- If you only need the 400 scores, you can use `discogs-effnet-bs64-1` with
  `output="PartitionedCall:0"` and skip the head.
- If you need both the 1280-d embeddings and the 400 scores, extract the
  embeddings once with `output="PartitionedCall:1"` and pass them to the head.
- The head is useful as a portable classifier for 1280-d embeddings, but it does
  not provide a second opinion or a different training objective.

### 2.3 Do not use release embeddings with this head

`discogs_release_embeddings-effnet-bs64-1` also produces 1280-d vectors, but it
was trained with a contrastive release-similarity objective. Its embedding space
is different from the style-classification space the head expects.

In a sanity check with 30 seconds of `tests/music/song.mp3`:

| Embedding model | Mean row sum over 400 classes | Top mean score |
|---|---:|---:|
| `discogs-effnet-bs64-1` (style embeddings) | ~2.4 | ~0.14 |
| `discogs_release_embeddings-effnet-bs64-1` (release embeddings) | ~0.1–0.2 | ~0.03 |

The head still runs because the shapes match, but the scores collapse and have
no meaningful interpretation. Use the style embeddings.

For a music map:

- Use `discogs_release_embeddings-effnet-bs64-1` for the geometric/similarity
  layer if that is the embedding you validated.
- Use `discogs-effnet-bs64-1` plus the genre head in a separate pass for genre
  profiles.
- Do not reuse release embeddings as input to the genre head.

---

## 3. How it works

### 3.1 Audio preprocessing

The preprocessing is implemented inside `TensorflowPredictEffnetDiscogs`; the
parameters are hardcoded to match the training setup.

| Stage | Detail |
|---|---|
| Sample rate | 16 kHz |
| Channels | Mono |
| Framing | 512 samples per frame, hop 256 samples |
| Frame rate | 62.5 frames/s |
| Mel spectrogram | 96 bands, Slaney mel scale, log10 compression |
| Patch | 128 consecutive frames = 2.048 s |
| Patch hop | 62 frames = 0.992 s by default |
| Prediction rate | ~1.008 patches/s |
| Batch size | 64 patches per TensorFlow session (fixed in the `.pb`) |

Recommended loading:

```python
from essentia.standard import MonoLoader

audio = MonoLoader(
    filename="audio.wav",
    sampleRate=16000,
    resampleQuality=4,
)()
```

Do not feed 44.1 kHz audio directly and do not compute your own mel
spectrograms with different parameters: the model expects the exact
preprocessing signature above.

### 3.2 Training data and objective

| Item | Detail |
|---|---|
| Dataset | Discogs-4M (in-house, unreleased) |
| Tracks | ~4M full tracks; ~3.3M used |
| Labels | Release-level Discogs genre/style metadata |
| Classes | Top 400 most popular music styles |
| Objective | Multi-label classification (soft-margin loss) |
| Backbone | EfficientNet-B0 |
| Embedding | 1280-d penultimate representation |
| Classifier | Linear 1280→400 + sigmoid |
| Framework | TensorFlow 2.8.0 |
| Release date | 2023-05-04 |

The 2022 ISMIR paper describes the style model as a fully connected layer on
top of the flattened 1280-d output of the last convolutional block, trained with
a multi-label soft-margin loss. The 2023 ISMIR paper describes the same
multi-label top-400 style task used to train the MAEST models.

According to the 2022 paper, the style-tag test/validation pools used 50,000
tracks without artist overlap and only styles with at least 50 releases. This
reduces leakage and ensures enough examples per class, but it also means the
reported metrics are not a guarantee for rare styles or for an arbitrary
collection.

### 3.3 Reported metrics

From the model metadata:

| Metric | Value |
|---|---:|
| ROC-AUC | 0.95417 |
| PR-AUC | 0.20629 |

These are ranking metrics for a multi-label problem, not accuracy:

- **ROC-AUC** measures how well the model ranks positives above negatives. It is
  relatively insensitive to class imbalance.
- **PR-AUC** summarizes precision/recall for the positive class and is more
  sensitive to imbalance. A value of `0.206` is modest in absolute terms and
  reflects the difficulty of 400 imbalanced classes.
- A high ROC-AUC with a lower PR-AUC means the model generally ranks relevant
  styles above irrelevant ones, but precision drops when you try to capture most
  positives at a threshold.

Do not read `0.954` as “95.4% accuracy”.

---

## 4. What the model returns

### 4.1 Shape and meaning

`TensorflowPredict2D` returns a `float32` array:

```python
predictions.shape == (n_patches, 400)
predictions[i, j] == score for class j in patch i
```

- Each row corresponds to one patch of 2.048 seconds.
- Each column corresponds to one class, in the exact order of
  `metadata["classes"]`.
- Values are in `[0, 1]` because the output op is a sigmoid.
- The 400 classes are **independent binary decisions**. The output is not a
  softmax distribution.

### 4.2 Rows do not sum to 1

A softmax classifier would make each row sum to 1. This model does not. In a
30-second sample, the 400 scores in each row summed to roughly `2.4` on average.
On `album2.mp3`, the top-10 styles alone summed to about `2.0`.

This is expected. Do not apply softmax to the output, and do not interpret a
row as a probability distribution over genres.

If you need a normalized profile for visualization, normalize it explicitly and
label it as a **relative profile**, not as a probability.

### 4.3 Number of patches and timestamps

With the default `lastPatchMode="discard"`:

```text
n_frames  = 1 + ceil((n_samples - 256) / 256)
n_patches = 1 + floor((n_frames - 128) / 62)
```

Patch `i` starts at `i × 0.992 s` and covers 2.048 seconds, so its center is
approximately:

```text
t_i ≈ i × 0.992 + 1.024   seconds
```

Examples:

| Audio duration | Patches |
|---|---:|
| 10 s | 9 |
| 20 s | 19 |
| 30 s | 29 |
| 41.6 min | ~2,517 |
| 78.1 min | ~4,721 |

Notes:

- `patchHopSize=0` sets the hop equal to the patch size (128 frames = 2.048 s).
  This roughly halves the number of patches and is a good optimization when you
  only need aggregate track/album profiles. It changes the index-to-time
  mapping, so do not mix timestamps computed with different hop settings.
- `lastPatchMode="discard"` drops the final incomplete patch. For very short
  audio, ensure at least 2.048 seconds of signal or pad/repeat as appropriate.
- `lastBatchMode="same"` keeps the zero-padded final batch internally but removes
  the padding rows from the output. Keep this default.
- `batchSize` affects throughput and memory, not the scores. The frozen `.pb`
  uses a fixed batch size of 64; avoid `-1` with fixed-batch checkpoints.

---

## 5. How to interpret the output

### 5.1 Scores, not calibrated probabilities

A score of `0.538` does **not** mean:

- “53.8% of the track is Hard Bop”;
- “there is a 53.8% probability that the track is Hard Bop”;
- “Hard Bop is 53.8% of the genre mixture”.

It means that the sigmoid activation for `Jazz---Hard Bop`, averaged over the
patches, is `0.538`. The value is a **ranking/activation score**, not a
calibrated probability.

Reasons:

- The model is trained with a multi-label objective; each class has an
  independent sigmoid.
- Class priors and difficulty vary widely across the 400 classes.
- The track-level value is an average of per-patch scores.
- Training labels are release-level and noisy.
- No calibration step is included in the checkpoint.

For most applications, use relative rankings and top-k. If you need calibrated
probabilities or binary tags, calibrate on a labeled validation set from your own
collection.

### 5.2 Aggregation from patches to tracks and albums

**Track-level profile:**

```python
track_profile = patch_scores.mean(axis=0)   # (400,)
track_std = patch_scores.std(axis=0)        # (400,)
```

This is the approach used by the official Replicate demo (mean and standard
deviation through time) and by the notebook in this repository.

Useful alternatives:

| Aggregation | What it captures | When to use |
|---|---|---|
| `mean` | Overall tendency, duration-weighted | Default track/album profile |
| `std` | Temporal variation of a style | Intro/chorus changes, homogeneity |
| `max` | “Does this style appear anywhere?” | Localized sections, short style passages |
| `median` | Robust central tendency | Outlier sections, noisy patches |

Filter very low-energy patches (silence, gaps between tracks, fades) before
aggregating. A patch of silence can add noise or non-music scores and dilute the
profile.

**Album-level profile:**

- If tracks are separate files, compute one profile per track and average them:

  ```python
  album_profile = track_profiles.mean(axis=0)  # equal weight per track
  album_std = track_profiles.std(axis=0)
  ```

- If the album is a single audio file, averaging all patches gives a
  **duration-weighted** profile. A 15-minute track will dominate a 2-minute
  interlude.

- For heterogeneous albums or compilations, a mean profile can hide minority
  styles. Consider:
  - a vote over track-level top-1/top-3 parent genres;
  - reporting the top-2 or top-3 parent genres;
  - reporting the std/diversity across track profiles;
  - keeping the full track profiles for later analysis.

There is no album-level head. An “album genre” is an aggregation choice, not a
model output.

**Parent-genre profile:**

```python
parents = np.array([c.split("---", 1)[0] for c in classes])
```

To collapse 400 styles into the 15 parent genres, avoid a raw sum: `Electronic`
has 106 classes and `Children's` has 3, so the sum is biased toward parents with
more classes. Better options:

- `max` per parent: “the best matching style in that parent”;
- mean of the top-3 scores per parent;
- a calibrated mapping trained on your own labels.

**Duplicate style names:** 16 style names appear under two parent genres. If you
aggregate by style name, combine the two scores (for example with `max` or a
sum, depending on the question). If you aggregate by parent, keep them separate.

### 5.3 Worked example: `album2.mp3`

The notebook in this repository produced:

```text
Jazz---Hard Bop        0.538
Jazz---Bop             0.373
Jazz---Post Bop        0.295
Jazz---Cool Jazz       0.254
Jazz---Modal           0.225
Jazz---Contemporary    0.091
Jazz---Soul-Jazz       0.069
Jazz---Swing           0.058
Jazz---Easy Listening  0.049
Jazz---Free Jazz       0.037
```

Reading:

- All top-10 styles are Jazz. At the parent-genre level, **Jazz is
  unambiguous**.
- The exact style is ambiguous: Hard Bop is only `0.165` above Bop, and the
  top-5 are all closely related jazz subgenres.
- This is not a bug. Related styles overlap in the taxonomy and in the audio.
- For a robust label, use `Jazz`; for a fine-grained tag, store the top-3 rather
  than only the top-1.
- The top-10 sum is about `2.0`, which again shows that the scores are not a
  probability distribution.

### 5.4 Confidence heuristics

Because the scores are not calibrated, confidence must be estimated with
relative heuristics:

- **Margin:** `top1 - top2`. A small margin means the exact style is uncertain.
- **Entropy:** entropy of the normalized top-k scores. Higher entropy means more
  ambiguity.
- **Agreement:** for an album, the fraction of tracks whose top parent genre is
  the same.
- **Maximum score:** a very low maximum may indicate out-of-taxonomy audio, but
  this is not a formal unknown detector. There is no “unknown” class.

Do not use the absolute score as a calibrated confidence. A top-1 score of
`0.2` can be normal for a niche style, and a top-1 score of `0.6` does not mean
60% probability.

### 5.5 Metrics and scope

- The model covers only the **top 400 most popular Discogs styles**. Audio
  outside that taxonomy is forced into the closest available style; there is no
  “none of the above”.
- The receptive field is about **2.048 seconds**. The model captures local
  timbre, instrumentation, production texture, and some rhythmic/harmonic
  content. It does not model lyrics, long-term song form, verse/chorus
  structure, exact tempo/key, artist identity, or album continuity.
- Training labels are release-level. Compilations, multi-style albums, and
  reissues introduce label noise.
- The dataset is skewed toward Western, especially electronic and rock, music.
  The MAEST model card for the same Discogs20 dataset explicitly notes this
  overrepresentation. The 400-class distribution is also skewed: Electronic 106,
  Rock 91, while Brass & Military has 3 and Children's has 3.
- The reported metrics come from the authors' test setup, not from your
  collection. Validate on your own labeled subset before relying on absolute
  thresholds.
- Scores and embeddings from different checkpoints are not comparable. This
  includes `discogs-effnet-bs64-1` vs `discogs_release_embeddings-effnet-bs64-1`,
  and EffNet vs MAEST.

---

## 6. Common pitfalls

1. **Feeding release embeddings to the genre head.** The shapes match, but the
   embedding spaces do not. Use `discogs-effnet-bs64-1`.
2. **Applying softmax to the 400 scores.** The output is already sigmoid and
   multi-label; softmax changes the meaning.
3. **Using `0.5` as a universal threshold.** Many tracks never exceed 0.5. Use
   top-k or per-class thresholds calibrated on labeled data.
4. **Keeping only the top-1 style.** The top-1 can be an unstable subgenre. Keep
   the top-3 and the parent genre.
5. **Comparing absolute scores across tracks or models.** The scores are not
   calibrated; compare rankings, margins, and profiles.
6. **Summing style scores by parent without correcting for class count.**
   `Electronic` has 106 classes and `Children's` has 3; a raw sum is biased.
7. **Treating the model as an album model or a broad-genre model.** It is a
   patch-level style classifier; album and parent-genre outputs are aggregations.
8. **Feeding 44.1 kHz audio or custom mel spectrograms.** The pipeline expects
   16 kHz mono and performs its own 96-band log-mel extraction.
9. **Comparing Discogs styles directly with Spotify tags or another taxonomy.**
   The label spaces are different; build an explicit crosswalk.
10. **Ignoring low-energy patches.** Silence and gaps can distort a track or
    album profile.

---

## 7. Reference code

### 7.1 Official two-stage pipeline

Run from the `tests/` directory, or adjust the paths.

```python
import json
import numpy as np

from essentia.standard import (
    MonoLoader,
    TensorflowPredictEffnetDiscogs,
    TensorflowPredict2D,
)

AUDIO = "music/album2.mp3"
STYLE_EMB = "models/discogs-effnet-bs64-1.pb"
GENRE_HEAD = "models/genre_discogs400-discogs-effnet-1.pb"
META = "metadata.json"

audio = MonoLoader(
    filename=AUDIO,
    sampleRate=16000,
    resampleQuality=4,
)()

# 1) Embeddings from the STYLE model, not the release model.
embedding_model = TensorflowPredictEffnetDiscogs(
    graphFilename=STYLE_EMB,
    output="PartitionedCall:1",
)
embeddings = embedding_model(audio)          # (n_patches, 1280)

# 2) 400-class classifier head.
model = TensorflowPredict2D(
    graphFilename=GENRE_HEAD,
    input="serving_default_model_Placeholder",
    output="PartitionedCall:0",
)
patch_scores = model(embeddings)             # (n_patches, 400)

# 3) Track/album profile.
profile = patch_scores.mean(axis=0)          # (400,)
profile_std = patch_scores.std(axis=0)       # (400,)

with open(META, encoding="utf-8") as f:
    classes = json.load(f)["classes"]

top = np.argsort(profile)[::-1][:10]
for i in top:
    print(f"{classes[i]:40s} mean={profile[i]:.3f} std={profile_std[i]:.3f}")
```

### 7.2 Direct classifier (scores only)

If you do not need the 1280-d embeddings, the head is redundant:

```python
classifier = TensorflowPredictEffnetDiscogs(
    graphFilename="models/discogs-effnet-bs64-1.pb",
    output="PartitionedCall:0",
)
patch_scores = classifier(audio)   # (n_patches, 400)
```

This produces the same 400 scores (verified to float precision) and avoids
loading the separate head.

### 7.3 Parent-genre profile

```python
parents = np.array([c.split("---", 1)[0] for c in classes])

# Max per parent: robust to the number of classes per parent.
parent_max = {
    parent: float(profile[parents == parent].max())
    for parent in np.unique(parents)
}

# Alternative: mean of the top-3 styles within each parent.
def topk_mean(values, k=3):
    return float(np.sort(values)[-k:].mean())

parent_top3 = {
    parent: topk_mean(profile[parents == parent], k=3)
    for parent in np.unique(parents)
}

print(sorted(parent_max.items(), key=lambda item: -item[1])[:5])
```

Avoid replacing `max`/`topk_mean` with a raw `sum` unless you explicitly correct
for the number of classes in each parent.

### 7.4 Album profile from separate tracks

```python
track_profiles = np.stack([p.mean(axis=0) for p in per_track_patch_scores])

album_profile = track_profiles.mean(axis=0)   # equal weight per track
album_std = track_profiles.std(axis=0)
```

If the album is one continuous file, `patch_scores.mean(axis=0)` is the
duration-weighted equivalent.

### 7.5 Aggregate-only optimization

For album-level profiles where temporal resolution is not needed:

```python
embedding_model = TensorflowPredictEffnetDiscogs(
    graphFilename="models/discogs-effnet-bs64-1.pb",
    output="PartitionedCall:1",
    patchHopSize=0,   # hop = 128 frames = 2.048 s
)
embeddings = embedding_model(audio)
```

This roughly halves the number of patches. Recompute the patch-to-time mapping if
you use `patchHopSize=0`.

---

## 8. Recommended use in this repository

The repository has two different embedding models, and they serve different
purposes:

| Goal | Model | Output |
|---|---|---|
| Music map / similarity between releases or albums | `discogs_release_embeddings-effnet-bs64-1` | 1280-d release embeddings |
| Genre/style profiles | `discogs-effnet-bs64-1` + `genre_discogs400` | 400 sigmoid scores per patch |

Recommended pipeline:

1. **Map pass:** compute release embeddings for each track/album with
   `discogs_release_embeddings-effnet-bs64-1` and use them for the geometric
   layout or similarity search.
2. **Genre pass:** compute style embeddings with `discogs-effnet-bs64-1`, then
   the 400 scores with the genre head.
3. **Store per track:**
   - `profile_400`: mean score per style;
   - `parent_profile_15`: max or top-3 mean per parent genre;
   - `top_styles`: top-5 `(class, score)`;
   - `top_parents`: top-3 parent genres;
   - `margin`: top-1 minus top-2 style score;
   - `n_patches`, duration, and maybe `std` per style.
4. **Store per album:**
   - equal-weight mean of track profiles if tracks are separate;
   - duration-weighted mean of patches if the album is a single file;
   - std/entropy across track profiles as a diversity descriptor;
   - top parent genres and, for heterogeneous albums, a “mixed” flag.
5. **Visualize:**
   - color points by top parent genre;
   - use margin or track agreement for opacity/size;
   - show top-3 styles in tooltips;
   - do not force a single genre on a clearly mixed album.
6. **Validate:**
   - label a small subset of your collection;
   - compare `mean` vs `max` aggregation;
   - choose per-class or parent-level thresholds;
   - compare EffNet with a MAEST variant if accuracy is critical.

### 8.1 Model alternatives

- `genre_discogs400-discogs-maest-5s-pw`, `-10s-pw`, `-20s-pw`, `-30s-pw`:
  transformer-based models with longer context (5–30 s). They are newer and
  heavier; compare them on your data before switching.
- `genre_discogs519`: 519 styles from the Discogs taxonomy; currently MAEST-based.
  Useful if your collection contains styles outside the top-400.
- Do not mix the EffNet genre head with MAEST embeddings. Use the matching
  embedding model and classification head.
- The `discogs-effnet-bsdynamic-1.onnx` model supports dynamic batch sizes if
  that is important for your inference setup.

### 8.2 Licensing

The MTG models are released under CC BY-NC-SA 4.0: non-commercial use with
attribution and share-alike. Commercial use requires a separate license from
MTG. Check the model license before redistributing weights or building a
commercial service around them.

---

## 9. Metadata and taxonomy reference

### 9.1 Metadata fields

| Field | Value / meaning |
|---|---|
| `name` | Genre Discogs400 |
| `type` | Music genre classification |
| `version` | 1 |
| `release_date` | 2023-05-04 |
| `framework` | TensorFlow 2.8.0 |
| `classes` | 400 ordered `Genre---Style` strings |
| `model_types` | `frozen_model`, `SavedModel`, `onnx` |
| `dataset.name` | Discogs-4M (unreleased) |
| `dataset.size` | 4M full tracks (3.3M used) |
| `dataset.metrics` | ROC-AUC 0.95417; PR-AUC 0.20629 |
| `schema.inputs[0]` | `serving_default_model_Placeholder`, shape `[batch_size, 1280]` |
| `schema.outputs[0]` | `PartitionedCall:0`, shape `[batch_size, 400]`, op `Sigmoid` |
| `inference.sample_rate` | 16000 |
| `inference.algorithm` | `TensorflowPredict2D` |
| `inference.embedding_model` | `discogs-effnet-bs64-1` |
| `citation` | Alonso-Jiménez et al., ISMIR 2022 |

### 9.2 Class-count distribution

The 400 classes are 400 `(parent genre, style)` pairs, but only 384 unique style
names: 16 style names appear under two parent genres.

| Parent genre | Classes |
|---|---:|
| Electronic | 106 |
| Rock | 91 |
| Latin | 35 |
| Folk, World, & Country | 27 |
| Hip Hop | 26 |
| Jazz | 25 |
| Pop | 16 |
| Funk / Soul | 15 |
| Classical | 13 |
| Non-Music | 13 |
| Blues | 12 |
| Reggae | 11 |
| Stage & Screen | 4 |
| Brass & Military | 3 |
| Children's | 3 |

Electronic and Rock together account for 197 of 400 classes (about 49%). This is
a property of the top-400 style selection and the Discogs catalog, not a
balanced genre taxonomy.

### 9.3 Duplicate style names

| Style | Parent genres |
|---|---|
| Rhythm & Blues | Blues; Funk / Soul |
| Disco | Electronic; Funk / Soul |
| Dub | Electronic; Reggae |
| Electro | Electronic; Hip Hop |
| Experimental | Electronic; Rock |
| Grime | Electronic; Hip Hop |
| Hardcore | Electronic; Rock |
| Industrial | Electronic; Rock |
| Neofolk | Electronic; Rock |
| New Wave | Electronic; Rock |
| Noise | Electronic; Rock |
| Trip Hop | Electronic; Hip Hop |
| Gospel | Folk, World, & Country; Funk / Soul |
| Afrobeat | Funk / Soul; Jazz |
| Parody | Pop; Rock |
| Ska | Reggae; Rock |

If you collapse to style names, decide explicitly how to combine the duplicate
parent entries.

### 9.4 Class-name parsing

Class names use exactly three hyphens as the separator:

```python
parent, style = class_name.split("---", 1)
```

Style names themselves may contain single hyphens (`Neo-Classical`,
`Drum n Bass`), slashes (`Funk / Soul`), ampersands, apostrophes, and Unicode
characters (`Laïkó`, `Séga`, `Éntekhno`, `Musique Concrète`, `Kayōkyoku`,
`Yé-Yé`). Load the JSON as UTF-8 and do not normalize the strings unless you
also update your lookup tables.

---

## 10. References

- Essentia models — Genre Discogs400:
  <https://essentia.upf.edu/models.html#genre-discogs400>
- Model metadata:
  <https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json>
- Embedding model metadata:
  <https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.json>
- `TensorflowPredict2D` reference:
  <https://essentia.upf.edu/reference/std_TensorflowPredict2D.html>
- `TensorflowPredictEffnetDiscogs` reference:
  <https://essentia.upf.edu/reference/std_TensorflowPredictEffnetDiscogs.html>
- Essentia tutorial: auto-tagging, classification, embeddings:
  <https://essentia.upf.edu/tutorial_tensorflow_auto-tagging_classification_embeddings.html>
- Official EffNet-Discogs demo:
  <https://replicate.com/mtg/effnet-discogs>
- Alonso-Jiménez, Serra, Bogdanov, “Music Representation Learning Based on
  Editorial Metadata from Discogs”, ISMIR 2022:
  <https://archives.ismir.net/ismir2022/paper/000099.pdf>
- Alonso-Jiménez, Serra, Bogdanov, “Efficient Supervised Training of Audio
  Transformers for Music Representation Learning”, ISMIR 2023:
  <https://arxiv.org/abs/2309.16418>
- Model license:
  <https://essentia.upf.edu/models/LICENSE>

---

## 11. Quick sanity checks

Use these checks when integrating or debugging the model:

- **Output shape:** `(n_patches, 400)`.
- **Class count:** `len(metadata["classes"]) == 400`.
- **Value range:** all values in `[0, 1]`.
- **Rows do not sum to 1:** a row sum around 2–3 is normal; do not apply softmax.
- **Patch count:** a 30 s clip should produce about 29 patches.
- **Embedding model:** confirm `discogs-effnet-bs64-1`, not the release model.
- **Node names:** head input `serving_default_model_Placeholder`, head output
  `PartitionedCall:0`; embedding output `PartitionedCall:1`.
- **Aggregation:** aggregate before comparing tracks/albums; a single patch is
  not a track-level prediction.
- **Thresholds:** do not evaluate with a fixed 0.5 cutoff without calibration.
