# Discogs-EffNet Embeddings — Model and Algorithm Notes

Reference notes for the Discogs-EffNet embedding extractor used in
`tests/music-embedding.ipynb`.

- **Checkpoint in use:** `discogs_release_embeddings-effnet-bs64-1.pb`
- **Essentia algorithm:** `TensorflowPredictEffnetDiscogs`
- **Paper:** Alonso-Jiménez, Serra, Bogdanov, *Music Representation Learning
  Based on Editorial Metadata from Discogs*, ISMIR 2022.
- **Verified against:** Essentia 2.1b6.dev1389, model JSON v1 (2022-06-15),
  Essentia source at `v2.1_beta5-1555-g33108c70`.

---

## 1. TL;DR

| Item | Value |
|---|---|
| Backbone | EfficientNet-B0 (EfficientNet v1, B0 configuration) |
| Input | 16 kHz mono audio → log-mel patches of 128 frames × 96 bands |
| Patch duration | 2.048 s |
| Patch hop (default) | 0.992 s (~51.6% overlap) |
| Prediction rate | 1.008 patches/s |
| Embedding size | 1280 floats per patch |
| Output shape | `[n_patches, 1280]` — **not** one vector per track/album |
| Training objective | COLA-style contrastive learning, release-level positives |
| Downstream similarity | Cosine similarity on L2-normalized vectors |

The model is **patch-level**: it has no notion of song, album, or temporal
order beyond a 2-second window. Any track- or album-level representation is
obtained by aggregating the per-patch embeddings (see §6).

---

## 2. Architecture and training

### 2.1 Architecture

The checkpoint follows the Discogs-EffNet family described in the ISMIR 2022
paper:

| Component | Detail |
|---|---|
| Encoder | EfficientNet v1, B0 configuration |
| Input representation | 2-second patches of log-mel spectrograms with 96 bands (MusiCNN parametrization) |
| Embedding layer | Flattened output of the last convolutional block → **1280 units** |
| Projection head | Fully connected layer with **512 units**, followed by normalization and `tanh` (used only for contrastive training) |
| Similarity | Bilinear similarity `aᵀ B p` |
| Loss | Categorical cross-entropy over anchor/positive pairs in the batch |

The 512-d projection is the contrastive head used to compute the bilinear
similarity during training. Essentia marks the 1280-d embedding layer as the
recommended output for downstream tasks.

### 2.2 Training data and objective

The models were trained on an in-house audio collection matched against
Discogs editorial metadata.

| Item | Detail |
|---|---|
| Audio collection | ~4 million tracks matched to Discogs releases |
| Tracks in more than one release | 58.2% (remasters, reissues, compilations, …) |
| Release association | Anchor and positive share at least one Discogs release |
| Release pairs used | ~846K pairs covering ~2.0M tracks |
| Release training time | ~21 h |
| Release validation accuracy | 35.7% top-1 on the pair-identification task (Table 1 of the paper) |

The release model was trained so that patches from tracks belonging to the
same release are close in embedding space. This is why averaging embeddings
across an album is coherent with the training objective — and also why
different albums by the same artist or with shared production may end up
close.

Other checkpoints in the same family were trained with different positive
pairs: `discogs_track_embeddings`, `discogs_artist_embeddings`,
`discogs_label_embeddings`, and `discogs_multi_embeddings` (multi-task).
Each lives in its own embedding space; **do not mix vectors from different
checkpoints**.

### 2.3 Model schema

From `discogs_release_embeddings-effnet-bs64-1.json`:

| Node | Shape per patch | Purpose |
|---|---|---|
| `PartitionedCall:1` | `[1280]` | **Embeddings** (recommended output) |
| `PartitionedCall:0` | `[512]` | Release-similarity projection (contrastive head) |

For comparison, the style-classification checkpoint `discogs-effnet-bs64-1`
has the same 1280-d embedding layer but its `PartitionedCall:0` is a
`[400]` sigmoid output over Discogs music styles.

---

## 3. Inference pipeline inside `TensorflowPredictEffnetDiscogs`

The algorithm is a composite that performs framing, mel extraction, and patch
creation internally. The signal must already be 16 kHz mono (use `MonoLoader`).
The preprocessing parameters below are hardcoded in the C++ source to match the
training setup; they are not exposed as algorithm parameters.

| Stage | Detail |
|---|---|
| Resampling | Mono, 16 kHz (`MonoLoader` recommended) |
| Framing | 512 samples per frame (~32 ms), hop 256 samples (~16 ms) |
| Frame rate | 62.5 frames/s |
| Mel-spectrogram | 96 bands, Slaney mel scale, linear weighting, unit-triangular normalization, `log10` compression (shift 1, scale 10000) |
| Patch | 128 consecutive frames = **2.048 s** |
| Patch hop | 62 frames = **0.992 s** by default |
| Overlap | 66 of 128 frames ≈ **51.6%** |
| Batching | 64 patches per TensorFlow session (fixed batch size of the frozen graph) |
| Output | One row of 1280 floats per patch |

Flow:

```text
audio (16 kHz)
  └─► frames 512/256 (62.5 fps)
        └─► log-mel 96 bands
              └─► patches 128 frames (2.048 s)
                    └─► batches of 64
                          └─► TensorFlow graph
                                └─► [n_patches, 1280]
```

### 3.1 Timestamp of each patch

Patch `i` starts at `i × 0.992 s` and covers 2.048 s, so its center is
approximately:

```text
t_i ≈ i × 0.992 + 1.024   seconds
```

### 3.2 Number of patches

With the default `lastPatchMode="discard"`:

```text
n_frames  = 1 + ceil((n_samples - 256) / 256)
n_patches = 1 + floor((n_frames - 128) / 62)
```

The last incomplete patch is dropped. The final TensorFlow batch is zero-padded
when needed (`lastBatchMode="same"`) and the padding rows are removed from the
output, so `n_patches` reflects only real audio.

Measured/calculated examples:

| Audio | Duration | Patches |
|---|---|---|
| `tests/music/album.mp3` | 41.6 min | ≈ 2,517 |
| `tests/music/album2.mp3` | 78.1 min | ≈ 4,721 |
| 10 s excerpt | 10 s | 9 |
| 20 s excerpt | 20 s | 19 |
| 40 s excerpt | 40 s | 39 |

---

## 4. Algorithm parameters

From the `TensorflowPredictEffnetDiscogs` reference and C++ header:

| Parameter | Default | Notes |
|---|---|---|
| `graphFilename` | `""` | Path to the `.pb` frozen graph |
| `savedModel` | `""` | Optional SavedModel directory; overrides `graphFilename` |
| `input` | `serving_default_melspectrogram` | Input node name in the graph |
| `output` | `PartitionedCall` | Must be set to `PartitionedCall:1` for embeddings |
| `patchSize` | `128` | Frames per patch; must match the checkpoint |
| `patchHopSize` | `62` | Frames between patch starts; `0` means no overlap (hop = `patchSize`) |
| `batchSize` | `64` | Patches per TensorFlow session; `-1`/`0` accumulates all patches (may not be supported by fixed-batch checkpoints) |
| `lastPatchMode` | `discard` | `discard` drops the final incomplete patch; `repeat` repeats frames to fill it |
| `lastBatchMode` | `same` | `same` zero-pads the last batch and returns only real patches; `zeros` keeps padding; `discard` drops it |

Practical notes:

- `batchSize` affects throughput and memory, not the embedding values; inference
  is deterministic per patch.
- Changing `patchSize` breaks the checkpoint contract. Use `patchHopSize` to
  control temporal resolution.
- **Do not use `patchHopSize=0` with `essentia-tensorflow==2.1b6.dev1389`.**
  Measured on 2026-12-03: it returns only whole 64-patch batches and silently
  discards the remainder, so any track below ~131 s yields zero patches (the
  models raise `cannot convert argument VECTOR_REAL to MATRIX_REAL`) and longer
  tracks keep only 131 s per full batch. Use `patchHopSize=128` (2.048 s,
  non-overlapping): it returns every patch, keeps the whole track, and is
  ~2.5x faster than the default 62. Track-vector cosine against hop 62 was
  ≥ 0.999 on real tracks.
- `lastBatchMode=same` is documented but does not prevent the loss above in
  this build; verify patch counts against track duration.

Recommended pipeline:

```python
MonoLoader(sampleRate=16000, resampleQuality=4) >> TensorflowPredictEffnetDiscogs
```

---

## 5. Output and interpretation

### 5.1 What the output is

`model(audio)` returns a `float32` array of shape `[n_patches, 1280]`. Each row
describes a 2.048-second window, not the whole track and not the whole album.

### 5.2 How to read the numbers

- **Individual dimensions have no semantic meaning.** There is no “energy”,
  “genre”, or “instrument” axis. The space is a learned latent space, and only
  relative geometry (distances/angles) is meaningful.
- **The values are not probabilities.** Unlike `PartitionedCall:0` of the style
  classifier, the 1280-d embeddings are raw features.
- **Use cosine similarity** (or Euclidean distance on L2-normalized vectors).
  This is the standard metric for these embeddings and the one used by
  cosine.club.
- **Do not compare embeddings across checkpoints.** The release, artist, label,
  track, multi, and style models each define a different space.

### 5.3 Sanity checks measured on this repository's audio

Computed with 20-second excerpts, per-patch L2 normalization, and cosine
similarity:

| Comparison | Cosine |
|---|---|
| First 19 patches of a 20 s vs. 40 s excerpt | identical (max abs diff = 0.0) |
| Patches within the same track (average pairwise) | 0.68–0.88 (album excerpts: 0.82–0.88) |
| `album2.mp3` vs. `album2-c.mp3` | 1.000 (same audio) |
| `album.mp3` vs. `album2.mp3` (album means) | 0.264 |
| `album2.mp3` vs. `song.mp3` (album means) | 0.410 |
| `album.mp3` vs. `song.mp3` (album means) | 0.684 |

These numbers are illustrative, not thresholds: absolute cosine values depend
on the track, the excerpt, and the aggregation. Use relative comparisons.

The first row also demonstrates that the model is strictly patch-local:
feeding a longer signal does not change the embeddings of earlier patches.

---

## 6. Aggregation: from patches to tracks and albums

### 6.1 Per-track embedding

```python
import numpy as np
from essentia.standard import MonoLoader, TensorflowPredictEffnetDiscogs

audio = MonoLoader(
    filename="music/album.mp3",
    sampleRate=16000,
    resampleQuality=4,
)()

model = TensorflowPredictEffnetDiscogs(
    graphFilename="models/discogs_release_embeddings-effnet-bs64-1.pb",
    output="PartitionedCall:1",
)

patches = model(audio)                                  # (n_patches, 1280)
patches /= np.linalg.norm(patches, axis=1, keepdims=True)
track_embedding = patches.mean(axis=0)                  # (1280,)
track_embedding /= np.linalg.norm(track_embedding)
```

Per-patch normalization is optional but recommended: it prevents patches with
larger magnitude from dominating the mean.

### 6.2 Album embedding

Two choices, with different weighting:

| Strategy | Weight of each track |
|---|---|
| Mean of track embeddings | Equal per track |
| Mean of all patches across the album | Proportional to track duration |

```python
album_embedding = np.mean(track_embeddings, axis=0)     # one vote per track
album_embedding /= np.linalg.norm(album_embedding)
```

Prefer the first option when track lengths vary substantially (e.g., a 15-minute
track next to 2-minute interludes). For albums with similar track lengths, the
two are almost equivalent.

For a whole-album file (as in `tests/music/album*.mp3`), processing the file
in one pass and averaging its patches is the duration-weighted variant. It is
also the simplest pipeline: no track boundaries are required, and no
information is lost if the patch matrix is kept.

### 6.3 About appending the standard deviation

There are two different standard deviations:

- **Across patches within a track:** measures intra-track variation (intro vs.
  chorus, texture changes). It is not album diversity.
- **Across track embeddings within an album:** measures album homogeneity.

Concatenating `mean` + `std` doubles the dimensionality to 2560. The two blocks
have very different scales, so cosine similarity becomes dominated by the mean
block unless each block is standardized or weighted explicitly. With only a
handful of tracks per album, a 1280-d `std` is also very noisy.

Recommendation: use the `std` as a **separate descriptor** (e.g., to color a
map by album homogeneity) rather than mixing it into the similarity vector. If
it must be concatenated, scale both blocks and validate the choice with a
retrieval experiment.

---

## 7. What the model captures — and what it does not

**Captures:**

- Timbre, instrumentation, production style, and sound texture.
- Local rhythmic and harmonic content within a ~2-second window.
- Similarity relationships learned from Discogs release metadata: tracks from
  the same release tend to be close.

**Does not capture:**

- Lyrics or vocal content.
- Long-term melody, song form, or section structure (verse/chorus).
- Exact tempo, key, or harmonic progression as symbolic information.
- Track or album identity as a single output: there is no track-level head.

The 2-second receptive field and the mel-spectrogram representation are the
main reasons for these limits. Two tracks with similar local texture but
different structure can be close; that is expected behavior, not a bug.

---

## 8. Usage in this repository

### 8.1 Model files

Located in `tests/models/`:

| File | Size | Role |
|---|---|---|
| `discogs_release_embeddings-effnet-bs64-1.pb` | 18,993,367 B | Release-contrastive embedding model (used in the notebook) |
| `discogs_release_embeddings-effnet-bs64-1.json` | 2,197 B | Metadata and output schema |
| `discogs-effnet-bs64-1.pb` | 18,366,619 B | Style-classification checkpoint (also exposes 1280-d embeddings) |
| `genre_discogs400-discogs-effnet-1.pb` | 2,057,977 B | Genre head (400 Discogs styles) on top of the 1280-d embeddings |

### 8.2 Download commands

From WSL, in the `tests/` directory:

```bash
cd models
wget https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs_release_embeddings-effnet-bs64-1.pb
wget https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs_release_embeddings-effnet-bs64-1.json
```

From PowerShell, in the repository root:

```powershell
Invoke-WebRequest -Uri "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs_release_embeddings-effnet-bs64-1.pb" -OutFile "tests\models\discogs_release_embeddings-effnet-bs64-1.pb"
Invoke-WebRequest -Uri "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs_release_embeddings-effnet-bs64-1.json" -OutFile "tests\models\discogs_release_embeddings-effnet-bs64-1.json"
```

### 8.3 Notebook snippet

`tests/music-embedding.ipynb` runs from `tests/`, so paths are relative to that
directory:

```python
from essentia.standard import MonoLoader, TensorflowPredictEffnetDiscogs

audio = MonoLoader(
    filename="music/album.mp3",
    sampleRate=16000,
    resampleQuality=4,
)()

model = TensorflowPredictEffnetDiscogs(
    graphFilename="models/discogs_release_embeddings-effnet-bs64-1.pb",
    output="PartitionedCall:1",
)

embeddings = model(audio)   # (n_patches, 1280)
```

### 8.4 Metadata JSON

The `.json` file describes the checkpoint and is useful for automation:

- `schema.inputs[0].shape`: `[64, 128, 96]` → `[batch, frames, mel bands]`.
- `schema.outputs`: node names, shapes, and `output_purpose`
  (`embeddings` vs. `predictions`).
- `inference.sample_rate`: `16000`.
- `inference.algorithm`: `TensorflowPredictEffnetDiscogs`.
- `classes`: empty for the embedding models; populated for classifiers.

### 8.5 Related checkpoints

- `discogs-effnet-bs64-1.pb` — style classifier. Its `PartitionedCall:1`
  provides 1280-d embeddings; `PartitionedCall:0` provides 400 style
  probabilities.
- `genre_discogs400-discogs-effnet-1.pb` — classification head for
  `TensorflowPredict2D`:
  - input node: `serving_default_model_Placeholder`, shape `[batch, 1280]`
  - output node: `PartitionedCall:0`, shape `[batch, 400]`, sigmoid

Each of these models defines its own embedding space. Keep them separate.

---

## 9. Practical checklist

- Always resample to 16 kHz mono before inference.
- Do not manually split songs into fragments: the algorithm already extracts
  2-second patches, and manual cuts discard the final partial patch at every
  boundary.
- Use `patchHopSize=128` when only an aggregate (track/album mean) is needed:
  non-overlapping 2.048 s patches, ~2.5x faster than the default 62 and no
  patch lost. Never use `0` on this Essentia build (it drops partial batches).
- L2-normalize patches before averaging if every patch should contribute
  equally to the direction of the mean.
- Consider filtering very low-energy patches (silence, gaps between tracks,
  hidden tracks) before aggregating.
- Check for duplicate audio files: in this repository, `album2.mp3` and
  `album2-c.mp3` are the same recording (cosine 1.000), so including both would
  double-weight that album.
- Keep the per-patch matrix (or per-minute means) if track-level analysis may
  be needed later; it can be sliced once track boundaries are known.
- Compare embeddings with cosine similarity, within the same checkpoint.
- GPU/CUDA warnings from TensorFlow are harmless when running on CPU.

---

## 10. References

- Essentia models: <https://essentia.upf.edu/models.html>
- Using machine learning models: <https://essentia.upf.edu/machine_learning.html>
- `TensorflowPredictEffnetDiscogs` reference:
  <https://essentia.upf.edu/reference/std_TensorflowPredictEffnetDiscogs.html>
- `TensorflowInputMusiCNN` reference:
  <https://essentia.upf.edu/reference/std_TensorflowInputMusiCNN.html>
- Model metadata:
  <https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs_release_embeddings-effnet-bs64-1.json>
- Paper: P. Alonso-Jiménez, X. Serra, D. Bogdanov, “Music Representation
  Learning Based on Editorial Metadata from Discogs”, ISMIR 2022.
  <https://doi.org/10.5281/zenodo.7316790>
- COLA: A. Saeed, D. Grangier, N. Zeghidour, “Contrastive Learning of
  General-Purpose Audio Representations”, ICASSP 2021.
- Essentia tutorial on auto-tagging, classification, and embeddings:
  <https://essentia.upf.edu/tutorial_tensorflow_auto-tagging_classification_embeddings.html>
- cosine.club (music similarity using Discogs-EffNet embeddings):
  <https://cosine.club/>
