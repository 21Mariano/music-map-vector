# Clustering and the 2D Map

How ~10,000 album vectors become clusters, and how the same albums become a 2D
picture. Clustering runs in the embedding space; UMAP only draws the map.

**Status: Partially decided.** Clustering input and UMAP's role are settled (D8).
PCA size (O7), algorithm and hyperparameters (O8), and UMAP parameters (O9) are
Open.

---

## Decision

| Layer | Decision |
|---|---|
| Clustering input | Album embedding space, optionally after PCA |
| Clustering input, never | UMAP coordinates |
| Matrix | `N × 1280`, one L2-normalized row per album ([`./04-embeddings.md`](./04-embeddings.md)) |
| Metric | Cosine; on unit vectors, Euclidean ranks identically |
| PCA | Optional preprocessing — a candidate, not a requirement; component count **Open** (O7) |
| Algorithm | **Open** (O8): K-Means, GMM, DBSCAN, HDBSCAN, Agglomerative |
| 2D map | UMAP on the album matrix or its PCA space; **parameters Open** (O9) |
| Cluster meaning | A region of the embedding space, not a genre (D11) |

Two independent structures come out of this stage: a cluster assignment, which
groups albums by geometry, and the labels from
[`./05-genre-labels.md`](./05-genre-labels.md), which describe style. Neither is
derived from the other.

## Matrix assembly

```text
X ∈ R^(N×1280)      row i = album vector, L2-normalized
```

- **Rows.** One per album that has a vector. An album with no successfully
  embedded track has no vector and is excluded — this is album-level exclusion,
  not row imputation. Report `N` with the result: it can be below 10,000.
- **Partial albums.** Included under the working assumption in
  [`./04-embeddings.md`](./04-embeddings.md), with the contributing track count
  stored. Whether a minimum track count applies is Open.
- **Duplicates.** Dedupe upstream ([`./02-dataset.md`](./02-dataset.md)). A reissue
  that survives as its own row becomes a near-twin point: it inflates local
  density, pulls centroids, and can create a false micro-cluster in UMAP.
- **Magnitude.** After L2 normalization every row has norm 1, so only direction
  carries information. The norm of the unnormalized mean shrinks as an album's
  tracks diverge; that coherence signal is already the diversity scalar (D7), not
  a clustering feature.
- **Scaling.** No per-dimension standardization. Row L2 plus cosine is the settled
  geometry (D5); z-scoring each dimension reweights it by inverse variance and
  produces a different space. If it is tested, it is an experiment with its own
  evaluation, not a preprocessing default.
- **Cosine vs Euclidean.** On unit vectors
  `||a − b||² = 2 − 2·(a · b)`, so the two metrics rank neighbors identically.
  The metric is not a free parameter on this matrix.

## PCA

1280 dimensions is high for centroid-based methods: distances concentrate, and
extra dimensions add noise as well as signal. PCA is a **candidate** preprocessing
step — the pipeline can cluster on the full space.

The candidate set is 64, 128, 256, or 512 components (brief §8). Selection uses
three signals, none sufficient alone:

| Signal | Tells you | Blind spot |
|---|---|---|
| Variance explained | How much of the 1280-d geometry the projection keeps | A high-variance direction need not separate styles musically |
| Cluster stability | Whether assignments survive seeds, subsamples, and PCA sizes | Stable clusters can be stably wrong |
| Musical coherence | Whether representative albums of a cluster belong together | Manual inspection samples the result; it does not prove it |

Notes:

- Fit PCA once on the album matrix and persist the components and explained
  variance beside the reduced matrix ([`./01-pipeline.md`](./01-pipeline.md) stage
  11). There is no train/test split: the projection is unsupervised and is fitted
  on the same albums that are clustered.
- PCA without whitening is an orthogonal projection, so Euclidean distances in
  the projected space approximate full-space distances up to the discarded
  components. Whitening rescales each component to unit variance and breaks the
  correspondence with cosine — the same objection as per-dimension
  standardization. If whitening is tried, it is a separate experiment.
- The exact size is **Open** (O7 in [`./09-decisions.md`](./09-decisions.md)).

## Algorithms

The comparison set from brief §9. All of them are candidates; the choice is
**Open** (O8).

| Algorithm | Assumption | Strengths | Limits | Needs |
|---|---|---|---|---|
| K-Means | Clusters are roughly spherical, similar in size, and summarized by a centroid | Fast at 10k; simple; assigns every album | `k` chosen up front; convex, isotropic clusters assumed; outliers pull centroids | `k`, metric, initialization and seeds |
| GMM | Data are drawn from a mixture of Gaussians | Soft membership; covariance models elongated clusters | Assumes Gaussian components; sensitive to initialization and covariance regularization; `k` needed | `k`, covariance type, initialization |
| DBSCAN | Clusters are dense regions separated by sparse space | Arbitrary shapes; explicit noise label | One global density threshold; clusters of different densities are missed; density is hard to estimate in 1280-d | `eps`, `min_samples` |
| HDBSCAN | The same density model holds at several density levels | Varying densities; no global `eps`; noise label | Density assumptions still apply; high-dimensional density is unstable; noise points are left unassigned | `min_cluster_size`, `min_samples` |
| Agglomerative | A hierarchy of merges reflects nested structure | One run gives several granularities; no `k` until the cut | About 5×10⁷ pairwise distances at 10k albums; early merges are never undone; linkage and metric shape the result | linkage, metric, cut level (`k` or distance) |

Output type matters downstream: centroid methods assign every album (GMM also
gives a membership score), while density methods can leave albums unassigned as
noise. The persisted assignment already reserves a noise label and an optional
membership score ([`./01-pipeline.md`](./01-pipeline.md) stage 12).

Compare algorithms on the 500-album clustering stage before the full run (D12):
sweeps are cheaper there and no less informative.

## Evaluation

Internal metrics describe geometry only. They cannot say whether a cluster is
musically coherent.

| Metric | Rewards | Blind spot |
|---|---|---|
| Silhouette | Separation relative to cohesion, per point; range −1 to 1 | Favors compact convex clusters; penalizes density-shaped ones; quadratic cost |
| Davies-Bouldin | Low within-cluster to between-cluster ratio; lower is better | Centroid-based; assumes roughly spherical clusters; outlier-sensitive |
| Calinski-Harabasz | High between-cluster to within-cluster variance ratio; higher is better | Favors convex clusters; no absolute scale |

Two cautions:

- **Coverage differs.** Silhouette on noise-excluded points is not comparable to
  Silhouette on a K-Means partition of every album. Compare algorithms on the same
  evaluated set, or state the coverage.
- **Metrics alone are insufficient.** A high score can split one style for
  geometric reasons, and a lower score can reflect a real but non-spherical
  musical region.

Musical inspection is part of evaluation, not a formality: sample representative
albums and check that they belong together by ear and by metadata.

## Cluster interpretation

Interpretation consumes two persisted artifacts: the cluster assignment and the
album labels from [`./05-genre-labels.md`](./05-genre-labels.md).

Report per cluster:

| Field | Why |
|---|---|
| Size and share of `N` | A cluster that holds 3% of the catalog is a different finding from one that holds 30% |
| Dominant parent genres and styles | The descriptive profile; a rank, not a single label |
| Representative albums near the centroid | What the cluster is “about” |
| Representative albums at the periphery | Internal diversity and boundary cases |
| Mean diversity scalar | Whether the cluster is homogeneous or a bundle of related regions |

Periphery examples are not optional. Centroid-near albums alone make every
cluster look coherent, which is exactly the bias brief §10 asks to avoid.

Rules:

- A cluster gets a **profile**, never a single genre. “Mostly Rock with Blues Rock
  and Psychedelic Rock” is a valid description; “Rock” as an identity is not.
- A style can span several clusters, and two clusters can both be mostly Rock with
  different musical character (D11). That is expected, not a clustering failure.
- Interpretation is descriptive. It does not feed back into the assignment.

The rule that decides which styles count as “dominant” — for example a minimum
share of cluster albums whose labels include the parent — is **Open** (O17); it
reuses the label set fixed by O5/O6.

## UMAP

UMAP turns the album space into coordinates for drawing:

```text
X ∈ R^(N×1280)  or  PCA(X) ∈ R^(N×k)   ──►   Z ∈ R^(N×2)
```

- **Never the clustering input.** Clustering runs before the projection and on the
  embedding space (D8). Feeding UMAP coordinates to a clusterer would cluster the
  drawing, not the music.
- **No musical meaning in the axes.** `x` and `y` are arbitrary coordinates. The
  map is a picture of neighborhood relations, not a measured space.
- **Local over global.** UMAP preserves local neighborhoods better than global
  distances; two far-apart regions on screen are not “that far apart” musically
  (brief §11).
- **Parameters.** `n_neighbors`, `min_dist`, metric, and seed are **Open** (O9).
  Layout stability across seeds and parameter values is the evaluation criterion.
- **Input space.** The album matrix or its PCA projection are both viable; using
  the same reduced space as clustering keeps the picture and the assignment
  describing one geometry. Not decided (O9).
- **Persistence.** Coordinates are computed once and stored
  ([`./01-pipeline.md`](./01-pipeline.md) stage 14); the frontend never runs UMAP.

The map is one view of the data. A different seed or `n_neighbors` produces a
different picture of the same neighborhoods; do not present it as the only true
layout.

## Open questions

- **O7** — how many PCA components: 64, 128, 256, or 512, judged on variance
  explained, cluster stability, and musical coherence.
- **O8** — which algorithm and which hyperparameters: `k`, covariance type,
  `eps`/`min_samples`, or linkage and cut level.
- **O9** — which UMAP parameters: `n_neighbors`, `min_dist`, metric, seed, and
  whether the input is the full matrix or the PCA space.
- **O17** — the dominance rule for cluster profiles: which share of cluster
  albums must carry a label before it is reported as dominant. It depends on
  O5/O6.

Full list: [`./09-decisions.md`](./09-decisions.md).
