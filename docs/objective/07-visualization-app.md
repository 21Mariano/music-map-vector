# Visualization Application

The interactive 2D map of ~10,000 albums: what it must do, which frontend
technologies are candidates, and the precomputed payload it consumes. All heavy
processing runs offline; the browser only draws stored results.

**Status: Partially decided.** The feature set comes from brief §12. The frontend
technology (O10) and the payload schema (O13) are Open.

---

## Goal

One point per album on a 2D canvas, positioned by the album's audio embedding —
the UMAP coordinates from [`./06-clustering.md`](./06-clustering.md) — not by its
genre labels. Albums that sound alike land near each other; the axes carry no
musical meaning, and the layout preserves neighborhoods better than global
distances (D8, brief §11).

The map is a discovery tool: it should surface relations a genre listing would
hide. It is not a genre browser, and a cluster is a region of the embedding space,
never a genre (D11).

## Features

Every feature in brief §12, with the data it reads and how settled it is.

| Feature | Behavior | Data | Status |
|---|---|---|---|
| Points | ~10,000 albums drawn as points | `x`, `y` | Required |
| Pan | Move across the map | `x`, `y` | Required |
| Zoom | Zoom in and out | `x`, `y` | Required |
| Selection | Pick an album and read its information | album record | Required |
| Covers and metadata | Show cover, artist, album title, and labels | `cover_url`, `artist`, `title`, `labels` | Required |
| Genre and subgenre filters | Restrict the visible albums by genre/subgenre | `labels` | Required; label source and taxonomy crosswalk Open (O11) |
| Cluster highlight | Highlight a cluster and show its dominant styles | `cluster_id` + cluster profile | Required; the dominance rule is Open (O17) |
| Zoom-dependent granularity | Show a different level of musical detail as zoom changes | `x`, `y` + detail fields | Required by the brief; behavior Open (O18) |

The brief lists "different levels of musical granularity by zoom" (§12) without
defining what changes. Treat the granularity behavior as **Open**: the requirement
is real, the mechanism is not decided.

Cluster highlighting shows a geometric region with a style profile — for example
"mostly Rock, with Blues Rock and Psychedelic Rock" — never a single genre (D11,
[`./06-clustering.md`](./06-clustering.md)).

## Technology options

| Option | Approach | Strengths | Cost | Status |
|---|---|---|---|---|
| deck.gl | WebGL layers; points rendered on the GPU | Built for large point counts; the brief names it the main alternative (§12) | Layer model to learn; selection and custom styling need explicit layer work | Main option, not decided |
| D3.js | SVG or Canvas with hand-written rendering | Full control over every visual and interaction | Most implementation: rendering, hit-testing, and level of detail are yours | Candidate |
| Plotly.js | Charting library with built-in pan and zoom | Fastest route to a working prototype | A charting model, not a rendering engine; less control over custom layers | Prototype candidate |

The choice is **Open** (O10). The planned comparison is a 1,000-album prototype
built with the two strongest options; that prototype is milestone M5
([`./08-roadmap.md`](./08-roadmap.md)).

Whatever the choice, the browser runs no model, no UMAP, and no clustering
(brief §12, D8). It renders artifacts that were computed offline and persisted.

## Data contract

The frontend reads one record per album plus one profile per cluster. Field names
below are not a final schema: the schema and persistence format are **Open**
(O13), and the artifacts are defined in [`./01-pipeline.md`](./01-pipeline.md).

### Per album

| Field | Required | Source stage | Notes |
|---|---|---|---|
| `album_id` | Yes | Catalog, entity resolution (1–2) | Join key across artifacts; one record per album entity |
| `title` | Yes | Metadata (1–3) | Album title for selection and labels |
| `artist` | Yes | Metadata (1–3) | Artist display name |
| `cover_url` | Yes | Metadata (1–3) | Covers are a §12 feature; the URL source is part of O1/O13. Missing covers need a placeholder — an assumption, not a decision |
| `x`, `y` | Yes | UMAP (14) | Drawing coordinates only; not embedding distances |
| `cluster_id` | Yes | Clustering (12) | Includes the noise label when the algorithm produces one |
| `labels` | Yes | Album labels (9) | Top-k styles and parent genres with scores; the selection rule is Open (O5, O6) |
| `diversity` | No | Album vector (8) | Scalar mean distance to centroid; may drive point color or size; never part of similarity |

### Per cluster

| Field | Required | Source stage | Notes |
|---|---|---|---|
| `cluster_id` | Yes | Clustering (12) | Keys the profile |
| `size` | Yes | Cluster profile (13) | Count and share of `N` |
| `dominant_labels` | Yes | Cluster profile (13) | Parent genres and styles with scores or shares; the dominance rule is Open |
| `representative_albums` | Optional | Cluster profile (13) | Albums near the centroid and at the periphery; brief §10 asks for both |

### Serving rules

- **Filters** read `labels`; no label is recomputed in the browser.
- **Cluster highlighting** reads `cluster_id` and the cluster profile; the browser
  does not cluster.
- **Positions** are stored UMAP coordinates; the browser does not run UMAP.
- **Labels and clusters are independent** (D11): a genre filter and a cluster
  highlight are two views of the same points, and neither derives from the other.
- **Read-only:** no user input is written back to the dataset.
- Whether filtering runs in the browser over the full payload or through a server
  query belongs to O13.

## Performance

| Concern | Shape | Approach | Status |
|---|---|---|---|
| Rendering | ~10,000 points | A WebGL point layer draws the set on the GPU, not one DOM node per album | deck.gl path; D3.js and Plotly.js need their own strategy |
| Payload | One precomputed payload | Trim `labels` to top-k; ~300 bytes per album gives roughly 3 MB for 10,000 albums — arithmetic, not a measurement; cover URLs and labels dominate | Open (O13) |
| Detail | Zoom-dependent | Draw less when zoomed out, more when zoomed in; the exact rules are Open | Open |
| Interaction | Pan, zoom, selection | Pan and zoom belong to the rendering layer; selection needs a hit test over the visible points | Depends on O10 |

The brief requires zoom-dependent granularity but does not define it. Candidate
levers, none decided:

- Point → cover thumbnail as zoom increases.
- Label density: none at low zoom, top-1, then top-k at high zoom.
- Cluster outline or hull at intermediate zoom, individual points when close.

These are readings of the stated requirement, not new features. Which of them (if
any) ships is part of the Open granularity question.

## Open questions

- **O10** — frontend technology: deck.gl, D3.js, or Plotly.js; compare on the
  1,000-album prototype.
- **O13** — payload schema, persistence format, and whether filters run
  client-side or server-side.
- **O9** — UMAP parameters: layout stability decides whether the map is
  reproducible across runs.
- **O18** — zoom-dependent granularity: what changes with zoom. The brief states
  the requirement but not the behavior.
- **O11** — filter labels: source genre tags, classifier labels, or both; the
  taxonomy crosswalk is part of the same question (see
  [`./02-dataset.md`](./02-dataset.md)).
- **O17** — the dominance rule behind "dominant styles" in a cluster highlight; it
  depends on O5/O6 ([`./06-clustering.md`](./06-clustering.md)).
- Cover source and availability — part of O1 and O13.
- **O12** — licensing gates publication of the map; the application itself stores
  no audio.

Full list: [`./09-decisions.md`](./09-decisions.md).
