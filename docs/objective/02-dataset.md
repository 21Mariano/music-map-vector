# Dataset — Catalog, Sampling, Taxonomy

What the ~10,000-album dataset is made of, how albums are sampled, and which
structures the labels come from.
Status: **Partially decided** — the 10,000-album target and stratified sampling are
settled; the catalog source, dedupe unit, quotas, and the taxonomy mapping are
Open. Decisions: [`./09-decisions.md`](./09-decisions.md).

## Goal

Build a dataset of about **10,000 albums** with broad coverage of the major
genres, stratified so that popular styles do not dominate. Each album is one point
on the map, so duplicate editions or over-represented artists would distort the
embedding space rather than just the catalog counts.

## Catalog source

**Open.** No source is chosen. The audio pipeline already obtains album and track
metadata from a separate API that is **not yet named**; that choice is also Open
and does not settle the catalog source for sampling.

| Source | What it offers | Limitation | Status |
|---|---|---|---|
| MusicBrainz | Open data; *Release Group* as an album-level entity; ids, artist relations, dates, tracklists, tags | Less granular genre/style taxonomy than Discogs (brief §3); no audio | Candidate |
| Discogs | Granular genre/style taxonomy; metadata to cross-check or complement MusicBrainz | Proposed in the brief as a taxonomy source, not a catalog source; use as a sampling frame unproven | Candidate |
| Spotify Web API | Artist, album, and track metadata | Needs Artist IDs first; no downloadable audio | Candidate, conditional |

The brief's constraint holds: resolving metadata and resolving audio are separate
problems, and solving one does not solve the other.

## Sampling

Requirements from brief §2, with the decisions attached to each:

| Rule | Decision | Status |
|---|---|---|
| Stratified sampling by genre and subgenre | Required; quotas per stratum | Decided |
| Quota values | Per stratum, set against the sampling taxonomy | Open |
| Cap albums per artist | Required; the cap value is Open | Partially decided |
| One album entity per release group or master | Required; the concrete unit follows the catalog source | Partially decided |
| Control reissues and remasters | Required; edition-selection policy Open | Partially decided |

Do **not** derive quotas from the classifier's class counts. Electronic (106
classes) and Rock (91) alone are about 49% of the 400 classes; that is a property
of the top-400 selection, not a balanced sampling frame
([classifier notes](../discogs-400-classifier.md)).

### Initial genre list from the brief

A starting proposal, not a taxonomy. It must be normalized against the Discogs
taxonomy before quotas are set.

| Parent | Styles proposed in the brief |
|---|---|
| Blues | Boogie Woogie, Chicago Blues, Country Blues, Delta Blues, Harmonica Blues, Rhythm & Blues, Texas Blues |
| Classical | Baroque, Classical, Contemporary, Modern, Opera, Renaissance, Romantic |
| Electronic | House, Techno, Trance, Drum and Bass (DnB), Electro, Dubstep, Industrial, IDM, Synth-pop, Dubstep |
| Folk, World, & Country | African, Cajun, Celtic, Country, Fado, Flamenco, Folk, Gospel, Indian Classical |
| Funk / Soul | Afrobeat, Boogie, Disco, Funk, Rhythm & Blues, Soul, Swingbeat |
| Hip Hop | Boom Bap, Gangsta, G-Funk, Trap, Turntablism, Conscious, Miami Bass, Trip Hop, Grime, Pop Rap, Horrorcore, Britcore |
| Jazz | Afrobeat, Avant-garde Jazz, Big Band, Bop, Bossa Nova, Contemporary Jazz, Cool Jazz, Free Jazz, Fusion, Post Bop, Ragtime, Swing |
| Latin | Afro-Cuban, Bolero, Bossanova, Charanga, Compas, Cubano, Cumbia, Guaguancó, Guajira, Mariachi, Merengue, Pachanga, Ranchera, Reggaeton, Rumba, Salsa, Samba, Tango, Vallenato |
| Pop | City Pop, Indie Pop, J-pop, K-pop, Light Music, Music Hall, Novelty, Parody, Schlager, Vocal |
| Reggae | Calypso, Dancehall, Dub, Ragga, Reggae, Reggae-Pop, Rocksteady, Roots Reggae, Ska |
| Rock | Rock & Roll, Blues Rock, Psychedelic Rock, Garage Rock, Folk Rock, Prog Rock, Hard Rock, Glam Rock, Art Rock, Punk Rock, Post-Punk, New Wave, Alternative Rock, Grunge, Shoegaze |
| Metal | Heavy Metal, Speed Metal, ThrashDoom Metal, Power Metal, Death Metal, Black Metal, Progressive Metal, Grindcore, Gothic Metal, Sludge Metal, Nu Metal, Metalcore, Post-Metal, Folk Metal |

Known defects to resolve during normalization: `Dubstep` appears twice under
Electronic and `ThrashDoom Metal` merges two styles. Every other entry must be
checked against the Discogs taxonomy before it becomes a quota.

## Entity resolution and duplicates

Three different concepts are in play:

| Concept | Source | Meaning |
|---|---|---|
| Release Group | MusicBrainz | The album as an abstract work across editions |
| Release | MusicBrainz | One specific edition |
| Master | Discogs | The canonical release; individual releases are pressings |

Duplicates to collapse before sampling:

- **Reissues** — same recordings, new release date.
- **Remasters** — same album, different master; embeddings may differ slightly.
- **Deluxe and expanded editions** — extra tracks, different track count.
- **Compilations** — a distinct work, but they reuse tracks from other albums, so
  the same recording can enter the dataset twice.
- **Regional and format editions** — same album, different pressings.

Why it matters: a duplicated album gets extra votes in the album mean and extra
neighbours in the embedding space. In UMAP it becomes several nearly coincident
points, inflating local density; in clustering it can pull a centroid toward
itself. The bias is not uniform — it concentrates on popular albums, the ones most
likely to have many editions.

Rule: one album entity per release group or master, depending on the catalog
source. Which edition supplies the tracklist (and therefore the audio) is Open,
as is whether compilations are sampled at all.

## Taxonomy

Two independent structures, kept separate on purpose (brief §9):

| Structure | Source | Size | Used for |
|---|---|---|---|
| A — classifier space | Discogs-400 `(genre, style)` pairs | 400 classes, 15 parents, 384 unique style names | Audio-derived album labels and cluster interpretation |
| B — sampling taxonomy | Parent genres plus styles chosen for the dataset | 12 parents in the brief's proposal | Quotas, filters, and coverage checks |

Structure A is fixed by the model: class order comes from the metadata, 16 style
names appear under two parents, and the parent distribution is heavily skewed.
Structure B is a project decision and is still a draft.

The mapping between A and B is **Open**. The brief's 12 parents are not the
classifier's 15: `Non-Music`, `Stage & Screen`, `Brass & Military`, and
`Children's` exist only on the classifier side, and whether they belong in a
music-similarity dataset is undecided. Parent names that look identical in both
structures still need an explicit crosswalk, because a Discogs parent is a
classifier prefix, not a sampling stratum.

## Acceptance criteria

Checks to run before the dataset is frozen. Thresholds marked Open are not yet
decided.

| Check | Pass condition | Threshold |
|---|---|---|
| Quota deviation | Per-stratum album count is within tolerance of its quota; computed by counting albums per stratum against the quota table | Tolerance Open |
| Albums per artist | No artist exceeds the cap; computed by grouping albums by resolved artist id | Cap Open |
| Duplicate album entities | Zero album entities share the dedupe id (release group or master); computed by counting distinct ids against album rows | Exact |
| Tracklist completeness | Every album has an ordered tracklist with titles and durations, no unresolved positions | Definition of "complete" Open |

An album that fails a check is excluded or replaced within its stratum, not
silently kept.

## Open questions

- Catalog source (MusicBrainz, Discogs, Spotify, or a combination).
- Which dedupe unit applies once the catalog source is chosen (Release Group vs Master).
- Name of the metadata API used for audio acquisition.
- Quota values per stratum.
- Maximum albums per artist.
- Which edition supplies the tracklist for a release group.
- Mapping between the sampling taxonomy and the Discogs-400 classifier space.
- Whether `Non-Music`, `Stage & Screen`, `Brass & Military`, and `Children's` are
  sampled at all.
- Whether UI filters use source genre tags, classifier labels, or both.

All of them are tracked in [`./09-decisions.md`](./09-decisions.md). The stage that
consumes this dataset is [`./01-pipeline.md`](./01-pipeline.md).
