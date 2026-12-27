# PedX Crawler

Discovers YouTube road-user videos by city and writes a CSV for the PedX pipeline
(**Crawler** → [PedX-Insight](../PedX-Insight) → [PedX-Visualizer](../PedX-Visualizer)).

What it searches for is set by a **search profile**. The default, `dashcam`, targets
in-vehicle driving footage, because that is what PedX-Insight's curated dataset contains:
in a random sample of 98 of its 8,608 videos, 56 titles contain "driving" and 29 "drive",
none mention walking or crossings, and the analysed segments run from 155 s (1st
percentile) to 14,000 s (99th), median 1,499 s. (The crawler's original behaviour - short
clips of pedestrian crossings - is still available as `--profile crossing`.)

## How a run works

```
cities file ─► search streams ─► candidates ─► metadata filter ─► visual filter ─► discovery.csv
 (City,CC,     (query × language   (YouTube      (stage 1: always   (stage 2: optional,   + runs/<id>/
  Local name)   × duration)         search)       on, no ML)         YOLO or a VLM)         decisions.csv
                                                                                            manifest.json
```

1. **Plan** - each city is resolved offline with GeoNames (country, coordinates), then
   expanded into *search streams*: the profile's query template in the country's language
   and in English, crossed with YouTube's `videoDuration` buckets (`medium` + `long`) and
   `videoDefinition=high`. Queries are localized: `Tokyo 車載動画`, `Moscow на машине`, ...
2. **Search** - `sampling=balanced` (default) fetches one page from *every* stream per
   round and examines results interleaved by rank, so no single query or language dominates
   the sample. `--sampling greedy` stops as soon as the target is met (cheapest, but the
   first stream dominates).
3. **Metadata filter** (always on) - rejects live streams, videos outside 4 min - 3 h, 360°
   video, `#shorts`, game footage / simulators, compilations, time-lapses and videos whose
   title says they are sped up (`3x Speed`). See [crawler/QUALITY_FILTER_README.md](crawler/QUALITY_FILTER_README.md).
4. **Visual filter** (optional) - scores frames with YOLO or a vision-language model (VLM) and accepts or
   rejects. Frames come from YouTube's 3 public thumbnail frames by default. 720p frames
   spread across the video are available with `--frame-source stream`; see
   [Visual filter access](#visual-filter-access). Validation results are in
   [crawler/QUALITY_FILTER_README.md](crawler/QUALITY_FILTER_README.md#validation).
5. **Record** - every examined candidate is logged with its search provenance and verdict.

## Quick start

```bash
make install-dev          # core + test deps (or: make install-yolo / install-vlm)
make setup                # copies .env.example -> .env; add YOUTUBE_API_KEY
make test-unit            # offline test suite, no key or network needed
make dry-run              # print the search plan and quota estimate; spends nothing
make run                  # crawl data/cities.txt with the metadata filter
```

On Windows pass `PYTHON=py` (e.g. `make test-unit PYTHON=py`); `python3` is usually a
Microsoft Store stub there. Install the visual-filter extras only if you need them:
`uv sync --extra yolo` or `uv sync --extra vlm` (or the same extras with
`pip install -e`). `--frame-source stream` also needs `ffmpeg` on your `PATH`.

Get a YouTube Data API v3 key from the [Google Cloud Console](https://console.cloud.google.com/apis/library/youtube.googleapis.com).
It is read from `--api-key`, `--api-key-file` or `$YOUTUBE_API_KEY` (`.env` is loaded).

### Cities file

```
# City | City,CC | City,CC,Local name
London,GB
Tokyo,JP,東京
Portland,US
# Optional fourth/fifth fields disambiguate same-country names:
Portland,US,,ME
# City,CC,Local name,Admin1 code,GeoNames ID
# Quote names that contain a comma:
"Washington, D.C.",US
```

Country codes are ISO 3166-1 alpha-2. ISO alpha-3 codes, English country names and `UK` are
converted, and an unknown code stops the run before any quota is spent.

Always give the country code where you can: bare names are ambiguous (Portland, OR vs
ME; London, GB vs CA). The crawler resolves a missing code from GeoNames by population and
**warns when a rival candidate has at least 10% of the chosen city's population**. The
local name is used in non-English queries.

Discovery records now distinguish **the searched city** from **verified filming
location**. `city_id` / `searched_city_id` are `geonames:<id>` when an unambiguous
gazetteer match or explicit ID is available; otherwise they are deterministic
`place:<country>:<admin1>:<name>` keys. Tokens use NFKD normalization, remove
combining marks, casefold, replace non-alphanumeric runs with `-`, and use
`unknown` for empty components. An ambiguous city keeps a `place:` key, so the bridge adds a
separate row for it instead of merging it into a city it may not be. Supply an admin1 code
(`Santa Fe,US,,NM`) or a GeoNames ID to merge it with the existing row. Search relevance, an uploader geotag, and a street-scene filter do not
verify a video's city. `verified_city_id` stays blank and `eligibility_status`
stays `unverified` until an explicit review includes
`location_verification_source` (for example `human:review-42`).

## Search profiles

| Profile | Looks for | Duration window | Title-keyword gate (`--require-title-keywords`) |
|---|---|---|---|
| `dashcam` (default) | in-vehicle driving footage; ~25 languages | 4 min - 3 h | driving / drive / dashcam / 車載 / 行车 / ... |
| `walking` | walking tours at street level | 4 min - 3 h | walk / caminando / 散歩 / ... |
| `crossing` | short static clips of street crossings (original behaviour) | 1 - 20 min | crosswalk / zebra / 横断歩道 / ... |

Templates are in [crawler/search_profiles.py](crawler/search_profiles.py). They are a
starting point: **have native speakers review the languages you rely on.** The 4 min - 3 h
dashcam window keeps about 96% of the curated PedX-Insight videos (2.2% are shorter than
4 min, 1.9% longer than 3 h).

## Options

| Option | Description | Default |
|---|---|---|
| `--cities-file PATH` | Cities list (format above) | `data/cities.txt` |
| `--output PATH` | Output CSV | `data/outputs/discovery.csv` |
| `--append` | Append to `--output` (an older schema is widened in place) instead of writing a new numbered file | off |
| `--exclude-existing CSV` | Skip IDs already in this CSV (repeatable) | - |
| `--runs-dir DIR` | Where `runs/<run id>/` goes | `<output dir>/runs` |
| `--per-city N` | Target number of *accepted* videos per city | 50 |
| `--since` / `--until YYYY-MM-DD` | Publication window; set both for a reproducible crawl | `2020-01-01` / none |
| `--quota-limit N` | Daily quota budget; the crawler stops before exceeding it | 10000 |
| `--dry-run` | Print the plan + quota estimate, no API calls | off |
| `--profile {dashcam,walking,crossing}` | What to search for | `dashcam` |
| `--languages` | `auto` (country language + English), `none` (English, no `relevanceLanguage`), or e.g. `ja,en` | `auto` |
| `--video-duration` | YouTube `videoDuration` buckets, comma-separated from `any,short,medium,long` | profile's |
| `--definition {any,high,standard}` | YouTube `videoDefinition` | profile's |
| `--sampling {balanced,greedy}` | See [How a run works](#how-a-run-works) | `balanced` |
| `--max-pages-per-city N` | Search pages (100 units each) allowed per city | 10 |
| `--use-multiple-search` | Use every query template of the profile, not just the first per language | off |
| `--no-metadata-filter` | Raw crawl, stage 1 off | off |
| `--min-duration` / `--max-duration S` | Metadata duration window in seconds (`0` = no max) | profile's |
| `--max-upload-months N` | Reject videos older than N months before `--until` / run start | off |
| `--require-title-keywords` | Also require a profile keyword in the title or tags | off |
| `--filter {none,yolo,vlm,internvl3}` | Visual filter backend: `yolo` = object detector, `vlm` = vision-language model, `internvl3` = `vlm` with its earlier default InternVL3-8B | none |
| `--threshold F` | Acceptance threshold on the mean frame score | 0.2 for Molmo3-8B, else 0.5 |
| `--frame-source {thumbnails,stream,auto}` | `thumbnails`: YouTube's 3 public 320x180 frames; `stream`: 720p frames spread across the video (about 7 s per video); `auto`: stream until it becomes unavailable, then thumbnails | `thumbnails` |
| `--frames N` | Frames sampled across each video (stream source only) | 5 |
| `--require-person` | YOLO only: also require a person in a street-scene frame (off by default: it rejected 64% of curated videos) | off |
| `--yolo-model`, `--yolo-conf` | YOLO checkpoint and detection confidence | `yolo26n.pt`, 0.25 |
| `--vlm-model` (or `--internvl3-model`), `--device` | Hugging Face checkpoint and device for `vlm` and `internvl3` | `allenai/Molmo3-8B` (`vlm`), `OpenGVLab/InternVL3-8B-hf` (`internvl3`); `auto` |
| `--ytdlp-cookies FILE` | `cookies.txt` for frame sampling | - |
| `--ytdlp-js-runtime` | JS runtime for yt-dlp (`auto` = deno or node, `none` to disable) | `auto` |
| `--max-consecutive-errors N` | Abort after N visual checks in a row could not be completed (`0` = never) | 5 |

The legacy `--enable-quality-filter` / `--filter-type` pair still works; `--filter` overrides it.

### Quota

Search pages cost 100 units each; details are fetched in batches (1 unit per 50 videos).
With `balanced` sampling a city costs at least one page per stream: a non-English country
with the default profile has 4 streams (local + English × medium + long), an English one 2.
Worst case is `--max-pages-per-city` × 100 units. `--dry-run` prints the exact streams and
a min-max estimate.

## Visual filter access

`--frame-source` selects the evidence that the visual filter sees. Every verdict records it as `frame_source`.

| Source | Evidence | Cost per video | Needs |
|---|---|---|---|
| `thumbnails` (default) | 3 auto-generated 320x180 frames (`mq1` to `mq3`) from `i.ytimg.com` | about 0.1 s | nothing |
| `stream` | `--frames` (default 5) frames up to 720p, spread evenly across the video | about 7 s | `ffmpeg`, yt-dlp, a JavaScript runtime (deno or node) |
| `auto` | `stream` until it becomes unavailable, then `thumbnails` for the rest of the run | mixed | as `stream` |

Use `thumbnails` for datasets. All videos are then judged on the same kind of evidence, and the published validation used it. Thumbnails can miss small pedestrians, and YouTube does not document their positions in the video.

Use `stream` for small sets where resolution matters. [yt-dlp documents](https://github.com/yt-dlp/yt-dlp/wiki/Extractors) a guest limit of about 300 videos per hour, after which YouTube refuses the session for a while. A long `auto` run therefore mixes both kinds of evidence. A refused session also affects PedX-Insight downloads from the same IP address.

How the stream is read ([crawler/video_access.py](crawler/video_access.py)): yt-dlp selects an HLS format, and ffmpeg fetches only the segments around each timestamp. In December 2026 this worked without cookies or a PO token for all 4 available videos tested. The direct `https` formats are the fallback. They are read through a localhost proxy that turns ffmpeg's open-ended range requests into bounded ones.

If YouTube refuses the session, wait, or give yt-dlp one of the following:

1. **Login cookies:** `--ytdlp-cookies cookies.txt`, exported from a browser you are signed in with. Treat the file as a credential and keep it out of git.
2. **A PO-token provider plugin** installed next to yt-dlp, such as [bgutil-ytdlp-pot-provider](https://github.com/Brainicism/bgutil-ytdlp-pot-provider). yt-dlp loads installed plugins automatically.

With `--frame-source stream`, a refused stream fails the check closed: the video is rejected with an `error` decision. The run aborts after `--max-consecutive-errors` (default 5) such failures in a row and keeps the results so far.

## Output

### `discovery.csv`

| Column(s) | Meaning |
|---|---|
| `id`, `video`, `video_url`, `name`, `city` | video id, URL, (HTML-unescaped) title, city |
| `start_time`, `end_time`, `duration_seconds` | `0:00`, duration `H:MM:SS`, duration in seconds |
| `time_of_day`, `time_of_day_source` | `night`/`day`/`morning`/... or `unknown`; source is `frames` (median frame brightness, thresholds calibrated on title-labelled videos), `title` or `none` |
| `country_code`, `country_code_source`, `region_code` | ISO2; source `cities_file` or `gazetteer`. `region_code` is the code passed as `regionCode` |
| `channel_name`, `channel_url`, `channel_id` | channel (the ID is what PedX-Insight stores) |
| `published_at`, `view_count`, `like_count`, `comment_count`, `thumbnail_url`, `latitude`, `longitude` | free enrichment from the same `videos.list` call; `latitude`/`longitude` are the uploader's geotag, only when set |
| `definition`, `projection`, `default_audio_language`, `live_broadcast` | content metadata |
| `search_profile`, `search_query`, `search_language`, `search_duration`, `search_rank` | which stream found it, and at what rank |
| `filter_backend`, `filter_score`, `frame_source`, `run_id` | filter that accepted it, its score, where its frames came from (`stream` or `thumbnails`), the run |

Columns are only ever appended, so older files are widened in place by `--append`.

### Run records: `runs/<run id>/`

* `manifest.json` - arguments, all parameters, blocked keywords, tool versions
  (Python, yt-dlp, ultralytics, ...), git commit and dirty flag, per-city outcome
  (resolved country / GeoNames id / coordinates, streams, counts), quota used, status
  (`completed`, `interrupted`, `quota_exceeded`, `visual_filter_failed`).
* `decisions.csv` - **one row per examined candidate**: stream, rank, metadata, stage,
  `accept` / `reject` / `error`, reason, score, per-frame timestamps, scores and brightness,
  filter model and threshold. This is the audit trail for a PRISMA-style flow diagram.

Accepted rows are flushed and synced to the discovery CSV immediately, including
the current city's partial results. Ctrl-C, quota exhaustion, or a broken visual
filter preserve those rows and return a nonzero exit code. Resume with `--append`;
the accepted IDs are excluded from repeated work. Credential argument values are
redacted in manifests. This is an acceptance checkpoint, not a guarantee that
YouTube's changing relevance order can be replayed exactly.

The additive provenance fields carry `discovery_run_id`, `discovered_at`,
`sampling_strategy`, `search_order`, and the intended analysis interval
`clip_start_seconds` / `clip_end_seconds`. `published_at` is the upload timestamp;
it is never substituted for the recording date. `recording_date` is blank with
`recording_date_source=unknown` unless the uploader supplies a recording date,
which is explicitly labeled `uploader_metadata` rather than verified ground truth.

### Validating the filters

The default thresholds were checked against curated and query-defined sets without hand
labels (see [Validation](crawler/QUALITY_FILTER_README.md#validation): metadata + YOLO kept
86% of curated videos and rejected 75% to 90% of off-topic ones; metadata + Molmo3-8B kept 94%
to 95% and rejected 91% to 98%, with the caveats listed there). For a
publishable estimate you still need hand labels. The label-free validation is reproducible
with `scripts/validate_filters.py` (`collect`, `score`, `report`; about 1,000 API units), and
`scripts/evaluate_filter.py` produces and scores hand labels:

```bash
make label-sample DECISIONS=data/outputs/runs/<id>/decisions.csv    # writes labels.csv
# fill the 'label' column (1 = usable for PedX-Insight, 0 = not); hide the 'stratum'/'reason' columns to label blind
make evaluate DECISIONS=data/outputs/runs/<id>/decisions.csv        # precision, recall, false-rejection rates
```

It samples equally from accepted / metadata-rejected / visual-rejected decisions and
reports precision (Wilson interval), per-stage false-rejection rate and a stratified
recall with a bootstrap 95% interval. `error` decisions are excluded and counted.
Repeated identical labels for one video count once; conflicting labels must be
adjudicated. New label sheets include the decision run and timestamp. Evaluation
rejects labels whose decision or stratum has changed, so keep the original decision
logs with the sheet rather than substituting a later crawl. Legacy sheets without
those binding columns remain usable, but cannot detect same-stratum decision changes.

## Feeding PedX-Insight

```bash
make bridge                       # = scripts/discovery_to_mapping.py --append against ../PedX-Insight
make bridge INSIGHT=/path/to/PedX-Insight DISCOVERY=data/outputs/discovery.csv
```

* `mapping_one_each.csv` drives Insight's `run.py`. Names are underscore-free
  (`London1`, `Toronto2`, ...) so the `<name>_<videoid>` folder convention splits at the
  first underscore even for YouTube IDs that contain one.
* `mapping.csv` gets one row per city identity, including country and admin1.
  Same-named places in different countries or subdivisions remain separate.
  **New rows are geocoded offline from GeoNames**:
  `country`, `iso3`, `continent`, `lat`, `lon`, `population_city`, `population_country`
  (country and continent keep the spelling already used in `mapping.csv` for the same
  `iso3`). Existing rows are never re-geocoded; the socio-economic columns (`gmp`, `gini`,
  `traffic_index`, ...) stay blank for external enrichment. A city without a country
  code is *not* geocoded (a name alone is too ambiguous), and ambiguous matches are reported.
* `channel` holds channel IDs, `upload_date` is `YYYYMMDD`, and **`time_of_day` is `0`
  (day), `1` (night) or `-1` (unknown)** - an unknown time of day is no longer silently
  counted as day. Check that Insight's consumers tolerate `-1` before relying on it.
* List shapes match the native file: `videos`, `upload_date`, `vehicle_type`, `fps_list`
  and `channel` are flat lists (`[a,b]`); `time_of_day`, `start_time`, `end_time` are
  nested (`[[0],[1]]`), each aligned element-for-element with `videos`. `--append` merges
  idempotently and preserves existing names, intervals, status, review evidence and
  extension columns. Each file is replaced atomically; retries reconcile their
  video IDs independently, repairing a queue-only record after a partial update
  even if a later invocation uses a different discovery input. A mapping-only record
  is recovered using its existing city, interval and per-video review; rediscovery
  under another city's search cannot move it or expand its interval. Existing queue
  edits to an interval update the corresponding native mapping slot as well as its
  provenance. Converting a video with duplicate assignments or disagreement between
  its queue and mapping city fails before writing either file; unrelated historical
  rows remain unchanged. Legacy mappings with multiple
  intervals for one video need an explicit queue row instead of a guessed interval.
* Both files gain the additive identity columns. The queue carries per-video
  search/filter evidence, dates and clip intervals as scalar columns. The city
  mapping's `video_provenance` JSON stores this evidence under each video ID;
  verification or a recording date for one video never becomes a claim about all
  videos in that city. Existing explicit reviews survive automatic appends. To
  enrich an unverified queued video, supply its `verified_city_id`,
  `eligibility_status`, and nonempty `location_verification_source` in discovery
  and rerun the bridge. Do not use city centroids as observed filming coordinates.
* End to end: crawler → `discovery.csv` → bridge → PedX-Insight `run.py --localize` →
  `python -m scripts.build_release --output NEW_DIRECTORY` → PedX-Visualizer
  `npm run db:publish -- --csv-dir NEW_DIRECTORY`. Run the publisher with
  `--validate-only` first. The release builder creates fresh aggregate/statistics
  files and their checksum manifest; the publisher validates and activates them
  atomically. Unverified discovery records need explicit review before they can
  enter the default comparison population.

The default sample remains relevance-ranked driving footage (with an HD filter),
not a probability sample of streets or pedestrians. Use the existing stratified
hand-label sample to check eligibility and filming city across languages,
day/night conditions, camera types and frame sources. The label scaffold includes
separate verification, recording-date and usable-interval fields. Keep cities and
channels held out when selecting thresholds; evaluate the exact model checkpoint
and frame source deployed. The existing thumbnail weak-label estimates do not
validate full-stream frames.

### Geocoding accuracy

Checked against the 2,346 hand-geocoded cities of PedX-Insight's `mapping.csv` (with the
country code supplied): 83% resolve; the median error is 0.6 km, 90th percentile 4.3 km.
Among matches that are not flagged as ambiguous, 1.5% (28 of 1,849) are more than 50 km off.
Almost all of them are US towns that share a name with a larger US town. Names are matched on
the GeoNames primary name before alternate names, because alternates include nicknames
("Crescent City" is also an alternate name of New Orleans).

## Tests and CI

```bash
make test-unit        # offline tests; ML libraries are stubbed, no network needed
make lint             # ruff check --fix and ruff format
```

GitHub Actions installs from `uv.lock`, checks lint and format, and runs the suite on Python 3.12, 3.14 and 3.15 on Linux and on Python 3.14 on Windows ([.github/workflows/tests.yml](.github/workflows/tests.yml)). `make smoke` exercises the live paths (YouTube search, yt-dlp, ffmpeg, model inference), which the suite does not cover.

`uv.lock` pins every dependency of every extra (`make install-locked`). On Windows and Linux, `uv` takes `torch` and `torchvision` from PyTorch's CUDA 13.2 index, configured in `pyproject.toml`. Plain `pip` ignores that setting and installs the CPU-only wheel on Windows. Refresh all pins with `uv lock --upgrade`.

## Project structure

```
crawler/
  pedx-crawler.py                  # entry point: planning, search, CSV, run records
  search_profiles.py               # profiles, localized query templates, stream building
  filter_common.py                 # metadata filter, frame sampler, VisualFilter base class
  video_quality_filter_yolo.py     # YOLO backend
  video_quality_filter_vlm.py      # vision-language-model backend (native Transformers)
  video_access.py                  # yt-dlp stream resolution + localhost range proxy for ffmpeg
  youtube_api.py                   # YouTube Data API client (key sent as a header)
  gazetteer.py                     # offline GeoNames city / country lookup
  contracts.py                    # additive city identity and per-video evidence fields
  provenance.py                    # decisions.csv + manifest.json
  QUALITY_FILTER_README.md         # filter details
  tests/                           # offline pytest suite
scripts/
  discovery_to_mapping.py          # Crawler -> PedX-Insight bridge
  evaluate_filter.py               # label sampling + precision/recall estimation
  validate_filters.py              # reproduces the label-free validation in QUALITY_FILTER_README.md
  validation_queries_confirm.json  # negative queries of the confirmatory set
data/validation/vlm_scores.csv     # per-video scores behind the published validation
data/cities*.txt, data/outputs/    # inputs; committed reference outputs
pyproject.toml, uv.lock            # dependencies, optional extras, pinned versions
```

Requires Python 3.12 or newer.

## License

The code in this repository is released under the [MIT License](LICENSE). Optional components have their own terms:

| Component | Installed by | License |
|---|---|---|
| Ultralytics and its `yolo26n.pt` weights | `yolo` extra | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) or a commercial license |
| Molmo3-8B weights | downloaded on first use of `--filter vlm` (34.8 GB) | [Apache-2.0](https://huggingface.co/allenai/Molmo3-8B), as declared on the model card |
| InternVL3 weights | downloaded on first use of `--filter internvl3` (15.9 GB) | [Qwen license](https://huggingface.co/OpenGVLab/InternVL3-8B-hf), as declared on the model card |

If you distribute the crawler together with Ultralytics, or offer the YOLO filter as a network service, the AGPL-3.0 terms apply to that combination. The core crawler and the `vlm` extra do not install Ultralytics.
