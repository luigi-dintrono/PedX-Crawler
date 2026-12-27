# Quality filters

Two stages decide which candidates enter `discovery.csv`. Every decision - accept, reject
or "could not check" - is written to `runs/<run id>/decisions.csv` with its reason, so
nothing is filtered silently. The defaults were checked on a curated and a query-defined set
(see [Validation](#validation)); they are **not validated against hand labels**. For a study,
produce labels with `scripts/evaluate_filter.py` (main [README](../README.md#validating-the-filters)).

## Stage 1 - metadata filter (always on)

Implemented in [filter_common.py](filter_common.py) (`MetadataFilter`); needs no ML
packages and no downloads. Disable with `--no-metadata-filter`. A candidate is rejected
when any of the following hold (the first matching reason is logged):

| Rule | Detail |
|---|---|
| Live broadcast | `liveBroadcastContent` is `live` or `upcoming` |
| Duration unknown / zero | live streams and still-processing uploads report `PT0S` |
| Too short / too long | outside the profile's window (`dashcam` and `walking`: 240 s - 3 h; `crossing`: 60 s - 20 min); override with `--min-duration` / `--max-duration` |
| 360° video | `contentDetails.projection == "360"` |
| Blocked keyword in title or tags | compilation, fails, meme, prank, reaction, gameplay, GTA, Euro Truck Simulator, BeamNG, Forza, Minecraft, Roblox, simulator, timelapse / time-lapse / hyperlapse, sped up, fast motion, `#shorts`, plus profile extras (`dashcam`: drone, cab ride, cockpit, train ride) |
| Altered playback speed | title patterns such as `3x Speed`, `x4 speed`, `fast forward`, `sped up`: sped-up footage corrupts PedX-Insight's walking and crossing speed estimates |
| Too old (optional) | `--max-upload-months N`, measured from `--until` (or run start) so it is reproducible |
| No profile keyword (optional) | `--require-title-keywords`: the title or tags must contain one of the profile's multilingual keywords |

Keywords match whole words (so "Niagara Falls" is not "fails"); for Chinese, Japanese,
Korean and Thai, which have no word separators, they match as substrings. The old
requirement that every title contain one of five English crossing phrases is gone: it
rejected every non-English title.

Shorts are caught by the `#shorts` tag and, in the `dashcam` and `walking` profiles, by
the 240 s duration floor (Shorts are at most 3 minutes; the `crossing` profile's 60 s floor
does not exclude them). The previous check for "shorts" in the video URL could never fire,
because URLs are always `watch?v=`.

## Stage 2 - visual filter (optional)

Backends share [filter_common.py](filter_common.py)'s `VisualFilter`: get frames, score
each one, average, compare to `--threshold`.

### Frame sources (`--frame-source`)

| Source | Frames | Needs | Notes |
|---|---|---|---|
| `thumbnails` (default) | YouTube's 3 auto-generated frames `mq1` to `mq3` (320x180) | nothing: public `i.ytimg.com` images | positions are not documented (commonly the 25/50/75% marks); timestamps are logged as null; small pedestrians can be missed |
| `stream` | `--frames N` (default 5) at the midpoints of N equal slices of the video (10%, 30%, ... 90%), up to 720p | ffmpeg, yt-dlp and a JavaScript runtime | about 7 s per video; at least half of the frames must be readable; see [video_access.py](video_access.py) |
| `auto` | `stream`, then `thumbnails` for the rest of the run once the stream is unavailable | as `stream` | mixes two kinds of evidence in one run |

`thumbnails` is the default because it gives every video the same evidence and the validation below used it. The README's [Visual filter access](../README.md#visual-filter-access) covers rate limits and refusals. The stream counts as unavailable when YouTube refuses it, asks for a bot check or rate-limits the session, and when ffmpeg or yt-dlp is missing. Symmetric, near-pure black letterbox bars are excluded from the brightness measurement.

### YOLO (`--filter yolo`)

Ultralytics detector, YOLO26 by default (`--yolo-model`, `--yolo-conf`). A frame is a
**street scene** if it contains a car, bus, truck, motorcycle, bicycle, traffic light or
stop sign. The video score is the fraction of street-scene frames; the video is accepted
when the score is at least `--threshold` (0.5). With only 3 thumbnail frames that means at
least 2 of 3.

`--require-person` additionally requires a person in a street-scene frame. **It is off by
default**: on 195 curated PedX-Insight videos it cut sensitivity from 87% to 36%, because a
pedestrian shows up in a few sampled frames of only 46% of long driving videos (see
[Validation](#validation)). Turn it on if you would rather lose recall than keep videos where
no pedestrian was sampled. (The earlier "two or more people" rule is gone: it accepted indoor
vlogs.)

### Vision-language model (`--filter vlm`)

Uses checkpoints that Transformers supports natively (no `trust_remote_code`). The default is
[Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B); `--vlm-model` selects another one. `--filter
internvl3` is the same backend with the earlier default, InternVL3-8B, so older commands keep their
meaning. Each frame is shown to the model with a yes/no question (is this real camera footage, not
a game or animation, of a public street or road, filmed from a vehicle or at street level, with
road users visible?). The frame score is

```
P(yes) / (P(yes) + P(no))
```

read from the next-token distribution, a graded value in [0, 1], so `--threshold` is
meaningful. The video score is the mean over frames. On real weights the yes and no tokens
carry at least 99% of the probability mass for the 8B and 9B models, which confirms the token IDs.
The prompt is in [video_quality_filter_vlm.py](video_quality_filter_vlm.py) and is part of what
`evaluate_filter.py` should validate.

**The default threshold depends on the model:** 0.2 for Molmo3-8B, 0.5 for every other checkpoint.
Molmo3's scores run lower. At 0.5 it kept 83% of the curated videos in the confirmatory set, at
0.2 it kept 94%. A new model needs its own check (see Validation). The lookup uses the Hugging Face
name, so pass `--threshold 0.2` with a local copy of Molmo3-8B.

Cost on an RTX 4090 in bfloat16, three frames per video:

| Checkpoint | Download | Peak GPU memory (320x180 / 1280x720) | Time per video (320x180 / 1280x720) |
|---|---|---|---|
| Molmo3-8B (default) | 34.8 GB | 16.4 / 16.8 GiB | 0.28 / 0.66 s |
| InternVL3-8B | 15.9 GB | 15.2 / 16.6 GiB | 0.43 / 1.68 s |
| InternVL3.5-8B | 17.1 GB | 16.4 / 18.1 GiB | 0.50 / 2.03 s |

With less disk space or GPU memory use `--filter internvl3`, or InternVL3-1B
(`--vlm-model OpenGVLab/InternVL3-1B-hf`, about 2 GB of GPU memory).

### Time of day

The median over the sampled frames of mean luma labels a video `night` (<= 65), `day`
(>= 95) or `unknown`. Calibrated on 111 YouTube city-driving videos whose titles carry an
unambiguous cue ("night" vs "morning/afternoon/day"), using their thumbnail frames: night-titled
videos had median brightness 49 (quartiles 36-64), day-titled 120 (110-140). Lit cities at
night are not very dark, so the night cut-off is higher than intuition suggests. With these
values 79% of night-titled videos were labelled night (4% mislabelled day) and 91% of
day-titled day (3% mislabelled night); the rest fall in `unknown`. The labels come from titles
(weak), the two thresholds were chosen on the same 111 videos (a split-half check preferred cut-offs in
the same range: 60-75 / 90-95), and the earlier values (55 / 80) labelled only 62% of the
night-titled videos correctly. Per-frame brightness is logged in `decisions.csv`
(`frame_brightness`) so the thresholds can be re-fit for other footage. Without frames the
label comes from title words (`night`, `sunset`, `noche`, `夜`, ...) or stays `unknown`.

## Validation

**What was measured** (22 to 27 December 2026, thumbnail frames, Ultralytics 8.4.253, `yolo26n.pt`). First set:

* **Positives:** 195 random videos from PedX-Insight's curated `mapping.csv` (videos its
  author kept for analysis). Not hand-checked: some may be unusable in ways the filters should
  catch.
* **Negatives:** 399 search results (`videoDuration=medium`) for ten queries that should *not*
  count as on-profile road-user footage, 40 each: easy (`morning routine vlog`, `cooking recipe
  tutorial`, `podcast interview full episode`, `minecraft survival lets play`, `piano tutorial
  for beginners`) and hard (`Tokyo drone footage 4K`, `city traffic timelapse 4K`, `GTA 5
  driving around the city gameplay`, `train cab ride driver view`, `car interior review
  walkaround`). **These are weak labels:** a query result is not guaranteed to be off-topic
  (several "timelapse" results are real driving videos), so specificity is a lower bound,
  especially for that group.
* Intervals are 95% Wilson intervals. Sensitivity = share of curated videos kept;
  specificity = share of negatives rejected.

**Results, metadata filter + YOLO (the default `--filter yolo` configuration):**

| Configuration | Sensitivity (curated kept) | Specificity (negatives rejected) |
|---|---|---|
| Metadata filter only | 96.9% [93.5-98.6] (189/195) | 41.6% [36.9-46.5] (166/399) |
| YOLO street-scene only | 88.7% [83.5-92.4] (173/195) | 82.0% [77.9-85.4] (327/399) |
| **Metadata + YOLO street-scene (default)** | **86.2% [80.6-90.3] (168/195)** | **89.7% [86.4-92.3] (358/399)** |
| Metadata + YOLO + `--require-person` | 36.4% [30.0-43.4] (71/195) | 93.7% [90.9-95.7] (374/399) |

The six curated videos the metadata filter rejected were all longer than 3 hours.

Negatives rejected by the default configuration, by group: cooking, podcast, game, music, vlog,
GTA and train cab 100% (40/40 each); drone 98% (39/40); timelapse 85% (33/39); **car interior and
showroom walkarounds only 15%** (6/40). A vehicle detector scores car reviews as street scenes.

**Results, vision-language models, first set** (same videos, metadata filter + mean P(yes) over the
3 frames, bfloat16 on CUDA). ROC-AUC is that of the model score alone:

| Checkpoint | ROC-AUC | Threshold | Sensitivity | Specificity |
|---|---|---|---|---|
| Molmo3-8B | 0.975 | 0.2 (chosen on this set) | 95.4% (186/195) | 97.7% (390/399) |
| Molmo3-8B | 0.975 | 0.5 | 84.6% (165/195) | 98.5% (393/399) |
| InternVL3-8B | 0.971 | 0.5 | 95.4% (186/195) | 96.2% (384/399) |
| InternVL3.5-8B | 0.969 | 0.5 | 94.9% (185/195) | 97.0% (387/399) |
| Qwen3.5-9B | 0.971 | 0.5 | 83.6% (163/195) | 98.2% (392/399) |
| InternVL3-1B | 0.960 | 0.5 | 92.3% (180/195) | 98.5% (393/399) |
| Qwen3.5-0.8B | 0.947 | 0.5 | 92.8% (181/195) | 96.2% (384/399) |

Six of the negatives that Molmo3-8B and InternVL3-8B keep are real driving videos (label errors in
the timelapse group). This set cannot separate the best models, and Molmo3's threshold was chosen
on it.

**Confirmatory set.** 572 other curated videos (seed 2027) and 570 results of twelve new hard queries
([validation_queries_confirm.json](../scripts/validation_queries_confirm.json)), without any video of
the first set. The thresholds and this rule were fixed before the videos were collected: Molmo3-8B
becomes the default if the 95% bootstrap interval of its sensitivity difference to InternVL3-8B
stays above -2 points and its specificity is higher (exact McNemar p < 0.05). Both conditions held:

| Metadata filter + | Threshold | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| **Molmo3-8B (default)** | **0.2** | **0.990** | **93.9% [91.6-95.6] (537/572)** | **90.9% [88.2-93.0] (518/570)** |
| InternVL3-8B | 0.5 | 0.983 | 92.7% [90.2-94.5] (530/572) | 88.2% [85.3-90.6] (503/570) |
| InternVL3.5-8B | 0.5 | 0.975 | 92.5% [90.0-94.4] (529/572) | 84.7% [81.6-87.5] (483/570) |
| YOLO | 0.5 | - | 85.7% [82.6-88.3] (490/572) | 75.1% [71.4-78.5] (428/570) |

* **Molmo3-8B minus InternVL3-8B:** sensitivity +1.2 points [0.0, 2.4], specificity +2.6 points
  [0.5, 4.6], ROC-AUC +0.007 [0.003, 0.011]. InternVL3-8B alone kept 26 negatives, Molmo3-8B alone 11
  (p = 0.020).
* **Robustness:** an AI assistant viewed the thumbnails of these 37 negatives without knowing which
  model kept them. None is clear road footage. Three are borderline (a motorcycle ride on a dirt
  track, two harbour walks), all kept by InternVL3-8B. Without them the count is 23 to 11 (p = 0.058).
* **Resolution:** on a random subset of 293 curated and 296 negative videos, 1280x720 versions of the
  same frames did not improve Molmo3-8B (ROC-AUC 0.992 against 0.993). Its specificity at 0.2 was 88.5%
  against 92.2%, equal to InternVL3-8B at 720p, and its sensitivity was 96.2% at both resolutions. The
  crawler therefore keeps the 320x180 thumbnails. With `--frame-source stream` a threshold of 0.3 may
  fit better (94.9% and 92.9% on this subset); it was not confirmed on other videos.

[vlm_scores.csv](../data/validation/vlm_scores.csv) holds the label, group and scores of every video.
Checkpoint revisions: Molmo3-8B `41612eb8`, InternVL3-8B `259a3b64`, InternVL3.5-8B `741a7d03`,
Qwen3.5-9B `c2022362`, Qwen3.5-0.8B `2fc06364`. The two Qwen models ran on
Transformers 5.15.0 and torch 2.13; every other result comes from Transformers 5.27. InternVL3-8B
was scored on the first set with torch 2.16 and again with torch 2.13: 2 of 594 decisions changed.

Reproduce with `scripts/validate_filters.py` (`collect`, `score --vlm-model allenai/Molmo3-8B`,
`report`). For the confirmatory set pass `--seed 2027 --n-pos 600 --per-query 50 --queries
scripts/validation_queries_confirm.json --exclude FIRST_SET/set.json` to `collect`. YouTube's search
results change over time, so a new collection will differ.

**Caveats.** Weak labels (above); three low-resolution frames per video, so these numbers
may not transfer to frames read from the stream; the curated set is one research group's selection and
mostly English-titled urban driving; only the brightness thresholds and Molmo3's 0.2
were tuned, all others are defaults; no precision estimate for a real crawl (that depends on what the
search returns). The brightness check also showed that PedX-Insight's own curated
`time_of_day` flags are unreliable as ground truth (e.g. "South Mumbai - Morning Ride" and
"Driving Bel Air" are flagged night; only 2 of 10 night-flagged videos had a night title).

## Failing closed

* A model that cannot load raises an error; the crawler exits instead of continuing
  unfiltered.
* A video that cannot be checked (stream refused with `--frame-source stream`, ffmpeg error,
  model error) is recorded as `error` and not accepted.
* After `--max-consecutive-errors` such errors in a row the run stops and saves its results.

## Installing

```bash
pip install -e ".[yolo]"        # or ".[vlm]"; stream frames also need ffmpeg on PATH
```

Windows: `winget install ffmpeg`; macOS: `brew install ffmpeg`; Debian/Ubuntu:
`apt install ffmpeg`. Thumbnail frames need neither ffmpeg nor yt-dlp. For a GPU, use
`uv sync --extra vlm`, which installs CUDA builds of `torch`.

Troubleshooting:

* The vision-language model hangs while loading: `from_pretrained` contacts the Hugging Face hub even when
  the weights are cached. Once the model is downloaded, set `HF_HUB_OFFLINE=1`.
* A shared GPU: inference can stall for minutes while another job saturates it. The crawler
  has no GPU timeout; run on `--device cpu` (about 11 s per video for the 1B model on 3
  frames) or wait.
* Ultralytics downloads `yolo26n.pt` (5 MB) into the current directory on first use;
  `*.pt` is git-ignored.

## One-off check of a single video

```bash
python crawler/video_quality_filter_yolo.py VIDEO_ID --duration 1500
python crawler/video_quality_filter_vlm.py VIDEO_ID --duration 1500 --model OpenGVLab/InternVL3-1B-hf
```
