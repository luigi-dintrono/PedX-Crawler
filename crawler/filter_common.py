"""Shared quality-filter machinery (no ML dependencies).

* MetadataFilter - the cheap stage-1 checks on YouTube metadata. Always on in the
  crawler (unless --no-metadata-filter), independent of the visual backends.
* FrameSampler   - grabs frames spread across the whole video with yt-dlp and ffmpeg.
* ThumbnailSampler - YouTube's public thumbnail frames, for when the stream is refused.
* VisualFilter   - base class for the stage-2 backends (YOLO, vision-language model): sample
  frames, score each one, aggregate, and report a FilterResult that distinguishes
  "rejected" from "could not be checked" (error=True).

Everything fails closed: a video that cannot be checked is never accepted.
"""

import re
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

# Rejected for every profile. Matched case-insensitively on whole words (substring
# for CJK/Thai, which do not separate words with spaces).
COMMON_NEGATIVE_KEYWORDS = (
    # not continuous real-world footage
    'compilation',
    'fails',
    'meme',
    'memes',
    'try not to laugh',
    'prank',
    'reaction',
    # video games / simulators that look like driving footage
    'gameplay',
    'gta',
    'gta 5',
    'gta v',
    'euro truck simulator',
    'ets2',
    'city car driving',
    'beamng',
    'forza horizon',
    'minecraft',
    'roblox',
    'simulator',
    # altered playback speed corrupts PedX-Insight's walking/crossing-speed estimates
    'timelapse',
    'time lapse',
    'time-lapse',
    'hyperlapse',
    'sped up',
    'fast motion',
    # YouTube Shorts tag
    '#shorts',
)

# Altered playback speed written as a pattern, e.g. "3x Speed", "2X faster", "x4 speed",
# "fast forward". Keyword matching cannot express these (the digit is part of the word).
NEGATIVE_PATTERNS = (
    r'(?<![\w.])\d+(?:\.\d+)?\s*[x×]\s*(?:speed|faster|fast)\b',
    r'(?<![\w.])[x×]\s*\d+(?:\.\d+)?\s*(?:speed|faster|fast)\b',
    r'\bfast[- ]?forward',
    r'\b(?:speed(?:ed)?[- ]?up|sped[- ]?up)\b',
)
_NEGATIVE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in NEGATIVE_PATTERNS]

# Title words for the time-of-day fallback (used only when frames were not analysed).
TITLE_TIME_OF_DAY = (
    (
        'night',
        (
            'night',
            'nighttime',
            'night drive',
            'noche',
            'nocturno',
            'nuit',
            'nacht',
            'notte',
            'ночь',
            'ночной',
            'ночная',
            'gece',
            'malam',
            '夜',
            '밤',
        ),
    ),
    ('evening', ('evening', 'dusk', 'sunset', 'atardecer', 'abend', 'вечер')),
    ('morning', ('morning', 'dawn', 'sunrise', 'mañana', 'morgen', 'утро', 'утренний')),
    ('afternoon', ('afternoon', 'midday', 'noon')),
)

# Frame-brightness day/night thresholds (median over frames of mean luma, 0-255).
# Calibrated on 111 YouTube city-driving videos labelled from unambiguous title cues
# ("night", "morning", ...; weak labels) using their thumbnail frames: night-titled videos
# had median brightness 49 (quartiles 36-64), day-titled 120 (110-140). Lit cities at night
# are not very dark, so the night cut-off is higher than intuition suggests. With these
# values 79% of night-titled videos were labelled night (4% mislabelled day) and 91% of
# day-titled day (3% mislabelled night); the rest fall in the 'unknown' band. Re-fit the
# two numbers from decisions.csv (`frame_brightness`) for other kinds of footage.
NIGHT_MAX_LUMA = 65.0
DAY_MIN_LUMA = 95.0


def _uses_word_boundaries(keyword: str) -> bool:
    # Scripts from Thai (U+0E00) upwards in this list (Thai, CJK, Kana, Hangul) do not
    # put spaces between words, so a word-boundary match would never fire there.
    return all(ord(ch) < 0x0E00 for ch in keyword)


def compile_keywords(keywords: Iterable[str]) -> list[tuple[str, 're.Pattern']]:
    compiled = []
    for kw in keywords:
        kw = kw.strip().lower()
        if not kw:
            continue
        body = re.escape(kw)
        pattern = rf'(?<!\w){body}(?!\w)' if _uses_word_boundaries(kw) else body
        compiled.append((kw, re.compile(pattern, re.IGNORECASE)))
    return compiled


def first_match(compiled: Sequence[tuple[str, 're.Pattern']], text: str) -> str | None:
    for kw, pattern in compiled:
        if pattern.search(text):
            return kw
    return None


_TITLE_TOD = [(label, compile_keywords(words)) for label, words in TITLE_TIME_OF_DAY]


def time_of_day_from_title(title: str) -> str:
    """'Tokyo Night Drive 4K' -> 'night'; no time word -> 'unknown'."""
    for label, compiled in _TITLE_TOD:
        if first_match(compiled, title or ''):
            return label
    return 'unknown'


def time_of_day_from_brightness(lumas: Sequence[float]) -> str:
    """Median frame luma -> 'night' / 'day' / 'unknown' (see thresholds above)."""
    if not lumas:
        return 'unknown'
    m = median(lumas)
    if m <= NIGHT_MAX_LUMA:
        return 'night'
    if m >= DAY_MIN_LUMA:
        return 'day'
    return 'unknown'


BAR_MAX_LUMA = 6  # an edge row/column whose brightest pixel is <= this is a black bar


def strip_black_bars(gray):
    """Crop letterbox / pillarbox bars from the edges of a grayscale PIL image.

    A bar is an edge row/column that is near-pure black throughout (brightest pixel <=
    BAR_MAX_LUMA), and bars are only removed when the opposite side has one of similar
    thickness - real letterboxing is centred, whereas a dark night scene is rarely black
    to the same depth at both edges (sensor noise alone lifts a full row above the
    threshold). At most a quarter of each dimension per side is removed, so a dark frame
    is never cropped down to its few bright pixels."""
    w, h = gray.size
    # Bounding box of everything brighter than black, limited to a quarter per side.
    box = gray.point(lambda value: 255 * (value > BAR_MAX_LUMA)).getbbox() or (w, h, 0, 0)
    left, top = min(box[0], w // 4), min(box[1], h // 4)
    right, bottom = max(box[2], w - w // 4), max(box[3], h - h // 4)
    if abs(top - (h - bottom)) > max(2, h // 50):  # not symmetric: a dark scene, not bars
        top, bottom = 0, h
    if abs(left - (w - right)) > max(2, w // 50):
        left, right = 0, w
    return gray.crop((left, top, right, bottom))


def frame_luma(path: str) -> float:
    """Mean luma (ITU-R 601, 0-255) of an image file, excluding letterbox bars."""
    from PIL import Image, ImageStat

    with Image.open(path) as img:
        return float(ImageStat.Stat(strip_black_bars(img.convert('L'))).mean[0])


def parse_hms(value: str) -> int | None:
    """'H:MM:SS' / 'MM:SS' / 'SS' -> seconds, None when unparseable."""
    try:
        parts = [int(p) for p in str(value).strip().split(':')]
    except ValueError:
        return None
    seconds = 0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


def video_duration_seconds(video: dict[str, Any]) -> int | None:
    """Duration from the crawler's integer 'duration_seconds', else its 'end_time'."""
    raw = video.get('duration_seconds')
    if raw not in (None, ''):
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    if video.get('end_time'):
        return parse_hms(video['end_time'])
    return None


@dataclass
class FilterResult:
    accepted: bool
    stage: str  # 'metadata' or 'visual'
    reason: str
    score: float | None = None
    error: bool = False  # the check could not be performed (download/model failure)
    details: dict[str, Any] = field(default_factory=dict)


class MetadataFilter:
    """Stage 1: reject from YouTube metadata alone (no download, no ML)."""

    def __init__(
        self,
        min_duration: int = 240,
        max_duration: int | None = 3 * 3600,
        negative_keywords: Iterable[str] = COMMON_NEGATIVE_KEYWORDS,
        required_keywords: Iterable[str] | None = None,
        max_upload_months: int | None = None,
        reference_date: datetime | None = None,
    ):
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.negative = compile_keywords(negative_keywords)
        self.required = compile_keywords(required_keywords) if required_keywords else None
        self.shorts_tag = compile_keywords(['#shorts'])
        self.max_upload_months = max_upload_months
        # A fixed reference date (run start, or --until) keeps the age check
        # reproducible instead of drifting with datetime.now() on every call.
        self.reference_date = reference_date or datetime.now(UTC)

    def check(self, video: dict[str, Any]) -> FilterResult:
        def reject(reason):
            return FilterResult(False, 'metadata', reason)

        live = (video.get('live_broadcast') or 'none').lower()
        if live in ('live', 'upcoming'):
            return reject(f"live broadcast ({live})")

        duration = video_duration_seconds(video)
        if not duration:
            return reject("duration unknown or zero (live stream or still processing)")
        if duration < self.min_duration:
            return reject(f"too short: {duration}s < {self.min_duration}s")
        if self.max_duration and duration > self.max_duration:
            return reject(f"too long: {duration}s > {self.max_duration}s")

        if (video.get('projection') or '').lower() == '360':
            return reject("360-degree video")

        title = video.get('name') or ''
        tags = ' '.join(video.get('tags') or [])
        searchable = f"{title} {tags} {video.get('description') or ''}"
        hit = first_match(self.negative, title + ' ' + tags)
        if hit:
            return reject(f"negative keyword: '{hit}'")
        for pattern in _NEGATIVE_PATTERNS:
            m = pattern.search(title + ' ' + tags)
            if m:
                return reject(f"altered playback speed: '{m.group(0)}'")
        if first_match(self.shorts_tag, searchable):
            return reject("YouTube Short (#shorts)")

        if self.max_upload_months:
            published = parse_published_at(video.get('published_at'))
            if published:
                months = (self.reference_date - published).days / 30.4375
                if months > self.max_upload_months:
                    return reject(f"too old: {months:.1f} months > {self.max_upload_months}")

        if self.required is not None and not first_match(self.required, title + ' ' + tags):
            return reject("no profile keyword in title/tags")

        return FilterResult(True, 'metadata', "passed metadata checks")


def parse_published_at(value: str | None) -> datetime | None:
    """YouTube publishedAt ('2024-05-01T12:00:00Z') -> aware UTC datetime."""
    if not value:
        return None
    try:
        return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


class SamplingError(RuntimeError):
    """Frames could not be obtained (download / ffmpeg failure)."""


class StreamUnavailableError(SamplingError):
    """The video stream cannot be read in this run at all (refused, bot check, missing tool),
    as opposed to a problem with one video. `--frame-source auto` switches to thumbnails."""


class AccessDeniedError(StreamUnavailableError):
    """YouTube refused the media request; see README, "Visual filter access"."""

    HINT = (
        "YouTube refused the media request. Supply login cookies with "
        "--ytdlp-cookies, or install a yt-dlp PO-token provider plugin "
        "(e.g. bgutil-ytdlp-pot-provider); see README, 'Visual filter access'."
    )

    def __init__(self, detail=403):
        super().__init__(f"{self.HINT} [{f'HTTP {detail}' if isinstance(detail, int) else detail}]")


# yt-dlp's wording when YouTube stops serving this IP address or session.
_REFUSED_RE = re.compile(
    r"not a bot|HTTP Error 4(?:03|29)|rate-limited by YouTube|content isn.t available, try again later", re.IGNORECASE
)


# ffmpeg's wording for a refused playlist and a refused segment.
_HTTP_REFUSED_RE = re.compile(r'(?:HTTP error|Server returned) 40[13]\b')
MEDIA_REFUSED = 'the media server refused the request'


def last_line(error) -> str:
    """Last line of an error message, or the exception type when it has none."""
    lines = str(error).strip().splitlines()
    return lines[-1] if lines else type(error).__name__


@dataclass
class Frame:
    path: str
    timestamp: float | None  # seconds into the video; None when the source does not say


def detect_js_runtime() -> str | None:
    """yt-dlp needs a JavaScript runtime to solve YouTube's challenges; prefer deno
    (yt-dlp's default), then node."""
    for runtime in ('deno', 'node'):
        if shutil.which(runtime):
            return runtime
    return None


class FrameSampler:
    """Sample frames evenly across a video: one frame at the midpoint of each of n
    equal bins (e.g. 10%, 30%, 50%, 70%, 90% for n=5). The opening seconds are usually
    intros/title cards and are a poor proxy for the whole video.

    yt-dlp (Python API) resolves the stream URL; one ffmpeg process per timestamp seeks
    into it, all in parallel. HLS playlists are read directly; other formats go through a
    localhost range-chunking proxy (see video_access.py). Only the index and the segments
    around each timestamp are transferred."""

    source = 'stream'

    def __init__(
        self,
        temp_dir: str = 'tmp',
        n_frames: int = 5,
        max_height: int = 720,
        cookies_file: str | None = None,
        js_runtime: str | None = 'auto',
        timeout: int = 45,
    ):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.n_frames = max(1, n_frames)
        self.max_height = max_height
        self.cookies_file = cookies_file
        self.js_runtime = detect_js_runtime() if js_runtime == 'auto' else js_runtime
        self.timeout = timeout  # per ffmpeg call

    def timestamps(self, duration: float | None) -> list[float]:
        if not duration or duration <= 2:
            return [0.0]
        last = max(0.0, duration - 2.0)
        return [round(min(last, (i + 0.5) * duration / self.n_frames), 1) for i in range(self.n_frames)]

    def _ffmpeg_command(self, source_url: str, t: float, frame_path: Path, headers: dict[str, str]) -> list[str]:
        # A refused HLS segment is only named at warning level; the error itself says 'Invalid data'.
        cmd = ['ffmpeg', '-nostdin', '-loglevel', 'warning', '-y']
        if headers:
            cmd += ['-headers', ''.join(f'{key}: {value}\r\n' for key, value in headers.items())]
        return [*cmd, '-ss', str(t), '-i', source_url, '-frames:v', '1', '-q:v', '2', str(frame_path)]

    def _grab(self, video_id: str, source_url: str, t: float, headers: dict[str, str]) -> Frame | str:
        """One frame at `t`, or the reason it could not be extracted."""
        frame_path = self.temp_dir / f'{video_id}.{t:.1f}.jpg'
        try:
            r = subprocess.run(
                self._ffmpeg_command(source_url, t, frame_path, headers),
                capture_output=True,
                text=True,
                errors='replace',
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return f"ffmpeg timed out at {t}s"
        if r.returncode == 0 and frame_path.exists():
            return Frame(str(frame_path), t)
        if _HTTP_REFUSED_RE.search(r.stderr or ''):
            return MEDIA_REFUSED
        return last_line(r.stderr) if (r.stderr or '').strip() else f"ffmpeg exit {r.returncode}"

    def _grab_all(self, video_id: str, source_url: str, times: list[float], headers=None) -> list[Frame | str]:
        with ThreadPoolExecutor(min(len(times), 8)) as pool:
            return list(pool.map(lambda t: self._grab(video_id, source_url, t, headers or {}), times))

    def sample(self, video_id: str, url: str, duration: float | None) -> list[Frame]:
        from video_access import ChunkedRangeProxy, StreamRefused, resolve_stream

        try:
            stream = resolve_stream(url, self.max_height, self.cookies_file, self.js_runtime)
        except ImportError as e:
            raise StreamUnavailableError(f"yt-dlp is not installed ({e})") from e
        except Exception as e:
            reason = last_line(e)
            if _REFUSED_RE.search(reason):
                raise AccessDeniedError(reason) from e
            raise SamplingError(f"yt-dlp could not resolve a stream: {reason}") from e

        times = self.timestamps(duration)
        refused = None
        try:
            if stream.is_hls:
                results = self._grab_all(video_id, stream.url, times, stream.headers)
                if MEDIA_REFUSED in results:
                    refused = 403
            else:
                with ChunkedRangeProxy(stream) as proxy:
                    results = self._grab_all(video_id, proxy.url, times)
                    refused = proxy.upstream_status
        except StreamRefused as e:
            if e.status not in (401, 403, 429):  # a problem with one video, not a refused session
                raise SamplingError(str(e)) from e
            raise AccessDeniedError(e.status) from e
        except FileNotFoundError as e:
            raise StreamUnavailableError("ffmpeg is not installed or not on PATH") from e

        frames = [r for r in results if isinstance(r, Frame)]
        if len(frames) >= (len(times) + 1) // 2:
            return frames
        # Fewer than half: the frames would not be spread across the video, so do not
        # pretend they are.
        if refused in (401, 403):
            raise AccessDeniedError(refused)
        errors = [r for r in results if isinstance(r, str)]
        raise SamplingError(f"only {len(frames)} of {len(times)} frames could be extracted ({errors[-1]})")

    def cleanup(self, video_id: str) -> None:
        for path in self.temp_dir.glob(f'{video_id}.*'):
            try:
                path.unlink()
            except OSError as e:
                print(f"    Warning: could not delete temp file {path}: {e}")


THUMBNAIL_NAMES = ('mq1', 'mq2', 'mq3')  # 320x180 auto-generated frames
THUMBNAIL_URL = 'https://i.ytimg.com/vi/{video_id}/{name}.jpg'


class ThumbnailSampler:
    """Frames from YouTube's auto-generated thumbnails (`mq1`, `mq2`, `mq3`).

    These are public 320x180 stills taken from the video itself (commonly documented as
    roughly the 25%, 50% and 75% marks; YouTube does not guarantee the positions), served
    from i.ytimg.com with no token, login, yt-dlp or ffmpeg. Trade-offs versus
    FrameSampler: only 3 frames, low resolution (small pedestrians can be missed),
    positions unknown (timestamps are None), but they work when the stream is refused.
    `decisions.csv` records `frame_source` for every verdict."""

    source = 'thumbnails'

    def __init__(
        self,
        temp_dir: str = 'tmp',
        names: Sequence[str] = THUMBNAIL_NAMES,
        timeout: int = 20,
        min_frames: int = 2,
        session=None,
    ):
        import requests

        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.names = tuple(names)
        self.timeout = timeout
        self.min_frames = min_frames
        self.session = session or requests.Session()

    def sample(self, video_id: str, url: str, duration: float | None) -> list[Frame]:
        import requests

        def fetch(name: str) -> Frame | str:
            try:
                r = self.session.get(THUMBNAIL_URL.format(video_id=video_id, name=name), timeout=self.timeout)
            except requests.RequestException as e:
                return str(e)
            if r.status_code != 200 or not r.content:
                return f"HTTP {r.status_code} for {name}"
            path = self.temp_dir / f'{video_id}.{name}.jpg'
            path.write_bytes(r.content)
            return Frame(str(path), None)

        with ThreadPoolExecutor(len(self.names)) as pool:
            results = list(pool.map(fetch, self.names))
        frames = [r for r in results if isinstance(r, Frame)]
        if len(frames) < self.min_frames:
            errors = [r for r in results if isinstance(r, str)]
            raise SamplingError(f"only {len(frames)} of {len(self.names)} thumbnail frames available ({errors[-1]})")
        return frames

    def cleanup(self, video_id: str) -> None:
        for path in self.temp_dir.glob(f'{video_id}.*'):
            try:
                path.unlink()
            except OSError as e:
                print(f"    Warning: could not delete temp file {path}: {e}")


class AutoSampler:
    """Try the full-stream sampler; once the stream turns out to be unavailable (refused, bot
    check, ffmpeg or yt-dlp missing), use thumbnails for the rest of the run instead of
    failing on every video. `last_source` says which one produced the most recent frames."""

    def __init__(self, stream: FrameSampler, thumbnails: ThumbnailSampler):
        self.stream = stream
        self.thumbnails = thumbnails
        self.stream_blocked = False
        self.last_source = ''

    def sample(self, video_id: str, url: str, duration: float | None) -> list[Frame]:
        if not self.stream_blocked:
            try:
                frames = self.stream.sample(video_id, url, duration)
                self.last_source = self.stream.source
                return frames
            except StreamUnavailableError as e:
                self.stream_blocked = True
                self.stream.cleanup(video_id)
                print(
                    "    Note: the video stream is unavailable; using thumbnail frames "
                    f"(3 low-res frames) for the rest of this run. Reason: {e}"
                )
        frames = self.thumbnails.sample(video_id, url, duration)
        self.last_source = self.thumbnails.source
        return frames

    def cleanup(self, video_id: str) -> None:
        self.stream.cleanup(video_id)
        self.thumbnails.cleanup(video_id)


FRAME_SOURCES = ('auto', 'stream', 'thumbnails')


def make_sampler(frame_source: str, temp_dir: str = 'tmp', n_frames: int = 5, **stream_kwargs):
    """Build the frame sampler for --frame-source (auto | stream | thumbnails)."""
    if frame_source not in FRAME_SOURCES:
        raise ValueError(f"frame_source must be one of {FRAME_SOURCES}, got {frame_source!r}")
    if frame_source == 'thumbnails':
        return ThumbnailSampler(temp_dir=temp_dir)
    stream = FrameSampler(temp_dir=temp_dir, n_frames=n_frames, **stream_kwargs)
    if frame_source == 'stream':
        return stream
    return AutoSampler(stream, ThumbnailSampler(temp_dir=temp_dir))


# Default checkpoint per --filter value. `internvl3` keeps the model that was the default before Molmo3.
VLM_DEFAULT_MODELS = {'vlm': 'allenai/Molmo3-8B', 'internvl3': 'OpenGVLab/InternVL3-8B-hf'}

# Molmo3's P(yes) runs lower than that of the other models: at 0.5 it rejects 11.7% of the curated
# videos in the confirmatory set, at 0.2 0.9%. The metadata filter rejects a further share. Chosen on
# one set and confirmed on another (QUALITY_FILTER_README.md, Validation).
MODEL_THRESHOLDS = {'allenai/Molmo3-8B': 0.2}


def default_threshold(model_name: str) -> float:
    return MODEL_THRESHOLDS.get(model_name, 0.5)


class VisualFilter:
    """Base class for stage-2 backends. Subclasses implement score_frames()."""

    backend = 'base'
    model_name = ''

    def __init__(
        self,
        threshold: float = 0.5,
        sampler=None,
        temp_dir: str = 'tmp',
        n_frames: int = 5,
        frame_source: str = 'thumbnails',
        **sampler_kwargs,
    ):
        self.threshold = threshold
        self.sampler = sampler or make_sampler(frame_source, temp_dir, n_frames, **sampler_kwargs)

    def score_frames(self, paths: list[str]) -> tuple[list[float], list[dict[str, Any]]]:
        """Return a score in [0, 1] per frame plus per-frame audit details."""
        raise NotImplementedError

    def decide(self, scores: list[float], frame_details: list[dict[str, Any]]) -> tuple[bool, float, str]:
        score = sum(scores) / len(scores) if scores else 0.0
        verdict = score >= self.threshold
        return verdict, score, f"mean frame score {score:.3f} {'>=' if verdict else '<'} {self.threshold}"

    def check(self, video: dict[str, Any]) -> FilterResult:
        video_id, url = video.get('id', ''), video.get('video_url', '')
        if not video_id or not url:
            return FilterResult(False, 'visual', "missing video id or URL", error=True)
        try:
            frames = self.sampler.sample(video_id, url, video_duration_seconds(video))
            paths = [f.path for f in frames]
            lumas = [round(frame_luma(p), 1) for p in paths]
            scores, frame_details = self.score_frames(paths)
        except SamplingError as e:
            return FilterResult(
                False,
                'visual',
                f"frame sampling failed: {e}",
                error=True,
                details={'access_denied': isinstance(e, StreamUnavailableError)},
            )
        except Exception as e:  # model/runtime failure: cannot judge -> do not accept
            return FilterResult(False, 'visual', f"{self.backend} error: {e}", error=True)
        finally:
            self.sampler.cleanup(video_id)
        accepted, score, reason = self.decide(scores, frame_details)
        details = {
            'frame_source': getattr(self.sampler, 'last_source', '') or getattr(self.sampler, 'source', ''),
            'frame_timestamps': [f.timestamp for f in frames],
            'frame_scores': [round(s, 3) for s in scores],
            'frame_brightness': lumas,
            'frame_details': frame_details,
            'time_of_day': time_of_day_from_brightness(lumas),
        }
        return FilterResult(accepted, 'visual', reason, score=round(score, 4), details=details)
