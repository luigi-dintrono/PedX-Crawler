#!/usr/bin/env python3
"""
PedX Crawler - YouTube road-user video discovery for the PedX pipeline.

Discovers YouTube videos per city and writes a discovery CSV for PedX-Insight.
What it searches for is set by a search profile (default: `dashcam`, matching the
curated PedX-Insight dataset); see search_profiles.py. Every examined candidate is
recorded with its search provenance and filter decision under <output dir>/runs/<run id>/.
"""

import argparse
import csv
import glob
import html
import os
import re
import sys
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

# Windows consoles default to a legacy code page (cp1252); printing a video title
# containing an emoji then raises UnicodeEncodeError, which the search loop's
# catch-all turns into a silently discarded search term. Force UTF-8 with
# replacement so no title can crash a crawl.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from contracts import CONTRACT_FIELDS, IDENTITY_FIELDS, city_identity, contract_values
from dotenv import load_dotenv
from filter_common import (
    COMMON_NEGATIVE_KEYWORDS,
    VLM_DEFAULT_MODELS,
    FilterResult,
    MetadataFilter,
    default_threshold,
    time_of_day_from_title,
)
from gazetteer import Gazetteer
from googleapiclient.errors import HttpError
from provenance import DecisionLog, environment_info, new_run_id, redact_argv, utc_now, write_manifest
from search_profiles import PROFILES, VALID_DEFINITIONS, VALID_DURATIONS, SearchStream, build_streams, resolve_languages
from youtube_api import build_youtube

# The visual filters are imported lazily inside create_quality_filter() so the heavy ML
# dependencies (torch, ultralytics, transformers, ...) are only needed when enabled.

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# CSV schema. Columns are only ever APPENDED (downstream readers index by name and
# --append widens older files in place), never reordered or removed.
CSV_FIELDNAMES = [
    'id',
    'name',
    'city',
    'video',
    'video_url',
    'time_of_day',
    'start_time',
    'end_time',
    'region_code',
    'channel_name',
    'channel_url',
    'published_at',
    'country_code',
    'duration_seconds',
    'view_count',
    'like_count',
    'comment_count',
    'thumbnail_url',
    'latitude',
    'longitude',
    # v0.2: content metadata + provenance (all from calls the crawler already makes)
    'channel_id',
    'definition',
    'projection',
    'default_audio_language',
    'live_broadcast',
    'time_of_day_source',
    'country_code_source',
    'search_profile',
    'search_query',
    'search_language',
    'search_duration',
    'search_rank',
    'filter_backend',
    'filter_score',
    'run_id',
    'frame_source',
    *CONTRACT_FIELDS,
]

SEARCH_PAGE_SIZE = 50  # search.list maximum; a page costs 100 units whatever its size
DETAIL_PARTS = 'snippet,contentDetails,statistics,recordingDetails'  # 1 unit per 50 ids


API_RETRIES = 3  # exponential backoff by the client library: 5xx, 429, 403 rateLimitExceeded, network


def is_quota_error(error: HttpError) -> bool:
    return 'quotaExceeded' in str(error)


def stops_the_run(error: HttpError) -> bool:
    """Errors every later request would hit too: spent quota, or a key that is invalid or not allowed."""
    text = str(error)
    if re.search('rate_?limit_?exceeded', text, re.I):  # still throttled after the retries, but it will recover
        return False
    # An invalid or expired key is a 400 like any other bad request, so only its text identifies it.
    return is_quota_error(error) or error.status_code in (401, 403) or bool(re.search('api[ _]key', text, re.I))


class QuotaTracker:
    """Tracks YouTube API quota usage."""

    def __init__(self, daily_limit: int = 10000):
        self.daily_limit = daily_limit
        self.used_quota = 0
        self.search_cost = 100  # Cost per search request
        self.video_details_cost = 1  # Cost per video details request

    def add_search_request(self, count: int = 1):
        """Add search request cost to quota usage."""
        self.used_quota += self.search_cost * count

    def add_video_details_request(self, count: int = 1):
        """Add video details request cost to quota usage (1 unit per call, any #IDs)."""
        self.used_quota += self.video_details_cost * count

    def get_remaining_quota(self) -> int:
        """Get remaining quota."""
        return max(0, self.daily_limit - self.used_quota)

    def get_quota_percentage(self) -> float:
        """Get quota usage percentage."""
        if self.daily_limit <= 0:
            return 0.0
        return (self.used_quota / self.daily_limit) * 100

    def can_make_search_request(self) -> bool:
        """Check if we can make a search request."""
        return self.get_remaining_quota() >= self.search_cost

    def get_status(self) -> str:
        """Get quota status string."""
        remaining = self.get_remaining_quota()
        percentage = self.get_quota_percentage()
        return f"Quota: {self.used_quota:,}/{self.daily_limit:,} ({percentage:.1f}%) - {remaining:,} remaining"


class VisualFilterBroken(RuntimeError):
    """Raised when the visual filter keeps failing (access denied, model error, ...), so
    the run stops instead of burning quota on candidates it cannot judge."""


@dataclass
class Candidate:
    """One search result, with where it came from."""

    stream: SearchStream
    page: int
    rank: int
    video_id: str
    snippet: dict[str, Any]


def interleave(pages: list[list[Candidate]]) -> list[Candidate]:
    """Round-robin by rank across pages: s1#1, s2#1, s1#2, s2#2, ... so that no single
    stream (language / duration bucket) gets priority within a sampling round."""
    out = []
    for i in range(max((len(p) for p in pages), default=0)):
        out.extend(page[i] for page in pages if i < len(page))
    return out


class YouTubeDiscovery:
    """Discovers YouTube videos for a city over one or more search streams."""

    def __init__(
        self,
        api_key: str | None = None,
        quota_tracker: QuotaTracker | None = None,
        metadata_filter: MetadataFilter | None = None,
        visual_filter=None,
        decision_log: DecisionLog | None = None,
        sampling: str = 'balanced',
        max_pages: int = 10,
        definition: str = 'any',
        run_id: str = '',
        profile: str = '',
        youtube=None,
        max_consecutive_errors: int = 5,
        on_accept=None,
    ):
        self.youtube = youtube if youtube is not None else build_youtube(api_key)
        self.quota_tracker = quota_tracker or QuotaTracker()
        self.metadata_filter = metadata_filter
        self.visual_filter = visual_filter
        self.decision_log = decision_log
        self.sampling = sampling
        self.max_pages = max_pages
        self.definition = definition
        self.run_id = run_id
        self.profile = profile
        self.max_consecutive_errors = max_consecutive_errors
        self.consecutive_visual_errors = 0
        # Stats from the most recent search_city() call (for the run summary/manifest).
        self.last_stats: dict[str, int] = {}
        self.on_accept = on_accept
        self.city_context = {}
        self.quota_stopped = False
        self.had_errors = False

    # --- search ---------------------------------------------------------------

    def search_city(
        self,
        city: str,
        streams: list[SearchStream],
        max_results: int,
        published_after: str,
        published_before: str | None = None,
        region_code: str | None = None,
        seen_ids: set | None = None,
        country_code: str = '',
    ) -> list[dict[str, Any]]:
        """Collect up to `max_results` accepted videos for one city.

        sampling='balanced': each round fetches one page from EVERY active stream and
        examines the candidates interleaved by rank, so the sample's composition does
        not depend on stream order (costs >= one page per stream).
        sampling='greedy': streams are paged round-robin and the city stops as soon as
        the target is met (cheapest; the first stream dominates).

        `seen_ids` is shared across cities/runs; IDs are marked seen only once actually
        examined, so candidates beyond the cap stay discoverable later.
        """
        seen = seen_ids if seen_ids is not None else set()
        kept: list[dict[str, Any]] = []
        stats = {'pages': 0, 'examined': 0, 'kept': 0, 'rejected_metadata': 0, 'rejected_visual': 0, 'errors': 0}
        self.last_stats = stats
        self.quota_stopped = False
        quota_stop = False
        print(
            f"  Searching for {max_results} videos in {city} over {len(streams)} search stream(s) [{self.sampling}]..."
        )

        while len(kept) < max_results and stats['pages'] < self.max_pages and not quota_stop:
            active = [s for s in streams if not s.exhausted]
            if not active:
                print(f"  All search streams exhausted for {city}")
                break
            round_pages = []
            for stream in active:
                if stats['pages'] >= self.max_pages or len(kept) >= max_results:
                    break
                if not self.quota_tracker.can_make_search_request():
                    print(f"  QUOTA WARNING: Not enough quota to continue searching. {self.quota_tracker.get_status()}")
                    quota_stop = True
                    self.quota_stopped = True
                    break
                page = self._fetch_page(stream, published_after, published_before, region_code)
                stats['pages'] += 1
                if self.sampling == 'greedy':
                    self._examine(page, city, kept, max_results, seen, stats, region_code, country_code)
                else:
                    round_pages.append(page)
            if round_pages:
                self._examine(interleave(round_pages), city, kept, max_results, seen, stats, region_code, country_code)

        stats['kept'] = len(kept)
        self.last_stats = stats
        print(f"  Search complete: kept {len(kept)} of {stats['examined']} examined ({stats['pages']} search page(s))")
        return kept

    def _fetch_page(
        self, stream: SearchStream, published_after: str, published_before: str | None, region_code: str | None
    ) -> list[Candidate]:
        params = {
            'q': stream.query,
            'part': 'id,snippet',
            'type': 'video',
            'maxResults': SEARCH_PAGE_SIZE,
            'order': 'relevance',
            'publishedAfter': published_after,
        }
        if published_before:
            params['publishedBefore'] = published_before
        if stream.duration and stream.duration != 'any':
            params['videoDuration'] = stream.duration
        if self.definition and self.definition != 'any':
            params['videoDefinition'] = self.definition
        if stream.language:
            params['relevanceLanguage'] = stream.language
        if region_code:
            params['regionCode'] = region_code
        if stream.page_token:
            params['pageToken'] = stream.page_token
        try:
            response = self.youtube.search().list(**params).execute(num_retries=API_RETRIES)
        except HttpError as e:
            if stops_the_run(e):
                raise
            print(f"  Error searching {stream.label()}: {e}")
            self.had_errors = True
            stream.exhausted = True
            return []
        except Exception as e:
            print(f"  Unexpected error searching {stream.label()}: {e}")
            self.had_errors = True
            stream.exhausted = True
            return []
        finally:
            self.quota_tracker.add_search_request()

        stream.pages += 1
        candidates = []
        items = response.get('items', [])
        for i, item in enumerate(items):
            try:
                video_id = item['id']['videoId']
                snippet = item['snippet']
            except (KeyError, TypeError):
                # Guard against malformed items so one bad entry does not abort the batch.
                continue
            candidates.append(Candidate(stream, stream.pages, stream.items_seen + i + 1, video_id, snippet))
        stream.items_seen += len(items)

        token = response.get('nextPageToken')
        if not token or token in stream.seen_page_tokens:
            stream.exhausted = True
            print(f"  Exhausted {stream.label()} after {stream.pages} page(s)")
        else:
            stream.seen_page_tokens.add(token)
            stream.page_token = token
        return candidates

    def _examine(
        self,
        candidates: list[Candidate],
        city: str,
        kept: list[dict[str, Any]],
        max_results: int,
        seen: set,
        stats: dict[str, int],
        region_code: str | None,
        country_code: str,
    ) -> None:
        fresh, batch_ids = [], set()
        for c in candidates:
            if c.video_id in seen or c.video_id in batch_ids:
                continue
            batch_ids.add(c.video_id)
            fresh.append(c)
        # One videos.list call per 50 IDs (1 unit) instead of one per video.
        details_by_id = self._get_video_details_batch([c.video_id for c in fresh])

        for c in fresh:
            if len(kept) >= max_results:
                break
            details = details_by_id.get(c.video_id)
            if not details:
                # Detail fetch missing/failed: leave it unseen so a later run can retry.
                continue
            seen.add(c.video_id)  # mark seen only once actually examined
            stats['examined'] += 1
            video = self._build_video_data(c, details, city, region_code)
            video.update(self.city_context)
            result = self._judge(video)

            self._track_visual_errors(result)
            video['frame_source'] = result.details.get('frame_source', '')
            frames_tod = result.details.get('time_of_day', 'unknown')
            if frames_tod != 'unknown':
                video['time_of_day'], video['time_of_day_source'] = frames_tod, 'frames'
            self._log_decision(c, video, result, city, country_code)

            short_title = video['name'][:60]
            if self._breaker_tripped(result):
                print(f"    [ERR] {short_title} - {result.stage}: {result.reason}")
                stats['errors'] += 1
                raise VisualFilterBroken(
                    f"{self.consecutive_visual_errors} visual checks in a row could not be completed; "
                    f"last: {result.reason}"
                )
            if result.accepted:
                video['filter_backend'] = self._backend_label()
                video['filter_score'] = '' if result.score is None else result.score
                kept.append(video)
                stats['kept'] = len(kept)
                # Persist at acceptance, rather than waiting for the whole city to
                # finish. An interrupt, quota exception or breaker cannot lose it.
                if self.on_accept:
                    self.on_accept(video)
                print(f"    [OK] {short_title}")
            else:
                if result.error:
                    stats['errors'] += 1
                elif result.stage == 'metadata':
                    stats['rejected_metadata'] += 1
                else:
                    stats['rejected_visual'] += 1
                print(f"    [{'ERR' if result.error else 'NO'}] {short_title} - {result.stage}: {result.reason}")

    def _track_visual_errors(self, result: FilterResult) -> None:
        if result.stage == 'visual':
            self.consecutive_visual_errors = self.consecutive_visual_errors + 1 if result.error else 0

    def _breaker_tripped(self, result: FilterResult) -> bool:
        return (
            result.error
            and result.stage == 'visual'
            and self.max_consecutive_errors > 0
            and self.consecutive_visual_errors >= self.max_consecutive_errors
        )

    def _judge(self, video: dict[str, Any]) -> FilterResult:
        result = FilterResult(True, 'none', 'no filters enabled')
        if self.metadata_filter:
            result = self.metadata_filter.check(video)
            if not result.accepted:
                return result
        if self.visual_filter:
            result = self.visual_filter.check(video)
        return result

    def _backend_label(self) -> str:
        if self.visual_filter:
            return getattr(self.visual_filter, 'backend', 'visual')
        return 'metadata' if self.metadata_filter else 'none'

    def _log_decision(
        self, c: Candidate, video: dict[str, Any], result: FilterResult, city: str, country_code: str
    ) -> None:
        if not self.decision_log:
            return
        details = result.details
        visual = result.stage == 'visual'
        self.decision_log.write(
            {
                **{key: video.get(key, '') for key in CONTRACT_FIELDS},
                'run_id': self.run_id,
                'city': city,
                'country_code': country_code,
                'profile': self.profile,
                'search_query': c.stream.query,
                'search_language': c.stream.language or '',
                'search_duration': c.stream.duration,
                'search_page': c.page,
                'search_rank': c.rank,
                'video_id': c.video_id,
                'title': video['name'],
                'channel_id': video['channel_id'],
                'published_at': video['published_at'],
                'duration_seconds': video['duration_seconds'],
                'definition': video['definition'],
                'projection': video['projection'],
                'live_broadcast': video['live_broadcast'],
                'default_audio_language': video['default_audio_language'],
                'stage': result.stage,
                'decision': 'error' if result.error else ('accept' if result.accepted else 'reject'),
                'reason': result.reason,
                'score': '' if result.score is None else result.score,
                'backend': self.visual_filter.backend if (visual and self.visual_filter) else '',
                'model': getattr(self.visual_filter, 'model_name', '') if visual else '',
                'threshold': getattr(self.visual_filter, 'threshold', '') if visual else '',
                'frame_timestamps': details.get('frame_timestamps', ''),
                'frame_scores': details.get('frame_scores', ''),
                'frame_brightness': details.get('frame_brightness', ''),
                'time_of_day': video['time_of_day'],
                'frame_source': details.get('frame_source', ''),
            }
        )

    def _build_video_data(
        self, c: Candidate, details: dict[str, Any], city: str, region_code: str | None
    ) -> dict[str, Any]:
        """Assemble a CSV row from a search result + its videos.list item.

        All fields come from parts already fetched (1 unit per 50 videos), so the
        enrichment costs no extra quota.
        """
        snippet = details.get('snippet') or c.snippet
        content = details.get('contentDetails', {}) or {}
        stats = details.get('statistics', {}) or {}
        recording = details.get('recordingDetails', {}) or {}
        location = recording.get('location', {}) or {}
        duration_iso = content.get('duration', 'PT0S')

        # Search results are HTML-escaped (e.g. "Ben &amp; Jerry&#39;s"); unescape both sources.
        title = html.unescape(snippet.get('title', '') or c.snippet.get('title', ''))
        channel_name = html.unescape(snippet.get('channelTitle', ''))
        channel_id = snippet.get('channelId', '')
        thumbnails = snippet.get('thumbnails', {}) or {}
        thumbnail = (thumbnails.get('high') or thumbnails.get('default') or {}).get('url', '')
        time_of_day = time_of_day_from_title(title)

        return {
            'id': c.video_id,
            'name': title,
            'city': city,
            'video': c.video_id,
            'video_url': f"https://www.youtube.com/watch?v={c.video_id}",
            'time_of_day': time_of_day,
            'start_time': '0:00',
            'end_time': self._format_duration(duration_iso),
            'region_code': region_code or 'UNKNOWN',
            'channel_name': channel_name,
            'channel_url': f"https://www.youtube.com/channel/{channel_id}",
            'published_at': snippet.get('publishedAt', ''),
            'duration_seconds': self._iso_duration_seconds(duration_iso),
            'view_count': stats.get('viewCount', ''),
            'like_count': stats.get('likeCount', ''),
            'comment_count': stats.get('commentCount', ''),
            'thumbnail_url': thumbnail,
            'latitude': location.get('latitude', ''),
            'longitude': location.get('longitude', ''),
            'channel_id': channel_id,
            'definition': content.get('definition', ''),
            'projection': content.get('projection', ''),
            'default_audio_language': snippet.get('defaultAudioLanguage') or snippet.get('defaultLanguage') or '',
            'live_broadcast': snippet.get('liveBroadcastContent') or c.snippet.get('liveBroadcastContent', ''),
            'time_of_day_source': 'title' if time_of_day != 'unknown' else 'none',
            'search_profile': self.profile,
            'search_query': c.stream.query,
            'search_language': c.stream.language or '',
            'search_duration': c.stream.duration,
            'search_rank': c.rank,
            'run_id': self.run_id,
            **contract_values(
                {
                    'city': city,
                    'country_code': region_code,
                    'run_id': self.run_id,
                    'discovered_at': utc_now(),
                    'recording_date': recording.get('recordingDate') or '',
                    'recording_date_source': 'uploader_metadata' if recording.get('recordingDate') else 'unknown',
                    'clip_start_seconds': 0,
                    'clip_end_seconds': self._iso_duration_seconds(duration_iso),
                    'sampling_strategy': self.sampling,
                    'search_order': 'relevance',
                }
            ),
            # Used by the metadata filter only; not CSV columns (dropped on write).
            'description': snippet.get('description', ''),
            'tags': snippet.get('tags') or [],
        }

    def _get_video_details_batch(self, video_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch details for many videos, 50 IDs per videos.list call.

        videos.list costs 1 quota unit regardless of how many IDs (or parts) are
        requested, so batching turns up to 50 single-video lookups into one.
        """
        details: dict[str, dict[str, Any]] = {}
        for start in range(0, len(video_ids), 50):
            chunk = video_ids[start : start + 50]
            if not chunk:
                continue
            try:
                request = self.youtube.videos().list(part=DETAIL_PARTS, id=','.join(chunk))
                response = request.execute(num_retries=API_RETRIES)
                self.quota_tracker.add_video_details_request()  # 1 unit per call
                for item in response.get('items', []):
                    details[item['id']] = item
            except HttpError as e:
                if stops_the_run(e):
                    raise  # stop the run instead of quietly continuing to spend quota
                print(f"Error getting video details batch: {e}")
                self.had_errors = True  # up to 50 candidates were never examined
            except Exception as e:
                print(f"Error getting video details batch: {e}")
                self.had_errors = True
        return details

    @staticmethod
    def _format_duration(duration: str) -> str:
        """Format an ISO 8601 duration (e.g. PT1H2M3S) as H:MM:SS."""
        seconds = YouTubeDiscovery._iso_duration_seconds(duration)
        return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"

    @staticmethod
    def _iso_duration_seconds(duration: str) -> int:
        """Convert an ISO 8601 duration (e.g. PT1H2M3S, P1DT2H) to total seconds."""
        match = re.fullmatch(r'P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?', duration or '')
        if not match:
            return 0
        days, hours, minutes, seconds = (int(g or 0) for g in match.groups())
        return days * 86400 + hours * 3600 + minutes * 60 + seconds


# --- cities ---------------------------------------------------------------------


@dataclass
class CityEntry:
    name: str
    country_code: str | None = None  # from cities.txt ("City,CC")
    local_name: str | None = None  # from cities.txt ("City,CC,Local name")
    admin1_code: str | None = None
    geonameid: int | None = None


@dataclass
class CityPlan:
    entry: CityEntry
    country_code: str  # resolved ISO2 or 'UNKNOWN'
    country_code_source: str  # 'cities_file' | 'gazetteer' | 'none'
    languages: list[str | None]
    streams: list[SearchStream]
    geonameid: int | None = None
    latitude: float | None = None
    longitude: float | None = None
    ambiguous: bool = False
    stats: dict[str, int] = field(default_factory=dict)
    city_id: str = ''
    admin1_code: str = ''


def load_cities(file_path: str) -> list[CityEntry]:
    """Load cities from a CSV-style text file, one city per line ('#' starts a comment):

        City[,CC[,Local name[,admin1 code[,GeoNames ID]]]]

    Quote names that contain a comma ("Washington, D.C.",US). An empty CC or UNKNOWN leaves
    the country to the gazetteer. The local name is used in non-English search queries.
    """
    entries = []
    try:
        with open(file_path, encoding='utf-8-sig', newline='') as f:
            lines = [line.strip() for line in f if line.strip() and not line.lstrip().startswith('#')]
        for line in lines:  # one at a time, so an unbalanced quote cannot swallow the following cities
            try:
                row = next(csv.reader([line], skipinitialspace=True, strict=True))
            except csv.Error as e:
                raise ValueError(f"line {line!r}: {e}") from e
            name, cc, local, admin1, geo = (*(cell.strip() for cell in row), '', '', '', '')[:5]
            if not name:
                raise ValueError(f"no city name in line {line!r}")
            entries.append(
                CityEntry(
                    name=name,
                    country_code=cc.upper() if cc.upper() not in ('', 'UNKNOWN') else None,
                    local_name=local or None,
                    admin1_code=admin1 or None,
                    geonameid=int(geo) if geo else None,
                )
            )
    except FileNotFoundError:
        print(f"Error: Cities file not found at {file_path}")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading cities file: {e}")
        sys.exit(1)
    return entries


def plan_city(
    entry: CityEntry, gazetteer: Gazetteer, profile, language_spec: str, durations: list[str], all_terms: bool
) -> CityPlan:
    """Resolve a city's country/language and build its search streams."""
    if entry.country_code and gazetteer.available:
        # YouTube rejects every search with an unknown regionCode, so catch 'UK' or 'FRANCE' here.
        iso2 = gazetteer.country_code(entry.country_code)
        if not iso2:
            raise ValueError(f"unknown country code '{entry.country_code}' for city '{entry.name}'")
        entry = replace(entry, country_code=iso2)
    city_info = gazetteer.resolve_city(entry.name, entry.country_code, entry.admin1_code, entry.geonameid)
    if entry.country_code:
        cc, source = entry.country_code, 'cities_file'
    elif city_info:
        cc, source = city_info.country_code, 'gazetteer'
    else:
        cc, source = 'UNKNOWN', 'none'
    country = gazetteer.country(cc) if cc != 'UNKNOWN' else None
    country_languages = [country.primary_language] if country and country.primary_language else []
    languages = resolve_languages(language_spec, profile, country_languages)
    streams = build_streams(profile, entry.name, languages, durations, all_terms=all_terms, local_name=entry.local_name)
    geo = entry.geonameid or (city_info.geonameid if city_info and not city_info.ambiguous else None)
    admin = entry.admin1_code or (city_info.admin1_code if city_info and not city_info.ambiguous else '')
    return CityPlan(
        entry=entry,
        country_code=cc,
        country_code_source=source,
        languages=languages,
        streams=streams,
        geonameid=city_info.geonameid if city_info else None,
        latitude=city_info.latitude if city_info else None,
        longitude=city_info.longitude if city_info else None,
        ambiguous=bool(city_info and city_info.ambiguous),
        city_id=city_identity(entry.name, cc, admin, geo),
        admin1_code=admin,
    )


# --- CSV I/O --------------------------------------------------------------------


def convert_date_to_iso(since_date: str) -> str:
    """Convert YYYY-MM-DD date to ISO 8601 format for YouTube API."""
    try:
        date_obj = datetime.strptime(since_date, '%Y-%m-%d')
        return date_obj.strftime('%Y-%m-%dT00:00:00Z')
    except ValueError:
        print(f"Error: Invalid date format '{since_date}'. Please use YYYY-MM-DD format.")
        sys.exit(1)


def load_seen_ids(paths: list[str]) -> set:
    """Load video IDs from existing discovery CSV(s) so a new crawl can skip them
    (cross-run dedup — avoids re-spending search/detail quota on known videos)."""
    seen = set()
    for path in paths:
        try:
            # utf-8-sig transparently strips a BOM (else the first column would be
            # keyed '﻿id' and every id would be missed).
            with open(path, newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    video_id = (row.get('id') or '').strip()
                    if video_id:
                        seen.add(video_id)
        except FileNotFoundError:
            print(f"Warning: --exclude-existing file not found: {path}")
        except Exception as e:
            print(f"Warning: could not read '{path}': {e}")
    return seen


def numbered_siblings(output_path: str) -> list[str]:
    """Existing files that `get_unique_filename` named after `output_path` (d.csv -> d_1.csv, d_2.csv)."""
    stem, ext = os.path.splitext(output_path)
    numbered = re.compile(re.escape(os.path.basename(stem)) + r'_\d+' + re.escape(ext))
    return [p for p in glob.glob(f'{glob.escape(stem)}_*{glob.escape(ext)}') if numbered.fullmatch(os.path.basename(p))]


def get_unique_filename(output_path: str) -> str:
    """Get a unique filename by adding a number if the file already exists."""
    if not os.path.exists(output_path):
        return output_path
    directory = os.path.dirname(output_path)
    name, ext = os.path.splitext(os.path.basename(output_path))
    counter = 1
    while True:
        new_path = os.path.join(directory, f"{name}_{counter}{ext}")
        if not os.path.exists(new_path):
            return new_path
        counter += 1


def save_to_csv(videos: list[dict[str, Any]], output_path: str, append: bool = False) -> str:
    """Save video data to CSV.

    Default: write to a unique, non-conflicting filename.
    append=True: append rows to output_path (writing the header only when the file
    is being created), for incremental / top-up crawls.
    """
    # Ensure output directory exists (skip when --output is a bare filename,
    # where os.path.dirname returns '' and os.makedirs('') would raise).
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    if append:
        # Treat a missing OR empty file as new, so a header is still written.
        has_content = os.path.exists(output_path) and os.path.getsize(output_path) > 0
        if has_content:
            # Appending rows with a different column set than the existing header
            # would produce a ragged, misaligned CSV, so the header must match.
            with open(output_path, newline='', encoding='utf-8-sig') as existing:
                existing_header = next(csv.reader(existing), [])
            if existing_header != CSV_FIELDNAMES:
                # Columns are only ever APPENDED to CSV_FIELDNAMES, so a file written
                # by an older version has a header that is a strict prefix of the
                # current one and can be widened losslessly. Upgrade it in place and
                # append, instead of silently diverting the run to a new file (which
                # left the target file never growing and the diverted IDs outside the
                # next run's dedup set, re-spending quota on the same videos).
                if existing_header and existing_header == CSV_FIELDNAMES[: len(existing_header)]:
                    _upgrade_csv_schema(output_path)
                    print(
                        f"Note: upgraded '{output_path}' from {len(existing_header)} to "
                        f"{len(CSV_FIELDNAMES)} columns before appending."
                    )
                else:
                    fallback = get_unique_filename(output_path)
                    print(
                        f"Warning: '{output_path}' has an incompatible CSV header; "
                        f"writing to '{fallback}' instead of appending."
                    )
                    return _write_rows(fallback, videos, write_header=True, mode='w')
        return _write_rows(output_path, videos, write_header=not has_content, mode='a')

    return _write_rows(get_unique_filename(output_path), videos, write_header=True, mode='w')


def _upgrade_csv_schema(path: str) -> None:
    """Rewrite a prefix-schema discovery CSV in place with the full current header.

    Rows are widened by filling the newly added columns with ''. The rewrite goes to a
    temporary file and is swapped in with os.replace, so an interrupted upgrade cannot
    leave the original truncated.
    """
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    tmp = path + '.upgrading'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (row.get(key) or '') for key in CSV_FIELDNAMES})
    os.replace(tmp, path)


def _write_rows(path: str, videos: list[dict[str, Any]], write_header: bool, mode: str) -> str:
    """Write video rows to a CSV, dropping any fields not in the schema."""
    with open(path, mode, newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_FIELDNAMES, extrasaction='ignore')
        if write_header:
            writer.writeheader()
        writer.writerows(videos)
        csvfile.flush()
        os.fsync(csvfile.fileno())
    return path


# --- filters --------------------------------------------------------------------


def create_quality_filter(filter_type: str, **kwargs):
    """Create a visual (stage-2) filter. Imports are lazy so the crawler runs with only
    the core dependencies when visual filtering is not requested."""
    if filter_type == "yolo":
        from video_quality_filter_yolo import VideoQualityFilter

        return VideoQualityFilter(**kwargs)
    elif filter_type in VLM_DEFAULT_MODELS:
        from video_quality_filter_vlm import VideoQualityFilterVLM

        visual_filter = VideoQualityFilterVLM(**kwargs)
        visual_filter.backend = filter_type  # recorded as `filter_backend` in discovery.csv
        return visual_filter
    else:
        raise ValueError(f"Unknown filter type: {filter_type}. Choose 'yolo', 'vlm' or 'internvl3'.")


def parse_choice_list(raw: str, valid: tuple[str, ...], flag: str) -> list[str]:
    values = [v.strip() for v in raw.split(',') if v.strip()]
    bad = [v for v in values if v not in valid]
    if bad or not values:
        print(f"Error: {flag} accepts a comma-separated list of {', '.join(valid)} (got '{raw}')")
        sys.exit(2)
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='PedX Crawler - discover YouTube road-user videos by city')
    parser.add_argument('--api-key', help='YouTube API key')
    parser.add_argument('--api-key-file', help='Path to file containing YouTube API key')
    parser.add_argument(
        '--cities-file',
        default='data/cities.txt',
        help='Cities file: one "City", "City,CC" or "City,CC,Local name" per line',
    )
    parser.add_argument('--output', default='data/outputs/discovery.csv', help='Output CSV file path')
    parser.add_argument(
        '--append', action='store_true', help='Append to --output instead of writing a new numbered file'
    )
    parser.add_argument(
        '--exclude-existing',
        action='append',
        metavar='CSV',
        default=None,
        help='Skip video IDs already present in this discovery CSV (repeatable) to avoid re-spending quota',
    )
    parser.add_argument(
        '--runs-dir',
        default=None,
        help='Where run provenance (manifest.json, decisions.csv) goes (default: <output dir>/runs)',
    )
    parser.add_argument(
        '--max-results', type=int, default=None, help='Maximum results per city (deprecated, use --per-city)'
    )
    parser.add_argument(
        '--per-city', type=int, default=None, help='Target number of accepted videos per city (default 50)'
    )
    parser.add_argument('--since', default='2020-01-01', help='Only videos published after this date (YYYY-MM-DD)')
    parser.add_argument(
        '--until',
        default=None,
        help='Only videos published before this date (YYYY-MM-DD); fixes the window for reproducible crawls',
    )
    parser.add_argument('--quota-limit', type=int, default=10000, help='Daily quota limit (default: 10000)')
    parser.add_argument(
        '--dry-run', action='store_true', help='Print the plan + quota estimate and exit without any API calls'
    )
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose output')

    search = parser.add_argument_group('search')
    search.add_argument(
        '--profile',
        choices=sorted(PROFILES),
        default='dashcam',
        help='What to search for (default: dashcam, matching the curated PedX-Insight dataset)',
    )
    search.add_argument(
        '--languages',
        default='auto',
        help="Query languages: 'auto' (country's language + English), 'none' (English, no relevanceLanguage), or codes like 'ja,en'",
    )
    search.add_argument(
        '--video-duration',
        default=None,
        help="YouTube videoDuration filter(s), comma-separated from any,short,medium,long (default: profile's)",
    )
    search.add_argument(
        '--definition',
        choices=VALID_DEFINITIONS,
        default=None,
        help="YouTube videoDefinition filter (default: profile's; 'high' = HD only)",
    )
    search.add_argument(
        '--sampling',
        choices=['balanced', 'greedy'],
        default='balanced',
        help='balanced: every search stream contributes each round (>= 1 page per stream); greedy: stop as soon as the target is met (cheapest)',
    )
    search.add_argument(
        '--max-pages-per-city',
        type=int,
        default=10,
        help='Search pages (100 units each) allowed per city (default: 10)',
    )
    search.add_argument(
        '--use-multiple-search',
        action='store_true',
        help='Use every query template of the profile, not just the first per language',
    )

    meta = parser.add_argument_group('metadata filter (stage 1, always on)')
    meta.add_argument('--no-metadata-filter', action='store_true', help='Disable stage 1 (raw crawl)')
    meta.add_argument('--min-duration', type=int, default=None, help="Minimum duration in seconds (default: profile's)")
    meta.add_argument(
        '--max-duration', type=int, default=None, help="Maximum duration in seconds, 0 = no limit (default: profile's)"
    )
    meta.add_argument(
        '--max-upload-months',
        type=int,
        default=None,
        help='Reject videos older than N months before --until/run start (default: off; prefer --since)',
    )
    meta.add_argument(
        '--require-title-keywords',
        action='store_true',
        help="Also require one of the profile's (multilingual) keywords in the title or tags",
    )

    visual = parser.add_argument_group('visual filter (stage 2)')
    visual.add_argument(
        '--filter',
        choices=['none', 'yolo', 'vlm', 'internvl3'],
        default=None,
        help="Visual filter backend: 'yolo' = object detector, 'vlm' = vision-language model (Molmo3-8B), 'internvl3' = "
        "'vlm' with its earlier default InternVL3-8B; overrides --enable-quality-filter/--filter-type",
    )
    visual.add_argument(
        '--filter-type',
        choices=['yolo', 'vlm', 'internvl3'],
        default='yolo',
        help='Legacy: backend for --enable-quality-filter',
    )
    visual.add_argument('--enable-quality-filter', action='store_true', help='Legacy: enable the visual filter')
    visual.add_argument(
        '--threshold',
        type=float,
        default=None,
        help='Acceptance threshold on the mean frame score (default: 0.2 for Molmo3-8B, 0.5 for everything else)',
    )
    visual.add_argument(
        '--frames', type=int, default=5, help='Frames sampled evenly across each video (default: 5; stream source only)'
    )
    visual.add_argument(
        '--frame-source',
        choices=['thumbnails', 'stream', 'auto'],
        default='thumbnails',
        help="Where frames come from: 'thumbnails' = YouTube's 3 public 320x180 auto-generated frames (default; validated, "
        "same evidence for every video), 'stream' = 720p frames spread across the video (~7 s per video; YouTube limits "
        "guest sessions to about 300 videos per hour), 'auto' = stream until it becomes unavailable, then thumbnails",
    )
    visual.add_argument(
        '--require-person',
        action='store_true',
        help='YOLO: also require a person in a street-scene frame (off by default: it rejected 64%% of curated videos)',
    )
    visual.add_argument('--yolo-model', default='yolo26n.pt', help='Ultralytics YOLO checkpoint (default: yolo26n.pt)')
    visual.add_argument('--yolo-conf', type=float, default=0.25, help='YOLO detection confidence (default: 0.25)')
    visual.add_argument(
        '--vlm-model',
        '--internvl3-model',
        default=None,
        help='Checkpoint for --filter vlm or internvl3 (defaults: '
        + ', '.join(f'{k} = {v}' for k, v in VLM_DEFAULT_MODELS.items())
        + ')',
    )
    visual.add_argument(
        '--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'], help='Device for the vision-language model'
    )
    visual.add_argument(
        '--max-consecutive-errors',
        type=int,
        default=5,
        help='Abort the run after N visual checks in a row could not be completed (0 = never; default 5)',
    )
    visual.add_argument('--ytdlp-cookies', default=None, help='cookies.txt passed to yt-dlp for frame sampling')
    visual.add_argument(
        '--ytdlp-js-runtime',
        default='auto',
        help="JS runtime for yt-dlp ('auto' = deno or node if installed, 'none' to disable)",
    )
    visual.add_argument('--temp-dir', default='tmp', help='Directory for temporary clips/frames (default: tmp)')
    return parser


def print_plan(
    plans: list[CityPlan],
    args,
    profile,
    sampling: str,
    max_pages: int,
    definition: str,
    durations: list[str],
    metadata_desc: str,
    filter_desc: str,
    per_city: int,
) -> None:
    print(f"Profile: {profile.name} - {profile.description}")
    print(f"Published: after {args.since}" + (f", before {args.until}" if args.until else " (no end date)"))
    print(f"YouTube filters: videoDuration={','.join(durations)}, videoDefinition={definition}")
    print(f"Sampling: {sampling}, up to {max_pages} search page(s) per city, target {per_city} per city")
    print(f"Metadata filter: {metadata_desc}")
    print(f"Visual filter: {filter_desc}")
    total_min = total_max = 0
    for plan in plans:
        n = len(plan.streams)
        min_pages = 1 if sampling == 'greedy' else min(n, max_pages)
        total_min += min_pages * 100
        total_max += max_pages * 100
        note = ' (AMBIGUOUS name - add an admin1 code or GeoNames ID)' if plan.ambiguous else ''
        langs = ','.join(lang or '-' for lang in plan.languages)
        print(
            f"  {plan.entry.name} [{plan.country_code} via {plan.country_code_source}{note}; "
            f"languages {langs}; {n} stream(s)]"
        )
        for s in plan.streams:
            print(f"      {s.label()}")
    print(
        f"Estimated search quota: {total_min:,} - {total_max:,} units "
        f"(+ ~1 unit per 50 candidates for batched detail lookups)"
    )


def validate_args(parser: argparse.ArgumentParser, args, profile) -> None:
    """Reject values that would otherwise spend quota on a run that cannot return anything useful."""
    for flag in ('per_city', 'max_results', 'max_pages_per_city', 'frames'):
        value = getattr(args, flag)
        if value is not None and value < 1:
            parser.error(f"--{flag.replace('_', '-')} must be at least 1 (got {value})")
    for flag in ('threshold', 'yolo_conf'):
        value = getattr(args, flag)
        if value is not None and not 0 <= value <= 1:
            parser.error(f"--{flag.replace('_', '-')} must be between 0 and 1 (got {value})")
    if args.until and convert_date_to_iso(args.since) >= convert_date_to_iso(args.until):
        parser.error(f"--since ({args.since}) must be before --until ({args.until})")
    min_duration = profile.min_duration if args.min_duration is None else args.min_duration
    max_duration = profile.max_duration if args.max_duration is None else args.max_duration  # 0 = no limit
    if not args.no_metadata_filter and max_duration and min_duration > max_duration:
        parser.error(
            f"--min-duration ({min_duration}) exceeds --max-duration ({max_duration}); "
            f"defaults come from the {profile.name} profile"
        )
    if args.languages.strip() not in ('auto', 'none'):
        codes = [c.strip() for c in args.languages.split(',') if c.strip()]
        unknown = [c for c in codes if not profile.templates(c)]
        if unknown:
            parser.error(
                f"--languages: the {profile.name} profile has no query templates for {', '.join(unknown)}; "
                f"available: {', '.join(sorted(profile.terms))}"
            )


def main():
    """Main entry point."""
    parser = build_parser()
    args = parser.parse_args()
    load_dotenv()

    profile = PROFILES[args.profile]
    validate_args(parser, args, profile)
    durations = (
        parse_choice_list(args.video_duration, VALID_DURATIONS, '--video-duration')
        if args.video_duration
        else list(profile.video_durations)
    )
    definition = args.definition or profile.definition
    min_duration = profile.min_duration if args.min_duration is None else args.min_duration
    max_duration = profile.max_duration if args.max_duration is None else (args.max_duration or None)
    since_date_iso = convert_date_to_iso(args.since)
    until_date_iso = convert_date_to_iso(args.until) if args.until else None

    # An explicit --per-city always wins, then the deprecated --max-results, else 50.
    if args.per_city is not None:
        per_city = args.per_city
    elif args.max_results is not None:
        per_city = args.max_results
    else:
        per_city = 50

    # The unified --filter flag (when given) overrides the legacy pair.
    if args.filter is not None:
        enable_filter = args.filter != 'none'
        filter_type = args.filter if enable_filter else args.filter_type
    else:
        enable_filter = args.enable_quality_filter
        filter_type = args.filter_type
    visual_model = args.yolo_model if filter_type == 'yolo' else args.vlm_model or VLM_DEFAULT_MODELS[filter_type]
    threshold = default_threshold(visual_model) if args.threshold is None else args.threshold

    gazetteer = Gazetteer()
    if not gazetteer.available:
        print(
            "Warning: geonamescache is not installed; cities without a country code stay "
            "UNKNOWN and queries are English-only. Install it with: pip install geonamescache"
        )
    try:
        plans = [
            plan_city(entry, gazetteer, profile, args.languages, durations, args.use_multiple_search)
            for entry in load_cities(args.cities_file)
        ]
    except ValueError as e:
        print(f"Error in {args.cities_file}: {e}")
        sys.exit(1)

    negative = COMMON_NEGATIVE_KEYWORDS + profile.negative_keywords
    metadata_desc = (
        'disabled'
        if args.no_metadata_filter
        else f"{min_duration}s - {max_duration or 'no limit'}{'s' if max_duration else ''}, "
        f"{len(negative)} blocked keywords, title-keyword gate "
        f"{'on' if args.require_title_keywords else 'off'}"
        + (f", max age {args.max_upload_months} months" if args.max_upload_months else '')
    )
    filter_desc = (
        f"{filter_type} ({visual_model}, threshold {threshold}, frame source {args.frame_source}, up to {args.frames} stream frames)"
        if enable_filter
        else 'disabled'
    )

    if args.dry_run:
        print("=== DRY RUN (no API calls, no quota spent) ===")
        print_plan(
            plans,
            args,
            profile,
            args.sampling,
            args.max_pages_per_city,
            definition,
            durations,
            metadata_desc,
            filter_desc,
            per_city,
        )
        print(f"Output: {args.output}{' (append)' if args.append else ''}")
        return

    # API key
    if args.api_key:
        api_key = args.api_key
    elif args.api_key_file:
        try:
            with open(args.api_key_file) as f:
                api_key = f.read().strip()
        except FileNotFoundError:
            print(f"Error: API key file not found at {args.api_key_file}")
            sys.exit(1)
    else:
        api_key = os.getenv('YOUTUBE_API_KEY')
    if not api_key:
        print(
            "Error: YouTube API key not provided. Use --api-key, --api-key-file, or set YOUTUBE_API_KEY environment variable."
        )
        sys.exit(1)

    run_id = new_run_id()
    started = datetime.now(UTC)
    reference_date = datetime.strptime(args.until, '%Y-%m-%d').replace(tzinfo=UTC) if args.until else started

    metadata_filter = (
        None
        if args.no_metadata_filter
        else MetadataFilter(
            min_duration=min_duration,
            max_duration=max_duration,
            negative_keywords=negative,
            required_keywords=profile.title_keywords if args.require_title_keywords else None,
            max_upload_months=args.max_upload_months,
            reference_date=reference_date,
        )
    )

    visual_filter = None
    if enable_filter:
        filter_kwargs = {
            'threshold': threshold,
            'temp_dir': args.temp_dir,
            'n_frames': args.frames,
            'cookies_file': args.ytdlp_cookies,
            'frame_source': args.frame_source,
            'js_runtime': None if args.ytdlp_js_runtime == 'none' else args.ytdlp_js_runtime,
        }
        if filter_type == 'yolo':
            filter_kwargs.update(yolo_model_path=visual_model, conf=args.yolo_conf, require_person=args.require_person)
        else:
            filter_kwargs.update(model_name=visual_model, device=args.device)
        try:
            visual_filter = create_quality_filter(filter_type, **filter_kwargs)
            print(f"Visual filter ({filter_type}) initialized")
        except Exception as e:
            # Fail closed: a run that asked for filtering must not quietly produce
            # an unfiltered CSV.
            print(f"Error: could not initialize quality filter ({filter_type}): {e}")
            print("Aborting. Fix the filter setup, or run with --filter none.")
            sys.exit(1)

    runs_dir = args.runs_dir or os.path.join(os.path.dirname(args.output) or '.', 'runs')
    run_dir = os.path.join(runs_dir, run_id)
    decisions_path = os.path.join(run_dir, 'decisions.csv')
    manifest_path = os.path.join(run_dir, 'manifest.json')
    decision_log = DecisionLog(decisions_path)

    packages = ['google-api-python-client', 'geonamescache', 'yt-dlp', 'ultralytics', 'transformers', 'torch', 'Pillow']
    manifest: dict[str, Any] = {
        'run_id': run_id,
        'status': 'running',
        'started_utc': utc_now(),
        'finished_utc': None,
        'argv': redact_argv(sys.argv[1:]),
        'parameters': {
            'profile': profile.name,
            'languages': args.languages,
            'video_durations': durations,
            'definition': definition,
            'sampling': args.sampling,
            'max_pages_per_city': args.max_pages_per_city,
            'all_terms': args.use_multiple_search,
            'published_after': since_date_iso,
            'published_before': until_date_iso,
            'per_city': per_city,
            'metadata_filter': metadata_desc,
            'negative_keywords': list(negative) if metadata_filter else [],
            'visual_filter': filter_type if visual_filter else None,
            'visual_model': getattr(visual_filter, 'model_name', None),
            'threshold': threshold if visual_filter else None,
            'frames': args.frames if visual_filter else None,
            'frame_source': args.frame_source if visual_filter else None,
            'quota_limit': args.quota_limit,
        },
        'environment': environment_info(REPO_DIR, packages),
        'output_csv': None,
        'decisions_csv': decisions_path,
        'cities': [],
        'quota_used': 0,
    }
    write_manifest(manifest_path, manifest)
    print(f"Run {run_id}: provenance in {run_dir}")

    # Reserve and widen the actual output before spending quota. Accepted rows are
    # flushed there one at a time; the finalizer never reconstructs them from a
    # partially returned search_city() call.
    actual_output_path = save_to_csv([], args.output, append=args.append)
    manifest['output_csv'] = actual_output_path
    write_manifest(manifest_path, manifest)
    exclude_paths = list(args.exclude_existing or [])
    if args.append:
        exclude_paths.append(args.output)
        if actual_output_path != args.output:  # diverted: earlier runs were diverted to a sibling, too
            exclude_paths += numbered_siblings(args.output)
    global_seen = load_seen_ids(exclude_paths)
    if global_seen:
        print(f"Excluding {len(global_seen):,} already-known video ID(s) from prior CSV(s)")

    if args.verbose:
        print_plan(
            plans,
            args,
            profile,
            args.sampling,
            args.max_pages_per_city,
            definition,
            durations,
            metadata_desc,
            filter_desc,
            per_city,
        )

    all_videos: list[dict[str, Any]] = []

    def checkpoint_accept(video):
        _write_rows(actual_output_path, [video], write_header=False, mode='a')
        all_videos.append(video)

    quota_tracker = QuotaTracker(daily_limit=args.quota_limit)
    discovery = YouTubeDiscovery(
        api_key,
        quota_tracker,
        metadata_filter,
        visual_filter,
        decision_log,
        sampling=args.sampling,
        max_pages=args.max_pages_per_city,
        definition=definition,
        run_id=run_id,
        profile=profile.name,
        max_consecutive_errors=args.max_consecutive_errors,
        on_accept=checkpoint_accept,
    )

    processed: list[CityPlan] = []
    status = 'completed'
    try:
        for i, plan in enumerate(plans, 1):
            city = plan.entry.name
            if plan.ambiguous:
                print(
                    f"Warning: '{city}' is ambiguous in {plan.country_code}; supply "
                    "an admin1 code or GeoNames ID in the cities file before making city claims."
                )
            print(f"[{i}/{len(plans)}] {city} ({plan.country_code}) - {quota_tracker.get_status()}")
            region = plan.country_code if plan.country_code != 'UNKNOWN' else None
            discovery.city_context = {
                **{
                    key: value
                    for key, value in contract_values(
                        {'city_id': plan.city_id},
                        city=city,
                        country_code=plan.country_code,
                        admin1_code=plan.admin1_code,
                        geonameid=plan.geonameid if plan.city_id.startswith('geonames:') else '',
                    ).items()
                    if key in IDENTITY_FIELDS
                },
                'country_code': plan.country_code,
                'country_code_source': plan.country_code_source,
            }
            try:
                videos = discovery.search_city(
                    city,
                    plan.streams,
                    per_city,
                    since_date_iso,
                    until_date_iso,
                    region_code=region,
                    seen_ids=global_seen,
                    country_code=plan.country_code,
                )
                for v in videos:
                    v['country_code'] = plan.country_code
                    v['country_code_source'] = plan.country_code_source
                plan.stats = dict(discovery.last_stats)
                processed.append(plan)
                if discovery.quota_stopped:
                    status = 'quota_exceeded'
                    break
            except VisualFilterBroken as e:
                print(f"ABORTING: {e}")
                print(
                    "The visual filter is not working in this environment; fix it (see README, "
                    "'Visual filter access') or run with --filter none. Results so far are saved."
                )
                status = 'visual_filter_failed'
                break
            except HttpError as e:
                if is_quota_error(e):
                    print(f"QUOTA EXCEEDED: Stopping search. {quota_tracker.get_status()}")
                    print("Please wait 24 hours for quota reset or request quota increase.")
                    status = 'quota_exceeded'
                    break
                print(f"Error searching videos for {city}: {e}")
                status = 'error'
                if stops_the_run(e):
                    print("ABORTING: the API rejected the key or project, so every later search would fail too.")
                    break
            except Exception as e:
                print(f"Error searching videos for {city}: {e}")
                status = 'error'
            finally:
                plan.stats = dict(discovery.last_stats)
    except KeyboardInterrupt:
        status = 'interrupted'
        print("\nInterrupted (Ctrl-C) - saving the results gathered so far...")
    finally:
        # Always persist whatever was collected, so an interrupt / crash / quota
        # stop never discards quota-expensive results.
        decision_log.close()
        if status == 'completed' and discovery.had_errors:
            status = 'error'
        if status == 'completed' and sys.exc_info()[0] is not None:
            status = 'error'
        manifest.update(
            {
                'status': status,
                'finished_utc': utc_now(),
                'output_csv': actual_output_path,
                'quota_used': quota_tracker.used_quota,
                'cities': [
                    {
                        'city': p.entry.name,
                        'country_code': p.country_code,
                        'country_code_source': p.country_code_source,
                        'geonameid': p.geonameid,
                        'latitude': p.latitude,
                        'longitude': p.longitude,
                        'ambiguous': p.ambiguous,
                        'city_id': p.city_id,
                        'admin1_code': p.admin1_code,
                        'languages': p.languages,
                        'streams': [s.label() for s in p.streams],
                        'processed': p in processed,
                        **p.stats,
                    }
                    for p in plans
                ],
            }
        )
        write_manifest(manifest_path, manifest)

        print()
        print("=== Run summary ===")
        for plan in processed:
            st = plan.stats
            print(
                f"  {plan.entry.name}: kept {st.get('kept', 0)} / examined {st.get('examined', 0)} "
                f"(metadata rejects {st.get('rejected_metadata', 0)}, visual rejects "
                f"{st.get('rejected_visual', 0)}, errors {st.get('errors', 0)}; {st.get('pages', 0)} page(s))"
            )
        print(f"  Total: {len(all_videos)} videos across {len(processed)}/{len(plans)} cities ({status})")
        print(f"Results saved to: {actual_output_path}")
        print(f"Decisions log: {decisions_path}")
        print(f"Final quota usage: {quota_tracker.get_status()}")
    if status != 'completed':
        raise SystemExit(130 if status == 'interrupted' else 1)


if __name__ == '__main__':
    main()
