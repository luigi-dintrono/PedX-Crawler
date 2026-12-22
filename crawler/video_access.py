"""Reaching a YouTube video's bytes so ffmpeg can seek into it.

`resolve_stream` picks a format with the yt_dlp Python API and returns its URL + headers.
HLS formats come first: YouTube serves their short segments to clients without a PO token
or login, and ffmpeg fetches only the segments around a timestamp.

The direct `https` formats are the fallback. Without a PO token YouTube only answers
*bounded* range requests for them (`Range: bytes=a-b` -> 206); the open-ended
`Range: bytes=a-` that ffmpeg sends returns 403 or stalls. `ChunkedRangeProxy` closes that
gap: a tiny localhost HTTP server that ffmpeg reads from and that streams the bytes from
upstream in bounded chunks.
"""

import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

# android_vr URLs reject single ranged requests above ~6 MiB (measured: 6.1 MiB); web
# clients allow ~10 MiB. 4 MiB is safe for both.
CHUNK_BYTES = 4 * 1024 * 1024
_RANGE_RE = re.compile(r'bytes=(\d*)-(\d*)')

# Prefer HLS and H.264 (decodes everywhere), then other video-only streams <= max_height, then
# a combined stream. Video-only is enough: only frames are needed, never audio.
FORMAT_SELECTOR = (
    'bv*[height<={h}][protocol^=m3u8][vcodec^=avc1]/bv*[height<={h}][protocol^=m3u8]/'
    'bv*[height<={h}][protocol^=http][vcodec^=avc1]/bv*[height<={h}][protocol^=http]/'
    'b[height<={h}]/bv*/b'
)


class StreamRefused(RuntimeError):
    """googlevideo refused the media request (typically HTTP 403: no PO token / cookies)."""

    def __init__(self, status: int | None):
        super().__init__(f"media server refused the request (HTTP {status})")
        self.status = status


@dataclass
class Stream:
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    filesize: int | None = None
    format_id: str = ''
    height: int | None = None
    is_hls: bool = False


@lru_cache(maxsize=4)
def _downloader(max_height: int, cookies_file: str | None, js_runtime: str | None):
    """One YoutubeDL per configuration: it keeps the parsed player code between videos."""
    import yt_dlp

    opts = {
        'quiet': True,
        'no_warnings': True,
        'noplaylist': True,
        'skip_download': True,
        'format': FORMAT_SELECTOR.format(h=max_height),
        'socket_timeout': 30,
        'retries': 2,
    }
    if cookies_file:
        opts['cookiefile'] = cookies_file
    if js_runtime:
        opts['js_runtimes'] = {js_runtime: {}}
    return yt_dlp.YoutubeDL(opts)


def resolve_stream(
    video_url: str, max_height: int = 720, cookies_file: str | None = None, js_runtime: str | None = None
) -> Stream:
    """Pick a format with yt-dlp and return its direct URL (no download)."""
    downloader = _downloader(max_height, cookies_file, js_runtime)
    try:
        info = downloader.extract_info(video_url, download=False)
    finally:
        downloader.save_cookies()  # YouTube rotates them; the shared instance is never closed
    chosen = (info.get('requested_formats') or [info])[0]  # the video part of a merge
    if not chosen.get('url'):
        raise RuntimeError('yt-dlp returned no direct URL for the selected format')
    return Stream(
        url=chosen['url'],
        headers=dict(chosen.get('http_headers') or {}),
        filesize=chosen.get('filesize') or chosen.get('filesize_approx'),
        format_id=str(chosen.get('format_id', '')),
        height=chosen.get('height'),
        is_hls=str(chosen.get('protocol', '')).startswith('m3u8'),
    )


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):  # keep the crawl's console clean
        pass

    def _bounds(self):
        total = self.server.total
        start, end = 0, total - 1
        m = _RANGE_RE.fullmatch((self.headers.get('Range') or '').strip())
        if m:
            if m.group(1):
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), total - 1)
            elif m.group(2):  # suffix range: the last N bytes
                start = max(0, total - int(m.group(2)))
        return start, end, bool(m)

    def _send_head(self, start, end, partial):
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(max(0, end - start + 1)))
        if partial:
            self.send_header('Content-Range', f'bytes {start}-{end}/{self.server.total}')
        if self.close_connection:  # unannounced, ffmpeg reuses the closed socket and every seek fails
            self.send_header('Connection', 'close')
        self.end_headers()

    def do_HEAD(self):
        start, end, partial = self._bounds()
        self._send_head(start, end, partial)

    def do_GET(self):
        # One request per connection: if upstream refuses mid-stream the body is short,
        # and closing the socket lets the client see the truncation immediately instead
        # of waiting for the missing bytes.
        self.close_connection = True
        start, end, partial = self._bounds()
        if start > end:
            self.send_error(416)
            return
        self._send_head(start, end, partial)
        pos = start
        try:
            while pos <= end:
                stop = min(pos + CHUNK_BYTES - 1, end)
                headers = {**self.server.headers, 'Range': f'bytes={pos}-{stop}'}
                with self.server.session.get(self.server.url, headers=headers, stream=True, timeout=30) as upstream:
                    if upstream.status_code != 206:
                        self.server.upstream_status = upstream.status_code
                        return  # truncated body; ffmpeg reports the short read
                    for block in upstream.iter_content(64 * 1024):
                        self.wfile.write(block)
                pos = stop + 1
        except (BrokenPipeError, ConnectionError, requests.RequestException):
            pass  # ffmpeg got what it needed and hung up (or the network dropped)


class ChunkedRangeProxy:
    """Context manager: `with ChunkedRangeProxy(stream) as proxy:`; `proxy.url` is an
    http://127.0.0.1 URL that ffmpeg can open and seek in. Bound to localhost only."""

    def __init__(self, stream: Stream):
        self.stream = stream
        self._server: ThreadingHTTPServer | None = None

    def _probe_total(self, session) -> int:
        headers = {**self.stream.headers, 'Range': 'bytes=0-0'}
        with session.get(self.stream.url, headers=headers, timeout=30, stream=True) as r:
            m = re.fullmatch(r'bytes \d+-\d+/(\d+)', r.headers.get('Content-Range', ''))
            if r.status_code != 206 or not m:
                raise StreamRefused(r.status_code)
            return int(m.group(1))

    def __enter__(self) -> 'ChunkedRangeProxy':
        session = requests.Session()
        try:
            total = self._probe_total(session)
        except Exception:
            session.close()
            raise
        self._server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
        self._server.daemon_threads = True
        self._server.total = total
        self._server.url = self.stream.url
        self._server.headers = self.stream.headers
        self._server.session = session
        self._server.upstream_status = None
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    @property
    def url(self) -> str:
        return f'http://127.0.0.1:{self._server.server_address[1]}/video'

    @property
    def upstream_status(self) -> int | None:
        """HTTP status of the first refused upstream chunk request, if any (e.g. 403)."""
        return self._server.upstream_status if self._server else None

    def __exit__(self, *exc):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server.session.close()
        return False
