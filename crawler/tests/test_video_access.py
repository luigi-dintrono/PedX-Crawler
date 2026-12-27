"""Tests for video_access.py: the localhost range-chunking proxy and FrameSampler.sample().

The fake upstream behaves like googlevideo's android_vr URLs: only *bounded* range
requests are served (206); open-ended / absent ranges and ranges ending past a limit get 403.
"""

import re
import shutil
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import filter_common as fc
import pytest
import requests
import video_access as va

DATA = bytes(i % 251 for i in range(300_000))


def _fake_upstream(limit=None, data=DATA):
    requests_seen = []

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get('Range', '')
            requests_seen.append(rng)
            m = re.fullmatch(r'bytes=(\d+)-(\d+)', rng)
            if not m:
                self.send_error(403)
                return
            start, end = int(m.group(1)), min(int(m.group(2)), len(data) - 1)
            if limit is not None and end >= limit:
                self.send_error(403)
                return
            body = data[start : end + 1]
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(data)}')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, requests_seen


@pytest.fixture
def upstream():
    servers = []

    def make(limit=None, data=DATA):
        server, seen = _fake_upstream(limit, data)
        servers.append(server)
        return va.Stream(url=f'http://127.0.0.1:{server.server_address[1]}/v'), seen

    yield make
    for server in servers:
        server.shutdown()
        server.server_close()


def test_upstream_really_rejects_open_ended_ranges(upstream):
    stream, _ = upstream()
    assert requests.get(stream.url, headers={'Range': 'bytes=10-'}).status_code == 403
    assert requests.get(stream.url).status_code == 403


def test_proxy_serves_open_ended_ranges_with_bounded_upstream_requests(upstream, monkeypatch):
    monkeypatch.setattr(va, 'CHUNK_BYTES', 100_000)
    stream, seen = upstream()
    with va.ChunkedRangeProxy(stream) as proxy:
        r = requests.get(proxy.url, headers={'Range': 'bytes=50000-'})
        assert r.status_code == 206 and r.content == DATA[50000:]
        assert r.headers['Content-Range'] == f'bytes 50000-{len(DATA) - 1}/{len(DATA)}'
        full = requests.get(proxy.url)  # no Range: whole body, 200
        assert full.status_code == 200 and full.content == DATA
        tail = requests.get(proxy.url, headers={'Range': 'bytes=-1000'})
        assert tail.content == DATA[-1000:]
        assert requests.head(proxy.url).headers['Content-Length'] == str(len(DATA))
    assert seen and all(re.fullmatch(r'bytes=\d+-\d+', r) for r in seen)  # every upstream range bounded
    sizes = [int(r.split('-')[1]) - int(r.split('=')[1].split('-')[0]) + 1 for r in seen]
    assert max(sizes) <= 100_000


def test_proxy_records_upstream_refusal(upstream, monkeypatch):
    monkeypatch.setattr(va, 'CHUNK_BYTES', 50_000)
    stream, _ = upstream(limit=120_000)  # nothing past byte ~120k is served
    with va.ChunkedRangeProxy(stream) as proxy:
        with requests.get(proxy.url, stream=True) as r:
            try:
                body = b''.join(r.iter_content(65536))
            except requests.RequestException:
                body = b''  # truncated response is also acceptable
        assert len(body) < len(DATA)
        assert proxy.upstream_status == 403


def test_proxy_probe_refusal_raises(upstream):
    stream, _ = upstream(limit=0)
    with pytest.raises(va.StreamRefused) as exc, va.ChunkedRangeProxy(stream):
        pass
    assert exc.value.status == 403


# --- FrameSampler.sample() ------------------------------------------------------------


class _Proc:
    def __init__(self, rc=0, err=''):
        self.returncode, self.stderr = rc, err


def test_sample_extracts_one_frame_per_timestamp(tmp_path, upstream, monkeypatch):
    stream, _ = upstream()
    calls = []

    def fake_ffmpeg(cmd, **kw):
        calls.append(cmd)
        with open(cmd[-1], 'wb') as f:
            f.write(b'jpg')
        return _Proc()

    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: stream)
    monkeypatch.setattr(fc.subprocess, 'run', fake_ffmpeg)
    s = fc.FrameSampler(temp_dir=str(tmp_path), n_frames=3, js_runtime=None)
    frames = s.sample('abc', 'https://youtu.be/abc', 900)
    assert [f.timestamp for f in frames] == [150.0, 450.0, 750.0]
    assert all(c[c.index('-i') + 1].startswith('http://127.0.0.1:') for c in calls)


def test_sample_access_denied_when_probe_refused(tmp_path, upstream, monkeypatch):
    stream, _ = upstream(limit=0)
    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: stream)
    s = fc.FrameSampler(temp_dir=str(tmp_path), n_frames=2, js_runtime=None)
    with pytest.raises(fc.AccessDeniedError):
        s.sample('abc', 'u', 600)


@pytest.mark.parametrize(
    'status,whole_run',
    [(401, True), (403, True), (429, True), (404, False), (410, False), (500, False), (503, False)],
)
def test_only_a_refused_probe_blocks_the_whole_run(tmp_path, upstream, monkeypatch, status, whole_run):
    stream, _ = upstream()

    def refuse(self, session):
        raise va.StreamRefused(status)

    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: stream)
    monkeypatch.setattr(va.ChunkedRangeProxy, '_probe_total', refuse)
    s = fc.FrameSampler(temp_dir=str(tmp_path), n_frames=2, js_runtime=None)
    with pytest.raises(fc.SamplingError, match=f'HTTP {status}') as exc:
        s.sample('abc', 'u', 600)
    assert isinstance(exc.value, fc.StreamUnavailableError) == whole_run


def _raising(error):
    def resolve(*args, **kwargs):
        raise error

    return resolve


@pytest.mark.parametrize('message,shown', [('Video unavailable. Removed by uploader', 'Removed'), ('', 'RuntimeError')])
def test_sample_resolve_failure(tmp_path, monkeypatch, message, shown):
    monkeypatch.setattr(va, 'resolve_stream', _raising(RuntimeError(message)))
    s = fc.FrameSampler(temp_dir=str(tmp_path), n_frames=2, js_runtime=None)
    with pytest.raises(fc.SamplingError, match=f'could not resolve a stream.*{shown}') as exc:
        s.sample('abc', 'u', 600)
    assert not isinstance(exc.value, fc.StreamUnavailableError)  # one bad video, not a blocked run


@pytest.mark.parametrize(
    'error',
    [
        RuntimeError("ERROR: [youtube] abc: Sign in to confirm you're not a bot."),
        RuntimeError('ERROR: unable to download API page: HTTP Error 429: Too Many Requests'),
        RuntimeError('ERROR: [youtube] abc: This content isn\u2019t available, try again later.'),
        ModuleNotFoundError("No module named 'yt_dlp'"),
    ],
)
def test_blocked_or_missing_ytdlp_falls_back_to_thumbnails(tmp_path, monkeypatch, error):
    class Thumbs:
        source = 'thumbnails'

        def sample(self, *args):
            return ['thumbnail frame']

    monkeypatch.setattr(va, 'resolve_stream', _raising(error))
    auto = fc.AutoSampler(fc.FrameSampler(temp_dir=str(tmp_path), js_runtime=None), Thumbs())
    assert auto.sample('abc', 'u', 600) == ['thumbnail frame'] and auto.stream_blocked


def test_missing_ffmpeg_makes_the_stream_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: va.Stream('https://m/x.m3u8', is_hls=True))
    monkeypatch.setattr(fc.subprocess, 'run', _raising(FileNotFoundError('ffmpeg')))
    s = fc.FrameSampler(temp_dir=str(tmp_path), js_runtime=None)
    with pytest.raises(fc.StreamUnavailableError, match='ffmpeg is not installed'):
        s.sample('abc', 'u', 600)


def test_hls_streams_are_read_directly_and_tolerate_a_minority_of_failures(tmp_path, monkeypatch):
    stream = va.Stream('https://manifest/x.m3u8', headers={'User-Agent': 'UA'}, is_hls=True)
    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: stream)
    failing = {'90.0'}

    def fake_ffmpeg(cmd, **kw):
        assert cmd[cmd.index('-i') + 1] == stream.url and 'User-Agent: UA' in cmd[cmd.index('-headers') + 1]
        if cmd[cmd.index('-ss') + 1] in failing:
            raise fc.subprocess.TimeoutExpired(cmd, 1)
        with open(cmd[-1], 'wb') as f:
            f.write(b'jpg')
        return _Proc()

    monkeypatch.setattr(fc.subprocess, 'run', fake_ffmpeg)
    s = fc.FrameSampler(temp_dir=str(tmp_path), n_frames=5, js_runtime=None)
    assert [f.timestamp for f in s.sample('abc', 'u', 900)] == [270.0, 450.0, 630.0, 810.0]
    failing.update({'270.0', '450.0'})
    with pytest.raises(fc.SamplingError, match=r'only 2 of 5 frames.*timed out'):
        s.sample('abc', 'u', 900)


@pytest.mark.parametrize('is_hls', [True, False])
def test_timeout_position_is_not_mistaken_for_an_http_status(tmp_path, upstream, monkeypatch, is_hls):
    stream, _ = upstream()
    stream.is_hls = is_hls
    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: stream)
    monkeypatch.setattr(fc.subprocess, 'run', _raising(fc.subprocess.TimeoutExpired('ffmpeg', 1)))
    s = fc.FrameSampler(temp_dir=str(tmp_path), n_frames=5, js_runtime=None)
    with pytest.raises(fc.SamplingError, match='timed out') as exc:
        s.sample('abc', 'u', 4035)  # first frame at 403.5 s
    assert not isinstance(exc.value, fc.StreamUnavailableError)


def test_refused_hls_segments_count_as_access_denied(tmp_path, monkeypatch):
    stderr = '[http @ 0x1] HTTP error 403 Forbidden\nError opening input files: Invalid data found'
    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: va.Stream('https://m/x.m3u8', is_hls=True))
    monkeypatch.setattr(fc.subprocess, 'run', lambda cmd, **k: _Proc(1, stderr))
    with pytest.raises(fc.AccessDeniedError):
        fc.FrameSampler(temp_dir=str(tmp_path), js_runtime=None).sample('abc', 'u', 600)


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
def test_ffmpeg_can_seek_through_the_proxy(tmp_path, upstream, monkeypatch):
    video = tmp_path / 'v.mp4'
    source = 'testsrc2=size=320x180:rate=10:duration=100'  # large enough that a seek needs a new request
    options = ['-g', '20', '-preset', 'ultrafast', '-movflags', '+faststart']
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', source, *options, str(video)], check=True)
    stream, _ = upstream(data=video.read_bytes())
    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: stream)
    s = fc.FrameSampler(temp_dir=str(tmp_path / 'frames'), n_frames=5, js_runtime=None)
    assert [f.timestamp for f in s.sample('abc', 'u', 100)] == [10.0, 30.0, 50.0, 70.0, 90.0]


def test_rotated_cookies_are_saved_after_every_video(monkeypatch):
    saved = []

    class YoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def extract_info(self, url, download):
            return {'url': 'https://m/v', 'protocol': 'https'}

        def save_cookies(self):
            saved.append(self.opts['cookiefile'])

    monkeypatch.setitem(sys.modules, 'yt_dlp', types.SimpleNamespace(YoutubeDL=YoutubeDL))
    va._downloader.cache_clear()
    try:
        for _ in range(2):
            va.resolve_stream('u', cookies_file='c.txt')
    finally:
        va._downloader.cache_clear()
    assert saved == ['c.txt', 'c.txt']


def test_sample_ffmpeg_failure_reports_last_error(tmp_path, upstream, monkeypatch):
    stream, _ = upstream()
    monkeypatch.setattr(va, 'resolve_stream', lambda *a, **k: stream)
    monkeypatch.setattr(fc.subprocess, 'run', lambda cmd, **k: _Proc(1, 'moov atom not found'))
    s = fc.FrameSampler(temp_dir=str(tmp_path), n_frames=2, js_runtime=None)
    with pytest.raises(fc.SamplingError, match='moov atom not found'):
        s.sample('abc', 'u', 600)
