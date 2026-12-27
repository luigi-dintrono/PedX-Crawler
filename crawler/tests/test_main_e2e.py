"""End-to-end tests for main(): full crawl flow with a mocked YouTube client,
covering country/language resolution, YouTube search filters, enrichment, provenance
(decisions.csv + manifest.json), always-save, --append dedup and fail-closed filters."""

import json
import sys
import types
from pathlib import Path

import pytest
from conftest import FakeYouTube, http_error, make_details, make_search_item, read_rows

TERM = "London driving 4K"  # dashcam profile, English (GB's primary language)


def _run_main(pedx, monkeypatch, fake, argv):
    monkeypatch.setattr(pedx, 'build_youtube', lambda api_key: fake)
    monkeypatch.setattr(pedx.sys, 'argv', argv)
    pedx.main()


def _cities(tmp_path, text="London,GB\n"):
    cities = tmp_path / "cities.txt"
    cities.write_text(text, encoding='utf-8')
    return cities


def test_main_end_to_end(pedx, tmp_path, monkeypatch):
    out = tmp_path / "out.csv"
    fake = FakeYouTube(
        {(TERM, None): {'items': [make_search_item('v1'), make_search_item('v2')]}},
        {v: make_details(v, lat=51.5, lon=-0.12) for v in ['v1', 'v2']},
    )

    _run_main(
        pedx,
        monkeypatch,
        fake,
        [
            'prog',
            '--api-key',
            'x',
            '--cities-file',
            str(_cities(tmp_path)),
            '--output',
            str(out),
            '--per-city',
            '10',
            '--runs-dir',
            str(tmp_path / 'runs'),
        ],
    )

    rows = read_rows(out)
    assert [r['id'] for r in rows] == ['v1', 'v2']
    assert rows[0]['country_code'] == 'GB' and rows[0]['country_code_source'] == 'cities_file'
    assert rows[0]['latitude'] == '51.5'  # enrichment column populated
    assert rows[0]['search_profile'] == 'dashcam'
    params = fake._search.calls
    assert {p['videoDuration'] for p in params} == {'medium', 'long'}  # balanced: both streams
    assert all(p['videoDefinition'] == 'high' and p['regionCode'] == 'GB' for p in params)
    assert all(p.get('relevanceLanguage') == 'en' for p in params)

    run_dirs = list((tmp_path / 'runs').iterdir())
    assert len(run_dirs) == 1
    manifest = json.loads((run_dirs[0] / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'completed'
    assert manifest['parameters']['profile'] == 'dashcam'
    assert manifest['cities'][0]['kept'] == 2
    assert manifest['quota_used'] >= 200
    decisions = read_rows(run_dirs[0] / 'decisions.csv')
    assert [d['decision'] for d in decisions] == ['accept', 'accept']
    assert rows[0]['run_id'] == manifest['run_id']


def test_main_append_is_idempotent(pedx, tmp_path, monkeypatch):
    out = tmp_path / "out.csv"
    table = {(TERM, None): {'items': [make_search_item('v1'), make_search_item('v2')]}}
    details = {v: make_details(v) for v in ['v1', 'v2']}
    argv = [
        'prog',
        '--api-key',
        'x',
        '--cities-file',
        str(_cities(tmp_path)),
        '--output',
        str(out),
        '--per-city',
        '10',
        '--append',
        '--runs-dir',
        str(tmp_path / 'runs'),
    ]

    _run_main(pedx, monkeypatch, FakeYouTube(table, details), argv)
    _run_main(pedx, monkeypatch, FakeYouTube(table, details), argv)  # second run: all excluded

    rows = read_rows(out)
    assert [r['id'] for r in rows] == ['v1', 'v2']  # no duplicates from the second run
    assert Path(out).read_text(encoding='utf-8').count('id,name,city') == 1  # header once


def test_dry_run_spends_nothing(pedx, tmp_path, monkeypatch, capsys):
    fake = FakeYouTube({}, {})
    _run_main(
        pedx, monkeypatch, fake, ['prog', '--dry-run', '--cities-file', str(_cities(tmp_path, "Tokyo,JP\nLondon,GB\n"))]
    )
    out = capsys.readouterr().out
    assert fake.counter['search'] == 0
    assert 'Tokyo 車載動画' in out and 'London driving 4K' in out
    assert 'Estimated search quota: 600' in out  # balanced: JP 4 streams + GB 2 streams


@pytest.mark.parametrize(
    "argv,model,threshold",
    [
        (['--filter', 'vlm'], 'allenai/Molmo3-8B', 0.2),
        (['--filter', 'internvl3'], 'OpenGVLab/InternVL3-8B-hf', 0.5),  # commands of earlier runs keep their meaning
        (['--filter', 'internvl3', '--internvl3-model', 'OpenGVLab/InternVL3-1B-hf'], 'OpenGVLab/InternVL3-1B-hf', 0.5),
        (['--filter', 'vlm', '--vlm-model', 'Qwen/Qwen3.5-9B'], 'Qwen/Qwen3.5-9B', 0.5),
        (['--filter', 'vlm', '--threshold', '0.35'], 'allenai/Molmo3-8B', 0.35),
        (['--filter', 'yolo'], 'yolo26n.pt', 0.5),
    ],
)
def test_visual_model_and_its_threshold(pedx, tmp_path, monkeypatch, argv, model, threshold):
    """Molmo3's scores run lower, so the default threshold depends on the model; the manifest records both."""
    created = {}

    def _create(filter_type, **kwargs):
        created.update(kwargs)
        name = kwargs.get('model_name') or kwargs['yolo_model_path']
        return types.SimpleNamespace(backend=filter_type, model_name=name, threshold=kwargs['threshold'])

    monkeypatch.setattr(pedx, 'create_quality_filter', _create)
    base = ['prog', '--api-key', 'x', '--cities-file', str(_cities(tmp_path)), '--output', str(tmp_path / 'out.csv')]
    _run_main(pedx, monkeypatch, FakeYouTube({}, {}), [*base, '--runs-dir', str(tmp_path / 'runs'), *argv])
    manifest = json.loads(next((tmp_path / 'runs').glob('*/manifest.json')).read_text(encoding='utf-8'))
    recorded = manifest['parameters']
    assert (recorded['visual_filter'], recorded['visual_model'], recorded['threshold']) == (argv[1], model, threshold)
    assert created['threshold'] == threshold


@pytest.mark.parametrize("filter_type", ['vlm', 'internvl3'])
def test_filter_backend_label_is_the_requested_filter(pedx, vlm_filter, tmp_path, monkeypatch, filter_type):
    monkeypatch.setitem(sys.modules, 'video_quality_filter_vlm', vlm_filter)
    f = pedx.create_quality_filter(filter_type, model_name='allenai/Molmo3-8B', device='cpu', temp_dir=str(tmp_path))
    assert (f.backend, f.threshold) == (filter_type, 0.2)  # the filter alone resolves the same threshold


def test_filter_init_failure_aborts(pedx, tmp_path, monkeypatch):
    """--filter yolo with an unloadable model must exit non-zero, not crawl unfiltered."""

    def _raise(*a, **k):
        raise OSError("no weights")

    monkeypatch.setitem(sys.modules, 'ultralytics', types.SimpleNamespace(YOLO=_raise))
    monkeypatch.delitem(sys.modules, 'video_quality_filter_yolo', raising=False)
    fake = FakeYouTube({}, {})
    with pytest.raises(SystemExit) as exc:
        _run_main(
            pedx,
            monkeypatch,
            fake,
            [
                'prog',
                '--api-key',
                'x',
                '--filter',
                'yolo',
                '--cities-file',
                str(_cities(tmp_path)),
                '--output',
                str(tmp_path / 'o.csv'),
                '--temp-dir',
                str(tmp_path / 'tmp'),
            ],
        )
    assert exc.value.code == 1
    assert fake.counter['search'] == 0


@pytest.mark.parametrize(
    'args',
    [
        ['--per-city', '0'],
        ['--max-pages-per-city', '0'],
        ['--frames', '0'],
        ['--threshold', '7'],
        ['--since', '2025-01-01', '--until', '2024-01-01'],
        ['--min-duration', '600', '--max-duration', '60'],
        ['--max-duration', '200'],  # dashcam's minimum is 240 s
        ['--min-duration', '14400'],  # dashcam's maximum is 10800 s
        ['--languages', 'ja,klingon'],
    ],
)
def test_useless_argument_values_are_rejected_before_spending_quota(pedx, tmp_path, monkeypatch, args):
    fake = FakeYouTube({}, {})
    with pytest.raises(SystemExit) as exc:
        _run_main(pedx, monkeypatch, fake, ['prog', '--api-key', 'x', '--cities-file', str(_cities(tmp_path)), *args])
    assert exc.value.code == 2 and fake.counter['search'] == 0


@pytest.mark.parametrize(
    'args',
    [
        ['--max-duration', '0'],  # no limit
        ['--max-duration', '240'],  # equal to dashcam's minimum
        ['--no-metadata-filter', '--max-duration', '200'],  # no window is applied
    ],
)
def test_usable_duration_windows_are_accepted(pedx, tmp_path, monkeypatch, capsys, args):
    argv = ['prog', '--dry-run', '--cities-file', str(_cities(tmp_path)), *args]
    _run_main(pedx, monkeypatch, FakeYouTube({}, {}), argv)
    assert 'DRY RUN' in capsys.readouterr().out


@pytest.mark.parametrize('languages', ['en,', '', ' none '])
def test_blank_language_entries_are_ignored(pedx, tmp_path, monkeypatch, languages):
    fake = FakeYouTube({}, {})
    argv = ['prog', '--api-key', 'x', '--cities-file', str(_cities(tmp_path)), '--output', str(tmp_path / 'o.csv')]
    _run_main(pedx, monkeypatch, fake, [*argv, '--languages', languages])
    assert fake.counter['search'] > 0


def test_append_to_incompatible_file_still_excludes_its_videos(pedx, tmp_path, monkeypatch):
    out = tmp_path / 'out.csv'
    out.write_text('id,city,name\nv1,London,old\n', encoding='utf-8')  # columns in a foreign order
    table = {(TERM, None): {'items': [make_search_item('v1'), make_search_item('v2')]}}
    fake = FakeYouTube(table, {v: make_details(v) for v in ['v1', 'v2']})
    argv = ['prog', '--api-key', 'x', '--cities-file', str(_cities(tmp_path)), '--output', str(out), '--append']
    (tmp_path / 'out_final.csv').write_text('id\nv2\n', encoding='utf-8')  # not one of the numbered files
    _run_main(pedx, monkeypatch, fake, argv)
    assert [r['id'] for r in read_rows(tmp_path / 'out_1.csv')] == ['v2']
    _run_main(pedx, monkeypatch, fake, argv)  # diverted again: the first diverted file counts as known, too
    assert read_rows(tmp_path / 'out_2.csv') == []


def test_rejected_key_aborts_after_the_first_city(pedx, tmp_path, monkeypatch, capsys):
    class Denied(FakeYouTube):
        def search(self):
            self.counter['search'] += 1
            raise http_error(403, 'accessNotConfigured')

    fake = Denied({}, {})
    argv = ['prog', '--api-key', 'x', '--output', str(tmp_path / 'o.csv')]
    with pytest.raises(SystemExit):
        _run_main(pedx, monkeypatch, fake, [*argv, '--cities-file', str(_cities(tmp_path, 'London,GB\nParis,FR\n'))])
    assert fake.counter['search'] == 1 and 'ABORTING' in capsys.readouterr().out
