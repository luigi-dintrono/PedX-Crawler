"""YouTube Data API client shared by the crawler and scripts/validate_filters.py."""

import errno

from googleapiclient.discovery import build
from googleapiclient.http import HttpRequest, build_http

_UNREACHABLE = {errno.ENETUNREACH, errno.EHOSTUNREACH}


def build_youtube(api_key: str):
    """YouTube Data API client that sends the key as a header instead of a `key=` URL parameter.

    The client library puts the request URL into every HttpError message and retry warning,
    so a key in the URL ends up on the console and in saved logs.
    """
    http = build_http()
    send = http.request

    def request(*args, **kwargs):
        try:
            return send(*args, **kwargs)
        except OSError as e:
            # The library's num_retries covers ConnectionError but not an unreachable network.
            if e.errno in _UNREACHABLE:
                raise ConnectionError(e.errno, str(e)) from e
            raise

    http.request = request

    def keyed_request(*args, headers=None, **kwargs):
        return HttpRequest(*args, headers={**(headers or {}), 'X-Goog-Api-Key': api_key}, **kwargs)

    return build('youtube', 'v3', http=http, requestBuilder=keyed_request)
