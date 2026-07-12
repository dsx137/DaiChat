import typing

from google.genai import _api_client


_PATCH_MARKER = "_daichat_sse_comment_filter_installed"


def install_sse_comment_filter() -> None:
    """Ignore SSE comment heartbeats that google-genai otherwise parses as JSON."""
    response_class = _api_client.HttpResponse
    if getattr(response_class, _PATCH_MARKER, False):
        return

    original = response_class._iter_response_stream

    def iter_response_stream(self: typing.Any) -> typing.Iterator[str]:
        for segment in original(self):
            if isinstance(segment, str) and segment.lstrip().startswith(":"):
                continue
            yield segment

    response_class._iter_response_stream = iter_response_stream
    setattr(response_class, _PATCH_MARKER, True)
