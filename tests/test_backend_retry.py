import requests

from rag_system.clients.backend_api import _is_transient


def _http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(response=resp)


def test_404_not_retried():
    assert _is_transient(_http_error(404)) is False


def test_5xx_and_429_retried():
    assert _is_transient(_http_error(503)) and _is_transient(_http_error(429))


def test_network_errors_retried():
    assert _is_transient(requests.ConnectionError()) and _is_transient(requests.Timeout())
