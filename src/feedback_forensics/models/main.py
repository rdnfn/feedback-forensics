"""Access to language models: OpenRouter only.

Model names have the form `openrouter/<provider>/<model>`. All calls are sent
by the model-call router (`feedback_forensics.router`).
"""

import socket
import urllib.request
from typing import Any

# Note: API keys can be set in a `secrets.toml` file, which is loaded on
# `import feedback_forensics` (see `feedback_forensics.environment`).

# Custom OpenRouter headers
# https://openrouter.ai/docs/api-reference/overview#headers
OPENROUTER_HEADERS = {
    "X-Title": "Feedback Forensics",
    # HTTP-Referer is required in addition to X-Title for OpenRouter to show an
    # app name in the activity overview.
    "HTTP-Referer": "https://github.com/rdnfn/feedback-forensics",
}
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_PREFIX = "openrouter/"

DEFAULT_TEMPERATURE = 0.0

# Timeouts (seconds) of API requests made with `create_async_http_client`
REQUEST_TIMEOUT_S = 600.0
CONNECT_TIMEOUT_S = 30.0

# TCP keepalive of `create_async_http_client`: probe idle connections after
# 60 s, then every 10 s, and drop them after 3 unanswered probes or when sent
# data stays unacknowledged for 120 s.
TCP_KEEPALIVE_OPTIONS = {
    "TCP_KEEPIDLE": 60,
    "TCP_KEEPALIVE": 60,  # macOS name of TCP_KEEPIDLE
    "TCP_KEEPINTVL": 10,
    "TCP_KEEPCNT": 3,
    "TCP_USER_TIMEOUT": 120_000,  # milliseconds
}


def check_model_settings(name: str, reasoning_effort: str | None = None) -> None:
    """Raise a ValueError if a model name is not supported.

    Allows checking settings before any work is done (e.g. output files written).
    """
    if not name.startswith(OPENROUTER_PREFIX):
        raise ValueError(
            f"Unsupported model name '{name}': only OpenRouter models are "
            "supported, in the format 'openrouter/provider/model'."
        )
    if len(name.split("/", 2)) < 3:
        raise ValueError(
            "OpenRouter model format should be 'openrouter/provider/model'"
        )


def create_async_http_client(max_connections: int = 1000) -> Any:
    """Create an HTTP client (httpx) for async API calls.

    Close it before the event loop closes (e.g. with `async with`): it is bound
    to the running event loop.

    Proxy settings from the environment (`HTTP_PROXY`, `HTTPS_PROXY`,
    `NO_PROXY`) are used. Without proxy, TCP keepalive is enabled
    (`TCP_KEEPALIVE_OPTIONS`): requests on connections that silently died (e.g.
    after a network change) fail within about two minutes instead of hanging.
    Requests time out if the API does not respond within `REQUEST_TIMEOUT_S`.

    Args:
        max_connections: Maximum number of concurrent connections.
    """
    import httpx

    limits = httpx.Limits(
        max_connections=max_connections, max_keepalive_connections=100
    )
    kwargs = dict(
        timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=CONNECT_TIMEOUT_S),
        limits=limits,
    )
    if not _env_proxy_configured():
        # A custom transport (needed for socket options) disables the proxy
        # settings from the environment, hence not used with those.
        kwargs["transport"] = httpx.AsyncHTTPTransport(
            socket_options=_get_tcp_keepalive_socket_options(),
            limits=limits,
        )
    return httpx.AsyncClient(**kwargs)


def _env_proxy_configured() -> bool:
    """Whether httpx would use a proxy from the environment or system settings."""
    return any(
        scheme in ("http", "https", "all") for scheme in urllib.request.getproxies()
    )


def _get_tcp_keepalive_socket_options() -> list[tuple[int, int, int]]:
    """Socket options enabling TCP keepalive, as far as the platform supports them."""
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)] + [
        (socket.IPPROTO_TCP, getattr(socket, option), value)
        for option, value in TCP_KEEPALIVE_OPTIONS.items()
        if hasattr(socket, option)
    ]
    # Leave out options the platform rejects (else every connection would fail)
    supported = []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        for option in options:
            try:
                probe.setsockopt(*option)
            except OSError:
                continue
            supported.append(option)
    return supported
