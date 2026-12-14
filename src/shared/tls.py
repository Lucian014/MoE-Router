"""The trust of every outgoing HTTPS client: httpx's default CAs (certifi, or SSL_CERT_FILE) plus EXTRA_CA_FILE."""
import ssl
from functools import lru_cache

import httpx

from shared.config import get_tls_settings


@lru_cache
def ssl_context() -> ssl.SSLContext:
    """A missing or invalid EXTRA_CA_FILE fails here, at start-up, not at the first request."""
    ctx = httpx.create_ssl_context()
    if extra := get_tls_settings().extra_ca_file:
        ctx.load_verify_locations(cafile=extra)
    return ctx
