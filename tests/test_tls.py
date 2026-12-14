"""EXTRA_CA_FILE: a CA added to the default ones for the outgoing HTTPS clients (src/shared/tls.py)."""
import ssl

import pytest

from shared.config import get_tls_settings
from shared.tls import ssl_context

# a throwaway self-signed CA (no key kept anywhere): only loaded, never used for a connection
TEST_CA = """-----BEGIN CERTIFICATE-----
MIIBkjCCATegAwIBAgIULkbg0UYIgH/sxImmDF5eYUaAZTAwCgYIKoZIzj0EAwIw
HTEbMBkGA1UEAwwSbW9lLXJvdXRlciB0ZXN0IENBMCAXDTI2MTIxNDA5NDg0MloY
DzIxMjYxMTIwMDk0ODQyWjAdMRswGQYDVQQDDBJtb2Utcm91dGVyIHRlc3QgQ0Ew
WTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAAQvbHkHYoVVd6BGJV/ImoOawZ0zZXCV
vW+sF93W/vWZgjc76Yi9hkrnrRGmLvaM2qiWHmtAlyFQ00u+QIIDzETLo1MwUTAd
BgNVHQ4EFgQU3EpWko5oLkRjCGti5L5XIdpQtakwHwYDVR0jBBgwFoAU3EpWko5o
LkRjCGti5L5XIdpQtakwDwYDVR0TAQH/BAUwAwEB/zAKBggqhkjOPQQDAgNJADBG
AiEArq6Pm50cZCM1F4wGUbtcDS2cqCIIaGkeXg5jXa8HmKoCIQDzSd+XY+bq8rkv
xgVCSEOmEQHpzZCI0Jdfa8GA5c8AkA==
-----END CERTIFICATE-----
"""


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv("EXTRA_CA_FILE", raising=False)
    get_tls_settings.cache_clear()
    ssl_context.cache_clear()
    yield
    get_tls_settings.cache_clear()
    ssl_context.cache_clear()


def subjects(ctx: ssl.SSLContext) -> set[str]:
    return {dict(x[0] for x in c["subject"]).get("commonName", "") for c in ctx.get_ca_certs()}


def test_the_extra_ca_is_added_to_the_default_ones(tmp_path, monkeypatch):
    base = ssl_context().cert_store_stats()["x509_ca"]
    ssl_context.cache_clear()
    (tmp_path / "ca.crt").write_text(TEST_CA)
    monkeypatch.setenv("EXTRA_CA_FILE", str(tmp_path / "ca.crt"))
    get_tls_settings.cache_clear()
    ctx = ssl_context()
    assert "moe-router test CA" in subjects(ctx)
    assert ctx.cert_store_stats()["x509_ca"] == base + 1      # added, the default ones are still there
    assert ctx.verify_mode == ssl.CERT_REQUIRED


def test_a_missing_extra_ca_fails_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv("EXTRA_CA_FILE", str(tmp_path / "missing.crt"))
    with pytest.raises(FileNotFoundError):
        ssl_context()
