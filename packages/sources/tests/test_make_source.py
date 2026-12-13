import pytest
from pydantic import ValidationError

import alexandria_sources as sources

from .sharepoint.fakes import FakeGraph
from .test_dropbox import FakeDropboxClient
from .test_s3 import FakeObjectStore


@pytest.fixture(autouse=True)
def source_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "ALEXANDRIA_S3_BUCKET": "pdfs",
        "ALEXANDRIA_S3_PREFIX": "papers/",
        "ALEXANDRIA_S3_ACCESS_KEY_ID": "id",
        "ALEXANDRIA_S3_SECRET_ACCESS_KEY": "secret",
        "ALEXANDRIA_DROPBOX_APP_KEY": "key",
        "ALEXANDRIA_DROPBOX_REFRESH_TOKEN": "token",
        "ALEXANDRIA_SHAREPOINT_TENANT_ID": "tenant",
        "ALEXANDRIA_SHAREPOINT_CLIENT_ID": "app",
        "ALEXANDRIA_SHAREPOINT_CLIENT_SECRET": "secret",
        "ALEXANDRIA_SHAREPOINT_SITE": "contoso.sharepoint.com:/sites/Finance",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sources, "make_s3_bucket", lambda _settings: FakeObjectStore({"papers/a.pdf": "e1"}))
    monkeypatch.setattr(sources, "make_dropbox_client", lambda _settings: FakeDropboxClient())
    monkeypatch.setattr(sources, "make_sharepoint_client", lambda _settings: FakeGraph())


@pytest.mark.parametrize(
    ("kind", "overrides", "name", "source_type"),
    [
        ("s3", {}, "s3:pdfs/papers/", sources.S3Source),
        ("dropbox", {}, "dropbox:/", sources.DropboxSource),
        ("dropbox", {"ALEXANDRIA_DROPBOX_PATH": "/Papers"}, "dropbox:/Papers", sources.DropboxSource),
        ("sharepoint", {}, "sharepoint:contoso.sharepoint.com:/sites/Finance/Documents/", sources.SharePointSource),
        ("sharepoint", {"ALEXANDRIA_SHAREPOINT_DRIVE_ID": "b!abc"}, "sharepoint:b!abc/", sources.SharePointSource),
    ],
)
def test_make_source_builds_the_configured_kind_and_names_its_cursor(
    monkeypatch: pytest.MonkeyPatch, kind: str, overrides: dict[str, str], name: str, source_type: type
) -> None:
    monkeypatch.setenv("ALEXANDRIA_SOURCE_KIND", kind)
    for variable, value in overrides.items():
        monkeypatch.setenv(variable, value)

    configured = sources.make_source()

    assert configured.name == name
    assert isinstance(configured.source, source_type)


def test_source_kind_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALEXANDRIA_SOURCE_KIND", raising=False)
    with pytest.raises(ValidationError, match="kind"):
        sources.make_source()


def test_make_original_files_builds_the_configured_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALEXANDRIA_SOURCE_KIND", "s3")

    originals = sources.make_original_files()

    assert originals.current_hash("papers/a.pdf") == "e1"
    assert originals.download("papers/a.pdf") == b"bytes of papers/a.pdf"
