"""File sources: one package per backend, each implementing FileSource and OriginalFiles from alexandria_core.

Each backend's package has the same layout:

- `settings.py`: its `<Name>Settings` class (prefix ALEXANDRIA_<NAME>_);
- `protocols.py`: the small interface the source needs from the vendor SDK or API, so tests can pass a fake;
- `client.py`: the real implementation of that interface, and the factory that builds it from the settings;
- `source.py`: the source class, with `changes(cursor)`, `download(file_id)` and `current_hash(file_id)`;
- `__init__.py`: re-exports the public names.

`settings.py` holds `SourceSettings`, which picks the backend (ALEXANDRIA_SOURCE_KIND).

To add a backend, create such a package, then add its name to `SourceSettings.kind`, a case to `_build` and its
errors to `ACCESS_ERRORS`.
"""

from dataclasses import dataclass

import httpx
from botocore.exceptions import BotoCoreError, ClientError
from dropbox.exceptions import DropboxException

from alexandria_core.protocols import FileSource, OriginalFiles
from alexandria_sources.dropbox import DropboxSettings, DropboxSource, make_dropbox_client
from alexandria_sources.s3 import S3Settings, S3Source, make_s3_bucket
from alexandria_sources.settings import SourceSettings
from alexandria_sources.sharepoint import GraphError, SharePointSettings, SharePointSource, make_sharepoint_client

ACCESS_ERRORS = (DropboxException, BotoCoreError, ClientError, GraphError, httpx.HTTPError)
"""What a source raises when it can't be reached or refuses access, whichever backend it is."""


@dataclass(frozen=True)
class ConfiguredSource:
    """The source to sync from, and the name its sync cursor is stored under."""

    name: str  # keys the sync cursor, so a different bucket or folder starts from scratch
    source: FileSource


def make_source() -> ConfiguredSource:
    """Build the source chosen by ALEXANDRIA_SOURCE_KIND. Only that backend's settings are loaded."""
    name, source = _build()
    return ConfiguredSource(name, source)


def make_original_files() -> OriginalFiles:
    """Build the source chosen by ALEXANDRIA_SOURCE_KIND for reading single files on demand.

    The same backends and settings as `make_source`; the MCP server uses it to render pages as images, so give it
    read-only credentials of its own.
    """
    _, source = _build()
    return source


def _build() -> tuple[str, S3Source | DropboxSource | SharePointSource]:
    """The source chosen by ALEXANDRIA_SOURCE_KIND, and the name its sync cursor is stored under."""
    match SourceSettings().kind:
        case "dropbox":
            dropbox = DropboxSettings()
            return f"dropbox:{dropbox.path or '/'}", DropboxSource(make_dropbox_client(dropbox), dropbox.path)
        case "s3":
            s3 = S3Settings()
            return f"s3:{s3.bucket}/{s3.prefix}", S3Source(make_s3_bucket(s3), s3.prefix)
        case "sharepoint":
            sharepoint = SharePointSettings()
            drive = sharepoint.drive_id or f"{sharepoint.site}/{sharepoint.library}"
            return (
                f"sharepoint:{drive}{sharepoint.path or '/'}",
                SharePointSource(make_sharepoint_client(sharepoint), sharepoint.path),
            )
