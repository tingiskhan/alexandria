from typing import Any

import pytest
from typer.testing import CliRunner

from alexandria_core.models import Document, DocumentMetadata, FileChange, Page
from alexandria_ingest import cli
from alexandria_sources import ConfiguredSource
from alexandria_sources.sharepoint import GraphError

from .fakes import InMemoryStore


class FakeSource:
    """Lists `paths`, or raises `error` when given one."""

    def __init__(self, *paths: str, error: Exception | None = None) -> None:
        self.paths = paths
        self.error = error

    def changes(self, cursor: str | None) -> tuple[list[FileChange], str]:
        if self.error:
            raise self.error
        return [FileChange(source_id=p.lower(), path=p, content_hash="h") for p in self.paths], "cursor"

    def download(self, file_id: str) -> bytes:
        raise NotImplementedError


def use_source(monkeypatch: pytest.MonkeyPatch, source: FakeSource, name: str = "s3:pdfs/papers/") -> None:
    monkeypatch.setattr(cli, "make_source", lambda: ConfiguredSource(name, source))


def test_check_source_lists_the_files_to_ingest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALEXANDRIA_EXTRACT_FORMATS", "pdf,docx")
    use_source(monkeypatch, FakeSource("/papers/a.pdf", "/papers/b.PDF", "/papers/plan.docx", "/papers/notes.txt"))

    result = CliRunner().invoke(cli.app, ["check-source"])

    assert result.exit_code == 0, result.output
    assert "s3:pdfs/papers/: 4 files, 3 to ingest" in result.output
    assert "  1 docx, 2 pdf" in result.output
    assert "/papers/plan.docx" in result.output
    assert "/papers/notes.txt" not in result.output


def test_check_source_reports_access_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    error = GraphError("HTTP 403 accessDenied: Either scp or roles claim need to be present in the token.")
    use_source(monkeypatch, FakeSource(error=error), name="sharepoint:site/Documents/")

    result = CliRunner().invoke(cli.app, ["check-source"])

    assert result.exit_code == 1
    assert "sharepoint:site/Documents/: access failed: HTTP 403 accessDenied" in result.output


def test_check_source_reports_missing_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALEXANDRIA_SOURCE_KIND", "s3")

    result = CliRunner().invoke(cli.app, ["check-source"])

    assert result.exit_code == 2
    assert "Configuration is incomplete" in result.output
    assert "bucket" in result.output


def test_check_source_reports_unknown_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALEXANDRIA_EXTRACT_FORMATS", "pdf,pfd")
    use_source(monkeypatch, FakeSource())

    result = CliRunner().invoke(cli.app, ["check-source"])

    assert result.exit_code == 2
    assert "cannot read 'pfd'" in result.output


def test_check_source_shortens_long_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    use_source(monkeypatch, FakeSource(*[f"/papers/{n:02}.pdf" for n in range(12)]))

    result = CliRunner().invoke(cli.app, ["check-source"])

    assert "/papers/09.pdf" in result.output
    assert "/papers/10.pdf" not in result.output
    assert "… and 2 more" in result.output


def test_auth_prints_the_refresh_token(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFlow:
        def __init__(self, app_key: str, *, use_pkce: bool, token_access_type: str) -> None:
            assert (app_key, use_pkce, token_access_type) == ("my-key", True, "offline")

        def start(self) -> str:
            return "https://dropbox.example/authorize"

        def finish(self, code: str) -> Any:
            assert code == "the-code"
            return type("Result", (), {"refresh_token": "refresh-123"})()

    monkeypatch.setattr(cli, "DropboxOAuth2FlowNoRedirect", FakeFlow)

    result = CliRunner().invoke(cli.app, ["auth", "--app-key", "my-key"], input=" the-code \n")

    assert result.exit_code == 0, result.output
    assert "https://dropbox.example/authorize" in result.output
    assert result.output.rstrip().endswith("ALEXANDRIA_DROPBOX_REFRESH_TOKEN=refresh-123")


@pytest.fixture
def sharepoint_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "ALEXANDRIA_SHAREPOINT_TENANT_ID": "tenant",
        "ALEXANDRIA_SHAREPOINT_CLIENT_ID": "app",
        "ALEXANDRIA_SHAREPOINT_CLIENT_SECRET": "secret",
        "ALEXANDRIA_SHAREPOINT_SITE": "contoso.sharepoint.com:/sites/Finance",
    }.items():
        monkeypatch.setenv(name, value)


class FakeLibraries:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def libraries(self) -> list[tuple[str, str]]:
        if self.error:
            raise self.error
        return [("Documents", "b!doc"), ("Site Assets", "b!assets")]


@pytest.mark.usefixtures("sharepoint_env")
def test_sharepoint_libraries_lists_names_and_drive_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "make_sharepoint_client", lambda _settings: FakeLibraries())

    result = CliRunner().invoke(cli.app, ["sharepoint-libraries"])

    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == ["Documents\tb!doc", "Site Assets\tb!assets"]


@pytest.mark.usefixtures("sharepoint_env")
def test_sharepoint_libraries_reports_access_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    error = GraphError("Sign-in failed: AADSTS7000215")
    monkeypatch.setattr(cli, "make_sharepoint_client", lambda _settings: FakeLibraries(error))

    result = CliRunner().invoke(cli.app, ["sharepoint-libraries"])

    assert result.exit_code == 1
    assert "contoso.sharepoint.com:/sites/Finance: access failed: Sign-in failed" in result.output


@pytest.mark.usefixtures("sharepoint_env")
def test_sharepoint_libraries_reports_missing_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALEXANDRIA_SHAREPOINT_CLIENT_SECRET")

    result = CliRunner().invoke(cli.app, ["sharepoint-libraries"])

    assert result.exit_code == 2
    assert "client_secret" in result.output


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> tuple[InMemoryStore, list[object]]:
    """A store with one paper titled after its file and one document whose metadata is already right."""
    store = InMemoryStore()
    paper = (Page(1, "# Widgets Revisited\n\nJane Doe\n\n© 2020"), Page(2, "More"))
    store.upsert_document(Document("p", "/papers/w.pdf", DocumentMetadata(title="w"), "h", paper), [])
    store.upsert_document(Document("n", "/notes.md", DocumentMetadata(title="notes"), "h", (Page(1, "x"),)), [])
    schema_inits: list[object] = []
    monkeypatch.setenv("ALEXANDRIA_DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    monkeypatch.setenv("ALEXANDRIA_METADATA_CROSSREF", "false")
    monkeypatch.setattr(cli, "migrate", schema_inits.append)
    monkeypatch.setattr(cli, "PgStore", lambda _engine: store)
    return store, schema_inits


WIDGETS = DocumentMetadata(title="Widgets Revisited", authors=("Jane Doe",), year=2020, doc_type="paper")


def test_backfill_metadata_rereads_stored_first_pages(library: tuple[InMemoryStore, list[object]]) -> None:
    store, schema_inits = library

    result = CliRunner().invoke(cli.app, ["backfill-metadata"])

    assert result.exit_code == 0, result.output
    assert len(schema_inits) == 1
    assert result.stdout == "1\t/papers/w.pdf\tWidgets Revisited\tJane Doe\t2020\t-\tpaper\n"
    assert "changed the metadata of 1 of 2 documents" in result.stderr
    assert store.documents["p"].doc.metadata == WIDGETS
    assert store.documents["n"].doc.metadata == DocumentMetadata(title="notes")


def test_backfill_metadata_dry_run_stores_nothing(library: tuple[InMemoryStore, list[object]]) -> None:
    store, _ = library

    result = CliRunner().invoke(cli.app, ["backfill-metadata", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "would change the metadata of 1 of 2 documents" in result.stderr
    assert store.documents["p"].doc.metadata == DocumentMetadata(title="w")


def test_backfill_metadata_reports_missing_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    result = CliRunner().invoke(cli.app, ["backfill-metadata"])

    assert result.exit_code == 2
    assert "Configuration is incomplete" in result.output


def test_describe_lists_every_field() -> None:
    metadata = DocumentMetadata(title="T", authors=("A B", "C D"), year=1999, doi="10.1/x", doc_type="book")

    assert cli.describe(metadata) == "T\tA B; C D\t1999\t10.1/x\tbook"


@pytest.fixture
def copies(monkeypatch: pytest.MonkeyPatch) -> tuple[InMemoryStore, list[object]]:
    """Two copies of a paper from before duplicates were detected, a third detected on ingest, and another paper."""
    store = InMemoryStore()
    paper = (Page(1, "# Widgets\n\nThey work."),)
    for source_id in ("a", "b", "c"):
        store.upsert_document(Document(source_id, f"/{source_id}.pdf", DocumentMetadata(title="w"), "h", paper), [])
    store.upsert_document(Document("d", "/d.pdf", DocumentMetadata(title="d"), "h", (Page(1, "Other"),)), [])
    for key in ("a", "b"):  # ingested by an older release: no digest, and both searched
        store.documents[key].digest = None
        store.documents[key].duplicate_of = None
    schema_inits: list[object] = []
    monkeypatch.setenv("ALEXANDRIA_DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    monkeypatch.setattr(cli, "migrate", schema_inits.append)
    monkeypatch.setattr(cli, "PgStore", lambda _engine: store)
    return store, schema_inits


def test_duplicates_lists_copies_and_stores_missing_digests(copies: tuple[InMemoryStore, list[object]]) -> None:
    store, schema_inits = copies

    result = CliRunner().invoke(cli.app, ["duplicates"])

    assert result.exit_code == 0, result.output
    assert len(schema_inits) == 1
    assert result.stdout == "2\t/b.pdf\t1\t/a.pdf\tsearched\n3\t/c.pdf\t1\t/a.pdf\tnot searched\n"
    assert "2 copies of 1 documents among 4; 1 of the copies are searched" in result.stderr
    assert store.documents["a"].digest == store.documents["c"].digest


def test_duplicates_reports_missing_settings() -> None:
    result = CliRunner().invoke(cli.app, ["duplicates"])

    assert result.exit_code == 2
    assert "Configuration is incomplete" in result.output


def web_page(url: str, path: str) -> Document:
    return Document(url, path, DocumentMetadata(title="Notes", doc_type="web"), "h", (Page(1, "x"),))


def test_remove_url_removes_the_page_by_stored_or_added_url(library: tuple[InMemoryStore, list[object]]) -> None:
    store, _ = library
    store.upsert_document(web_page("https://example.org/notes/", "/web/example.org/notes"), [])
    store.upsert_document(web_page("https://example.org/notes/more", "/web/example.org/notes/more"), [])

    # Added without the trailing slash the canonical URL has: found by path.
    result = CliRunner().invoke(cli.app, ["remove-url", "https://example.org/notes"])

    assert result.exit_code == 0, result.output
    assert "Removed" in result.stdout
    assert sorted(store.documents) == ["https://example.org/notes/more", "n", "p"]


def test_remove_url_reports_an_unknown_page(library: tuple[InMemoryStore, list[object]]) -> None:
    result = CliRunner().invoke(cli.app, ["remove-url", "https://example.org/nothing"])

    assert result.exit_code == 1
    assert "No web page" in result.stderr
