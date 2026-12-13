# alexandria-sources

The file sources Alexandria reads documents from: S3 (and S3-compatible stores such as RustFS), Dropbox and SharePoint. Each implements `FileSource` (`changes`, `download`) for syncing and `OriginalFiles` (`current_hash`, `download`) for reading one file on demand, both from `alexandria_core.protocols`.

It is a package of its own so that ingest and the MCP server can both use the sources without the MCP server pulling in Docling.

`ALEXANDRIA_SOURCE_KIND` picks the source; `make_source()` builds it for syncing (alexandria-workflows) and `make_original_files()` for reading single files (the MCP server's page images). Run `alexandria-ingest check-source` to check access and see which files a sync would pick up.

| Kind | Module | Change detection | `source_id` |
| --- | --- | --- | --- |
| `s3` | `s3/` | Lists the prefix each run and compares it with the previous listing, which is stored as the cursor (`{key: etag}`) | Object key |
| `dropbox` | `dropbox/` | Dropbox's own cursor (`files/list_folder/continue`), with a full listing if the cursor is reset | `path_lower` (Dropbox reports deletions only by path) |
| `sharepoint` | `sharepoint/` | Microsoft Graph's delta feed on the drive, plus an id → (parent, name) map in the cursor to rebuild the paths the feed leaves out; a full listing if the delta link expires | Lower-cased path |

The settings each source needs are listed in the [root README](../../README.md#configuration) and in [`.env.example`](../../.env.example).

## Adding a source

1. Create a package `alexandria_sources/<name>/`, laid out like the existing ones:
   - `settings.py`: a `<Name>Settings(BaseSettings)` class, with `model_config = settings_config("ALEXANDRIA_<NAME>_")`;
   - `protocols.py`: the small Protocol the source needs from the vendor SDK or API, so tests can pass a fake (see `DropboxClient`, `ObjectStore` and `GraphClient`);
   - `client.py`: the real implementation of that Protocol, and a factory that builds it from the settings;
   - `source.py`: the source class, with `changes(cursor) -> (changes, new_cursor)`, `download(file_id) -> bytes`, and `current_hash(file_id) -> str | None` (the hash `changes` would report now, or None when the file is gone; the MCP server's page images use it with `download`, as `OriginalFiles`);
   - `__init__.py`: re-exports of the public names.

   Anything else gets its own module too, like SharePoint's `errors.py` and `items.py` (the id → path map).
2. Add the name to `SourceSettings.kind` in `settings.py`, a case to `_build()` in `__init__.py`, and the SDK's access errors to `ACCESS_ERRORS` there (the ingest CLI catches those).

A source has two jobs: report every deletion and give each file a stable content hash. The pipeline takes care of the rest, including skipping unchanged files.

## Tests

```bash
uv run pytest packages/sources   # unit tests, plus the RustFS integration test (needs Docker)
```

The sources are tested against fakes of their small client protocols; the clients against botocore's `Stubber` (S3) and `httpx.MockTransport` (SharePoint). `test_against_rustfs` runs the S3 source against a RustFS container.
