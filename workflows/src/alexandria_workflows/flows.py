"""Prefect wiring. The only module that imports Prefect; all logic lives in alexandria_ingest."""

from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Annotated, cast

import httpx
import typer
from prefect import flow, serve, task
from prefect.cache_policies import NO_CACHE
from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import WorkPoolCreate
from prefect.deployments import deploy
from prefect.exceptions import ObjectAlreadyExists
from prefect.types.entrypoint import EntrypointType
from prefect.workers.process import ProcessWorker

from alexandria_core.db import make_engine, wait_for_database
from alexandria_core.migrate import migrate
from alexandria_core.models import DocumentSummary, FileChange, is_web_page
from alexandria_core.protocols import DocumentStore, Embedder, Extractor, FileSource
from alexandria_core.settings import DatabaseSettings
from alexandria_core.store import PgStore
from alexandria_embed.embedder import check_dimensions, make_embedder
from alexandria_embed.settings import EmbeddingSettings
from alexandria_ingest.audio import Transcriber
from alexandria_ingest.boilerplate import BoilerplateRules
from alexandria_ingest.extract import make_extractor, make_transcriber
from alexandria_ingest.metadata import MetadataReader, make_metadata_reader
from alexandria_ingest.pipeline import (
    IndexedDocument,
    Outcome,
    cursor_key,
    prepare_file,
    reindex_document,
    store_document,
    sync_changes,
    triage,
)
from alexandria_ingest.settings import BoilerplateSettings, ChunkSettings, ExtractSettings, MetadataSettings
from alexandria_ingest.web import WebPageError, make_web_client, prepare_web_page
from alexandria_ingest.youtube import (
    AudioFetcher,
    CaptionFetcher,
    fetch_audio,
    fetch_captions,
    prepare_youtube_video,
    youtube_video_id,
)
from alexandria_sources import make_source
from alexandria_workflows.settings import WorkflowSettings

if TYPE_CHECKING:
    from uuid import UUID

    from prefect.deployments.runner import RunnerDeployment


@dataclass(frozen=True)
class Pipeline:
    """Everything the flows need, built once per run by `build_pipeline`."""

    source_name: str
    source: FileSource
    extractor: Extractor
    embedder: Embedder
    store: DocumentStore
    max_tokens: int
    formats: frozenset[str]  # file extensions to ingest
    metadata_reader: MetadataReader
    boilerplate: BoilerplateRules | None = None  # what to strip before chunking; None strips nothing
    web_client: httpx.Client = field(default_factory=make_web_client)  # fetches pages added by URL
    captions_language: str = "en"  # the captions to fetch for YouTube videos added by URL
    fetch_captions: CaptionFetcher = fetch_captions
    fetch_audio: AudioFetcher = fetch_audio
    transcriber: Transcriber | None = None  # Whisper, for YouTube videos transcribed rather than captioned
    transcript_block_minutes: int = 5


def build_pipeline() -> Pipeline:
    """Composition root for the ingest job. Settings are loaded first, so missing config fails before any work."""
    database, embedding, chunk, extract = DatabaseSettings(), EmbeddingSettings(), ChunkSettings(), ExtractSettings()
    metadata, boilerplate = MetadataSettings(), BoilerplateSettings()
    source = make_source()
    engine = make_engine(database.url.get_secret_value())
    wait_for_database(engine)
    migrate(engine)
    embedder = make_embedder(embedding.model, embedding.revision, batch_size=embedding.batch_size)
    check_dimensions(embedder)
    transcriber = make_transcriber(extract)  # loads Whisper on first use only
    return Pipeline(
        source_name=cursor_key(source.name, extract.formats),
        source=source.source,
        extractor=make_extractor(extract, transcriber),
        embedder=embedder,
        store=PgStore(engine),
        max_tokens=chunk.max_tokens,
        formats=extract.formats,
        metadata_reader=make_metadata_reader(metadata),
        boilerplate=boilerplate.rules(),
        captions_language=extract.captions_language,
        transcriber=transcriber,
        transcript_block_minutes=extract.transcript_block_minutes,
    )


# Each step is its own task, split by what it touches, so a blip only retries that step: a database restart
# during the upsert does not rerun Docling. Dependencies are passed as task arguments, so input-based caching
# is off. Results (including vectors) stay in memory between tasks; nothing is persisted.
@task(retries=3, retry_delay_seconds=30, cache_policy=NO_CACHE, task_run_name="list changes")
def list_changes_task(source: FileSource, cursor: str | None) -> tuple[list[FileChange], str]:
    """List the source's changes since `cursor`."""
    return source.changes(cursor)


@task(retries=3, retry_delay_seconds=10, cache_policy=NO_CACHE, task_run_name="triage {change.path}")
def triage_task(change: FileChange, pipeline: Pipeline) -> Outcome | None:
    """Run `triage`."""
    return triage(change, store=pipeline.store, formats=pipeline.formats)


@task(retries=2, retry_delay_seconds=60, cache_policy=NO_CACHE, task_run_name="prepare {change.path}")
def prepare_file_task(change: FileChange, pipeline: Pipeline) -> IndexedDocument:
    """Run `prepare_file`: download, extract, chunk and embed, unless it duplicates a stored document."""
    return prepare_file(
        change,
        source=pipeline.source,
        extractor=pipeline.extractor,
        embedder=pipeline.embedder,
        store=pipeline.store,
        max_tokens=pipeline.max_tokens,
        metadata_reader=pipeline.metadata_reader,
        boilerplate=pipeline.boilerplate,
    )


@task(retries=3, retry_delay_seconds=20, cache_policy=NO_CACHE, task_run_name="store {indexed.document.path}")
def store_document_task(indexed: IndexedDocument, pipeline: Pipeline) -> None:
    """Run `store_document`."""
    store_document(indexed, store=pipeline.store)


@task(retries=2, retry_delay_seconds=60, cache_policy=NO_CACHE, task_run_name="prepare {url}")
def prepare_web_page_task(url: str, pipeline: Pipeline) -> IndexedDocument | None:
    """Run `prepare_web_page`: fetch, keep the main content, extract, chunk and embed. None if unchanged."""
    return prepare_web_page(
        url,
        client=pipeline.web_client,
        extractor=pipeline.extractor,
        embedder=pipeline.embedder,
        store=pipeline.store,
        max_tokens=pipeline.max_tokens,
        boilerplate=pipeline.boilerplate,
    )


@task(retries=2, retry_delay_seconds=60, cache_policy=NO_CACHE, task_run_name="prepare {url}")
def prepare_youtube_video_task(url: str, pipeline: Pipeline, transcribe: bool = False) -> IndexedDocument | None:
    """Run `prepare_youtube_video`: captions or Whisper, time blocks, chunk and embed. None if unchanged."""
    return prepare_youtube_video(
        url,
        extractor=pipeline.extractor,
        embedder=pipeline.embedder,
        store=pipeline.store,
        max_tokens=pipeline.max_tokens,
        language=pipeline.captions_language,
        transcribe=transcribe,
        transcriber=pipeline.transcriber,
        block_minutes=pipeline.transcript_block_minutes,
        fetch=pipeline.fetch_captions,
        fetch_recording=pipeline.fetch_audio,
        boilerplate=pipeline.boilerplate,
    )


def process_web_page(url: str, pipeline: Pipeline, *, transcribe: bool = False) -> Outcome:
    """Fetch a web page, or a YouTube video's captions or audio, again and store it if it changed."""
    if youtube_video_id(url) is not None:
        indexed = prepare_youtube_video_task(url, pipeline, transcribe)
    else:
        indexed = prepare_web_page_task(url, pipeline)
    if indexed is None:
        return "unchanged"
    store_document_task(indexed, pipeline)
    return indexed.outcome


def process_change(change: FileChange, pipeline: Pipeline) -> Outcome:
    """process_file, as one task per step.

    A web page only comes up as a retry: one that was released as a duplicate (see `DocumentStore.mark_failed`)
    is fetched again rather than downloaded from the source.
    """
    if is_web_page(change.source_id):
        return process_web_page(change.source_id, pipeline)
    outcome = triage_task(change, pipeline)
    if outcome is not None:
        return outcome
    indexed = prepare_file_task(change, pipeline)
    store_document_task(indexed, pipeline)
    return indexed.outcome


@task(cache_policy=NO_CACHE, task_run_name="reindex {summary.path}")
def reindex_document_task(summary: DocumentSummary, pipeline: Pipeline) -> None:
    """Run `reindex_document`."""
    reindex_document(
        summary,
        embedder=pipeline.embedder,
        store=pipeline.store,
        max_tokens=pipeline.max_tokens,
        boilerplate=pipeline.boilerplate,
    )


@flow(name="sync")
def sync_flow() -> int:
    """Ingest what changed in the source since the last run. Returns the number of files that failed.

    Files run one at a time: the GPU holds one Docling + embedding workload at a time. A file that still
    fails after retries is recorded as failed and the run completes; only a listing that still fails after
    retries fails the run.
    """
    pipeline = build_pipeline()
    failed = sync_changes(
        pipeline.source_name,
        partial(list_changes_task, pipeline.source),
        pipeline.store,
        partial(process_change, pipeline=pipeline),
    )
    return len(failed)


@flow(name="reindex")
def reindex_flow() -> None:
    """Re-chunk and re-embed every stored document with the current model, without touching the source.

    Duplicates are skipped: they have no chunks.
    """
    pipeline = build_pipeline()
    for summary in pipeline.store.list_documents():
        reindex_document_task(summary, pipeline)


@flow(name="add-url", flow_run_name="add {url}")
def add_url_flow(url: str, transcribe: bool = False) -> Outcome:
    """Add one public web page to the library, or update its snapshot if the article changed.

    Keeps the page's main content (no navigation, footers or comments) and indexes it as a document of type
    `web` under `/web/<host>/<path>`. A YouTube video link adds the video's captions instead, as a `transcript`
    under `/web/youtube.com/<id>`; with `transcribe`, or when it has no captions, its audio transcribed by Whisper.
    A sync never deletes it; `alexandria-ingest remove-url` does. A page that
    can't be fetched fails the run and leaves an existing snapshot as it is.
    """
    return process_web_page(url, build_pipeline(), transcribe=transcribe)


app = typer.Typer(name="alexandria-workflows", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Alexandria Prefect workflows."""


def deployments() -> list["RunnerDeployment"]:
    """The sync, reindex and add-url deployments. `sync` runs every ALEXANDRIA_SYNC_INTERVAL, if that is set."""
    interval = WorkflowSettings().interval
    # One run at a time per deployment: overlapping syncs would compete for the GPU and race on the cursor.
    # The entrypoint is the installed module rather than this file's path, so any worker with Alexandria
    # installed can load the flows. to_deployment returns a coroutine only when called from async code.
    module = EntrypointType.MODULE_PATH
    sync = sync_flow.to_deployment(name="sync", concurrency_limit=1, entrypoint_type=module, interval=interval)
    reindex = reindex_flow.to_deployment(name="reindex", concurrency_limit=1, entrypoint_type=module)
    add_url = add_url_flow.to_deployment(name="add-url", concurrency_limit=1, entrypoint_type=module)
    return [cast("RunnerDeployment", d) for d in (sync, reindex, add_url)]


@app.command(name="add-url")
def add_url_command(
    url: Annotated[str, typer.Argument(help="The page's or YouTube video's http(s) URL.")],
    transcribe: Annotated[
        bool, typer.Option(help="For a YouTube video: transcribe its audio with Whisper instead of using captions.")
    ] = False,
) -> None:
    """Add one public web page or YouTube video to the library now, in this process (see the add-url flow)."""
    try:
        outcome = add_url_flow(url, transcribe)
    except WebPageError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"{url}: {outcome}")


@app.command(name="serve")
def serve_command() -> None:
    """Serve the sync, reindex and add-url deployments from this process.

    `sync` runs every ALEXANDRIA_SYNC_INTERVAL, if that is set. Otherwise, and always for `reindex`, start runs
    from Prefect.
    """
    serve(*deployments())


@app.command(name="deploy")
def deploy_command(
    work_pool: Annotated[str, typer.Option(help="The process work pool to run on; created if missing.")] = "alexandria",
) -> None:
    """Register the sync, reindex and add-url deployments on a work pool, then exit.

    A worker runs them: `prefect worker start --pool <work pool>`, wherever Alexandria and its settings are.
    Deploying again updates the deployments, for example after changing ALEXANDRIA_SYNC_INTERVAL.
    """
    template = ProcessWorker.get_default_base_job_template()
    with get_client(sync_client=True) as client, suppress(ObjectAlreadyExists):
        client.create_work_pool(WorkPoolCreate(name=work_pool, type="process", base_job_template=template))
    to_deploy = deployments()
    created = deploy(*to_deploy, work_pool_name=work_pool, print_next_steps_message=False, ignore_warnings=True)
    created = cast("list[UUID]", created)  # like to_deployment, a coroutine only from async code
    if len(created) != len(to_deploy):  # deploy reports failures in its output instead of raising
        raise typer.Exit(1)
