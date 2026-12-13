"""SharePointSource against a fake Graph.

Delta entries follow Graph's documented driveItem shape for SharePoint and OneDrive for Business: no
`parentReference.path`, a `deleted` facet on removed items, and folder renames reported without their contents.
"""

import json
from typing import Any

from alexandria_core.models import FileChange
from alexandria_ingest.sources.sharepoint import SharePointSource

from .fakes import ROOT, FakeGraph, file, page


def folder(item_id: str, name: str, parent: str = "root") -> dict[str, Any]:
    return {"id": item_id, "name": name, "folder": {"childCount": 0}, "parentReference": {"id": parent}}


def deleted(item_id: str, parent: str = "root") -> dict[str, Any]:
    return {"id": item_id, "deleted": {"state": "deleted"}, "parentReference": {"id": parent}}


def change(path: str, content_hash: str = "q1") -> FileChange:
    return FileChange(source_id=path.lower(), path=path, content_hash=content_hash)


def deletion(path: str) -> FileChange:
    return FileChange(source_id=path.lower(), path=path, content_hash=None, deleted=True)


def first_run(graph: FakeGraph, path: str = "") -> tuple[SharePointSource, list[FileChange], str]:
    source = SharePointSource(graph, path)
    changes, cursor = source.changes(None)
    return source, changes, cursor


def test_first_run_resolves_nested_paths_whatever_the_order() -> None:
    # The file comes before its folders, and the folders before the root; paths are resolved after all pages.
    graph = FakeGraph(
        pages={
            None: page(file("f1", "Q3 Report.pdf", parent="sub"), next_link="p2"),
            "p2": page(folder("sub", "Reports", parent="top"), folder("top", "Finance"), ROOT, file("f2", "a.docx")),
        }
    )

    _, changes, cursor = first_run(graph)

    assert changes == [change("/Finance/Reports/Q3 Report.pdf"), change("/a.docx")]
    assert graph.links == [None, "p2"]
    assert json.loads(cursor)["delta"] == "d1"


def test_only_files_in_the_folder_are_reported() -> None:
    graph = FakeGraph(
        pages={
            None: page(
                ROOT,
                folder("fin", "Finance"),
                folder("hr", "HR"),
                file("f1", "a.pdf", parent="fin"),
                file("f2", "b.pdf", parent="hr"),
                file("f3", "c.pdf"),
            )
        }
    )

    _, changes, _ = first_run(graph, path="/finance/")

    assert changes == [change("/Finance/a.pdf")]


def test_packages_and_their_contents_are_skipped() -> None:
    notebook = {"id": "nb", "name": "Notes", "package": {"type": "oneNote"}, "parentReference": {"id": "root"}}
    graph = FakeGraph(pages={None: page(ROOT, notebook, file("s1", "Section.one", parent="nb"), file("f1", "a.pdf"))})

    _, changes, _ = first_run(graph)

    assert changes == [change("/a.pdf")]


def test_ctag_is_the_hash_when_there_is_no_quickxorhash() -> None:
    entry = file("f1", "a.pdf")
    del entry["file"]["hashes"]
    graph = FakeGraph(pages={None: page(ROOT, entry)})

    _, changes, _ = first_run(graph)

    assert changes == [change("/a.pdf", "ctag-q1")]


def incremental(*entries: dict[str, Any], initial: list[dict[str, Any]], path: str = "") -> list[FileChange]:
    """Run once over `initial`, then again with `entries` as the delta, and return the second run's changes."""
    graph = FakeGraph(pages={None: page(ROOT, *initial), "d1": page(*entries, delta="d2")})
    source, _, cursor = first_run(graph, path)
    changes, next_cursor = source.changes(cursor)
    assert graph.links[-1] == "d1"
    assert json.loads(next_cursor)["delta"] == "d2"
    return changes


def test_an_incremental_run_reports_only_what_changed() -> None:
    changes = incremental(
        file("f1", "a.pdf", content_hash="q2"),
        file("f2", "b.pdf"),  # reported again by Graph, but unchanged
        initial=[file("f1", "a.pdf"), file("f2", "b.pdf")],
    )

    assert changes == [change("/a.pdf", "q2")]


def test_a_renamed_file_is_deleted_at_its_old_path_and_ingested_at_the_new_one() -> None:
    changes = incremental(file("f1", "b.pdf"), initial=[file("f1", "a.pdf")])

    assert changes == [deletion("/a.pdf"), change("/b.pdf")]


def test_a_file_replaced_at_the_same_path_is_deleted_before_it_is_ingested() -> None:
    changes = incremental(deleted("f1"), file("f2", "a.pdf", content_hash="q2"), initial=[file("f1", "a.pdf")])

    assert changes == [deletion("/a.pdf"), change("/a.pdf", "q2")]


def test_renaming_a_folder_moves_the_files_in_it_although_graph_reports_only_the_folder() -> None:
    changes = incremental(
        folder("fin", "Money"),
        initial=[folder("fin", "Finance"), file("f1", "a.pdf", parent="fin"), file("f2", "b.pdf", parent="fin")],
    )

    assert changes == [
        deletion("/Finance/a.pdf"),
        deletion("/Finance/b.pdf"),
        change("/Money/a.pdf"),
        change("/Money/b.pdf"),
    ]


def test_deleting_a_folder_deletes_the_files_in_it_and_forgets_them() -> None:
    graph = FakeGraph(
        pages={
            None: page(
                ROOT, folder("fin", "Finance"), folder("q", "Q3", parent="fin"), file("f1", "a.pdf", parent="q")
            ),
            "d1": page(deleted("fin"), delta="d2"),
        }
    )
    source, _, cursor = first_run(graph)

    changes, next_cursor = source.changes(cursor)

    assert changes == [deletion("/Finance/Q3/a.pdf")]
    assert set(json.loads(next_cursor)["items"]) == {"root"}


def test_moving_a_file_out_of_the_folder_deletes_it() -> None:
    changes = incremental(
        file("f1", "a.pdf", parent="hr"),
        initial=[folder("fin", "Finance"), folder("hr", "HR"), file("f1", "a.pdf", parent="fin")],
        path="/Finance",
    )

    assert changes == [deletion("/Finance/a.pdf")]


def test_an_expired_delta_link_lists_the_drive_again_and_diffs_against_the_cursor() -> None:
    graph = FakeGraph(pages={None: page(ROOT, file("f1", "a.pdf"), file("f2", "b.pdf"))})
    source, _, cursor = first_run(graph)
    graph.expired.add("d1")
    graph.pages[None] = page(ROOT, file("f1", "a.pdf"), file("f3", "c.pdf"), delta="d9")

    changes, next_cursor = source.changes(cursor)

    assert graph.links[-2:] == ["d1", None]
    assert changes == [deletion("/b.pdf"), change("/c.pdf")]  # a.pdf is unchanged, so not reported
    assert json.loads(next_cursor)["delta"] == "d9"


def test_download_passes_the_path() -> None:
    source = SharePointSource(FakeGraph(), "")

    assert source.download("/finance/q3 report.pdf") == b"bytes of /finance/q3 report.pdf"


def test_current_hash_asks_graph_for_the_path() -> None:
    source = SharePointSource(FakeGraph(hashes={"/finance/a.pdf": "q2"}), "")

    assert source.current_hash("/finance/a.pdf") == "q2"
    assert source.current_hash("/finance/gone.pdf") is None
