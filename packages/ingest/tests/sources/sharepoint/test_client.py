"""GraphHttpClient against httpx.MockTransport."""

from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from azure.core.credentials import AccessToken
from azure.core.exceptions import ClientAuthenticationError

from alexandria_ingest.sources.sharepoint import GraphError, GraphHttpClient, ResyncRequiredError
from alexandria_ingest.sources.sharepoint import client as graph_client

from .fakes import ROOT, page, settings


@dataclass
class FakeCredential:
    """Hands out numbered tokens; azure-identity does the caching, so every call here is a fresh token."""

    reject: bool = False
    scopes: list[tuple[str, ...]] = field(default_factory=list)

    def get_token(self, *scopes: str) -> AccessToken:
        if self.reject:
            raise ClientAuthenticationError(message="AADSTS7000215: Invalid client secret provided.")
        self.scopes.append(scopes)
        return AccessToken(f"token-{len(self.scopes)}", 0)


@dataclass
class FakeGraphServer:
    """Answers Graph requests from `routes`: a path (with its query) mapped to responses, served in order."""

    routes: dict[str, list[httpx.Response]] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.routes[request.url.raw_path.decode().removeprefix("/v1.0")].pop(0)


def client(server: FakeGraphServer, credential: FakeCredential | None = None, **overrides: Any) -> GraphHttpClient:
    http = httpx.Client(transport=httpx.MockTransport(server.handle))
    return GraphHttpClient(http, credential or FakeCredential(), settings(**overrides))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(graph_client.time, "sleep", slept.append)
    return slept


SITE = "/sites/contoso.sharepoint.com:/sites/Finance%20Team"
DRIVES = "/sites/site-1/drives?$select=id,name"
DELTA = "/drives/drive-1/root/delta?$select=id,name,parentReference,file,folder,root,deleted,package,cTag"


def site_routes() -> dict[str, list[httpx.Response]]:
    drives = {"value": [{"id": "drive-2", "name": "Site Assets"}, {"id": "drive-1", "name": "Documents"}]}
    return {SITE: [httpx.Response(200, json={"id": "site-1"})], DRIVES: [httpx.Response(200, json=drives)]}


def test_libraries_are_listed_by_name() -> None:
    assert client(FakeGraphServer(routes=site_routes())).libraries() == [
        ("Documents", "drive-1"),
        ("Site Assets", "drive-2"),
    ]


def test_the_library_is_found_by_name_once_and_used_for_the_delta() -> None:
    server = FakeGraphServer(routes={**site_routes(), DELTA: [httpx.Response(200, json=page(ROOT))] * 2})
    graph = client(server, library="documents")

    assert graph.delta_page(None) == page(ROOT)
    assert graph.delta_page(None) == page(ROOT)
    assert len(server.requests) == 4  # site and drives looked up once


def test_an_unknown_library_names_the_ones_there_are() -> None:
    with pytest.raises(GraphError, match=r"No library 'Docs' in .*; it has: Documents, Site Assets"):
        client(FakeGraphServer(routes=site_routes()), library="Docs").drive_id()


def test_libraries_need_a_site() -> None:
    with pytest.raises(GraphError, match="set ALEXANDRIA_SHAREPOINT_SITE"):
        client(FakeGraphServer(), site=None, drive_id="drive-1").libraries()


def test_each_request_carries_a_token_for_graph() -> None:
    credential = FakeCredential()
    server = FakeGraphServer(routes={DELTA: [httpx.Response(200, json=page(ROOT))] * 2})
    graph = client(server, credential, drive_id="drive-1")

    graph.delta_page(None)
    graph.delta_page(None)

    assert credential.scopes == [("https://graph.microsoft.com/.default",)] * 2
    assert [r.headers["Authorization"] for r in server.requests] == ["Bearer token-1", "Bearer token-2"]


def test_a_rejected_sign_in_is_a_graph_error() -> None:
    with pytest.raises(GraphError, match="Sign-in failed: AADSTS7000215: Invalid client secret"):
        client(FakeGraphServer(), FakeCredential(reject=True), drive_id="drive-1").delta_page(None)


def test_throttled_requests_are_retried_after_the_delay_graph_asks_for(no_sleep: list[float]) -> None:
    throttled = httpx.Response(429, headers={"Retry-After": "7"})
    unavailable = httpx.Response(503)  # no Retry-After: back off exponentially
    server = FakeGraphServer(routes={DELTA: [throttled, unavailable, httpx.Response(200, json=page(ROOT))]})

    assert client(server, drive_id="drive-1").delta_page(None) == page(ROOT)
    assert no_sleep == [7.0, 4.0]


def test_throttling_gives_up_after_a_few_attempts(no_sleep: list[float]) -> None:
    error = {"error": {"code": "activityLimitReached", "message": "Slow down."}}
    server = FakeGraphServer(routes={DELTA: [httpx.Response(429, json=error) for _ in range(5)]})

    with pytest.raises(GraphError, match=r"HTTP 429 activityLimitReached: Slow down\."):
        client(server, drive_id="drive-1").delta_page(None)
    assert len(no_sleep) == 4


def test_an_expired_delta_link_raises_resync_required() -> None:
    error = {"error": {"code": "resyncRequired", "message": "Resync required."}}
    server = FakeGraphServer(routes={"/old": [httpx.Response(410, json=error)]})

    with pytest.raises(ResyncRequiredError, match="resyncRequired"):
        client(server, drive_id="drive-1").delta_page("https://graph.microsoft.com/v1.0/old")


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(403, json={"error": {"code": "accessDenied", "message": "No."}}), "HTTP 403 accessDenied: No."),
        (httpx.Response(500, text="<html>oops</html>"), "HTTP 500"),
        (httpx.Response(404, json=["unexpected"]), "HTTP 404"),
    ],
)
def test_errors_carry_graphs_code_and_message(response: httpx.Response, message: str) -> None:
    with pytest.raises(GraphError, match=f"^{message}$"):
        client(FakeGraphServer(routes={DELTA: [response]}), drive_id="drive-1").delta_page(None)


def test_download_quotes_the_path_and_follows_the_redirect_without_the_token() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "download.example":
            assert "Authorization" not in request.headers  # httpx drops it on the cross-origin redirect
            return httpx.Response(200, content=b"%PDF")
        assert request.url.raw_path == b"/v1.0/drives/drive-1/root:/q3%20report%20%2350%25.pdf:/content"
        return httpx.Response(302, headers={"Location": "https://download.example/abc"})

    http = httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=True)
    graph = GraphHttpClient(http, FakeCredential(), settings(drive_id="drive-1"))

    assert graph.download("/q3 report #50%.pdf") == b"%PDF"


ITEM = "/drives/drive-1/root:/q3%20report.pdf?$select=file,cTag"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(200, json={"file": {"hashes": {"quickXorHash": "q1"}}, "cTag": "c1"}), "q1"),
        (httpx.Response(200, json={"file": {}, "cTag": "c1"}), "c1"),  # no quickXorHash: the cTag, as in delta
        (httpx.Response(200, json={"folder": {}, "cTag": "c1"}), None),  # a folder, not a file
        (httpx.Response(404, json={"error": {"code": "itemNotFound", "message": "gone"}}), None),
    ],
)
def test_file_hash_reads_the_item(response: httpx.Response, expected: str | None) -> None:
    graph = client(FakeGraphServer(routes={ITEM: [response]}), drive_id="drive-1")

    assert graph.file_hash("/q3 report.pdf") == expected


def test_file_hash_raises_on_other_errors() -> None:
    response = httpx.Response(403, json={"error": {"code": "accessDenied", "message": "Access denied"}})

    with pytest.raises(GraphError, match="Access denied"):
        client(FakeGraphServer(routes={ITEM: [response]}), drive_id="drive-1").file_hash("/q3 report.pdf")


def test_the_real_client_signs_in_with_the_app_secret_and_follows_redirects() -> None:
    graph = graph_client.make_sharepoint_client(settings())

    assert isinstance(graph._credential, graph_client.ClientSecretCredential)
    assert graph._http.follow_redirects
