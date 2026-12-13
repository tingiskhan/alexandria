"""A fake Graph, delta entries and settings shared by the SharePoint tests."""

from dataclasses import dataclass, field
from typing import Any

from alexandria_ingest.sources.sharepoint import ResyncRequiredError, SharePointSettings

ROOT = {"id": "root", "name": "root", "root": {}, "folder": {"childCount": 1}}


def file(item_id: str, name: str, parent: str = "root", content_hash: str = "q1") -> dict[str, Any]:
    return {
        "id": item_id,
        "name": name,
        "file": {"mimeType": "application/pdf", "hashes": {"quickXorHash": content_hash}},
        "cTag": f"ctag-{content_hash}",
        "parentReference": {"id": parent},
    }


@dataclass
class FakeGraph:
    """Serves delta pages: `pages[link]` for a link, `pages[None]` for a new delta. Links in `expired` raise 410."""

    pages: dict[str | None, dict[str, Any]] = field(default_factory=dict)
    expired: set[str] = field(default_factory=set)
    links: list[str | None] = field(default_factory=list)
    hashes: dict[str, str] = field(default_factory=dict)  # path -> file_hash's answer

    def delta_page(self, link: str | None) -> dict[str, Any]:
        self.links.append(link)
        if link in self.expired:
            raise ResyncRequiredError("HTTP 410 resyncRequired: the delta token has expired")
        return self.pages[link]

    def file_hash(self, path: str) -> str | None:
        return self.hashes.get(path)

    def download(self, path: str) -> bytes:
        return f"bytes of {path}".encode()


def page(*entries: dict[str, Any], next_link: str | None = None, delta: str = "d1") -> dict[str, Any]:
    links = {"@odata.nextLink": next_link} if next_link else {"@odata.deltaLink": delta}
    return {"value": list(entries), **links}


def settings(**overrides: Any) -> SharePointSettings:
    values: dict[str, Any] = {
        "tenant_id": "tenant",
        "client_id": "app",
        "client_secret": "secret",
        "site": "contoso.sharepoint.com:/sites/Finance Team",
    }
    return SharePointSettings(**{**values, **overrides})
