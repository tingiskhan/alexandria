"""What S3Source needs from a bucket, so tests can pass a fake."""

from typing import Protocol


class ObjectStore(Protocol):
    """The objects of one bucket, so tests can pass a fake."""

    def list_etags(self, prefix: str) -> dict[str, str]:
        """Every object key under `prefix`, mapped to its ETag. Folder markers are left out."""
        ...

    def etag(self, key: str) -> str | None:
        """The object's ETag, as `list_etags` gives it, or None when there is no such object."""
        ...

    def read(self, key: str) -> bytes:
        """The object's bytes."""
        ...
